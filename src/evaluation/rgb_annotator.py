"""Local single-hotkey interactive RGB video annotation tool (DMS-ML-04 Phase B).

Design principles (Clean Code + UI/UX Pro Max desktop + Privacy):
- 100% local execution using existing OpenCV + Pillow UnicodeTextRenderer (ZERO new dependencies,
  ZERO network calls, NEVER displays EAR/SVM/MediaPipe outputs so ground truth stays unbiased).
- Tracks `reviewed_until_sec` monotonically: reviewed segments default to OPEN unless marked
  CLOSED/UNKNOWN; UNREVIEWED tail `(reviewed_until_sec, duration_sec]` is exported strictly as
  `UNKNOWN` (never silently confirmed as OPEN!).
- Sets `annotation_confirmed_by_owner=True` ONLY when the full video has been reviewed AND there
  are zero unclosed markers; partial work saves cleanly as a resumable draft.
- Pure data model (`AnnotationTimeline`) is decoupled from OpenCV GUI for deterministic unit testing.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.evaluation.rgb_eval import (
    CANONICAL_CONTEXT_LABELS,
    VALID_GT_STATES,
    VALID_SPLITS,
    load_rgb_annotation,
)
from src.hud import (
    BORDER_SUBTLE,
    COLOR_INFO_AMBER,
    COLOR_L1_YELLOW,
    COLOR_L3_RED,
    COLOR_MUTED,
    COLOR_OK_BRIGHT,
    COLOR_WHITE,
    SURFACE_BG,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    draw_filled_rect,
    fit_frame_to_window,
)
from src.unicode_text import get_default_text_renderer


PROLONGED_DERIVATION_SEC = 1.20
BLINK_MAX_DERIVATION_SEC = 0.60

CONTEXT_HOTKEYS: dict[str, tuple[str, str]] = {
    "4": ("mild_squint", CANONICAL_CONTEXT_LABELS["mild_squint"]),
    "5": ("strong_squint", CANONICAL_CONTEXT_LABELS["strong_squint"]),
    "6": ("yawn", CANONICAL_CONTEXT_LABELS["yawn"]),
    "7": ("head_pose", CANONICAL_CONTEXT_LABELS["head_pose"]),
    "8": ("distance_or_lighting", CANONICAL_CONTEXT_LABELS["distance_or_lighting"]),
    "9": ("glasses", CANONICAL_CONTEXT_LABELS["glasses"]),
}


@dataclass(frozen=True)
class _StateSeg:
    start_sec: float
    end_sec: float
    state: str


@dataclass(frozen=True)
class _ContextSeg:
    start_sec: float
    end_sec: float
    context: str


class AnnotationTimeline:
    """Pure, undoable interval & event timeline producing canonical DMS RGB annotation JSON."""

    def __init__(
        self,
        *,
        session_id: str,
        split: str,
        subject_id: str,
        video_path_rel: str,
        duration_sec: float,
        fps: float = 30.0,
        reviewed_until_sec: float = 0.0,
    ) -> None:
        if split not in VALID_SPLITS:
            raise ValueError(f"split must be in {VALID_SPLITS}, got {split!r}")
        if duration_sec <= 0.0:
            raise ValueError(f"duration_sec must be > 0, got {duration_sec}")

        self.session_id = session_id
        self.split = split
        self.subject_id = subject_id
        self.video_path_rel = video_path_rel
        self.duration_sec = round(float(duration_sec), 4)
        self.fps = float(fps)
        self.reviewed_until_sec = round(max(0.0, min(self.duration_sec, float(reviewed_until_sec))), 4)

        # Reviewed portion defaults to OPEN; unreviewed tail is exported strictly as UNKNOWN
        self._state_segments: list[_StateSeg] = [_StateSeg(0.0, self.duration_sec, "OPEN")]
        self._blink_events: list[tuple[float, float]] = []
        self._context_segments: list[_ContextSeg] = []

        self.active_state_mark: tuple[str, float] | None = None
        self.active_blink_start: float | None = None
        self.active_contexts: dict[str, float] = {}

        self._undo_stack: list[tuple[Any, ...]] = []
        self._max_undo = 200
        self.dirty = False

    def mark_reviewed_to(self, now_sec: float) -> None:
        """Advance monotonic reviewed frontier as Owner views the video."""
        t = self._clamp_t(now_sec)
        # Treat within 2 frames of video end as fully reviewed (avoids MP4 pos_msec rounding gap)
        end_margin = max(2.0 / max(self.fps, 1.0), 0.08)
        if t >= self.duration_sec - end_margin:
            t = self.duration_sec
        if t > self.reviewed_until_sec:
            self.reviewed_until_sec = t

    @property
    def is_review_complete(self) -> bool:
        end_margin = max(2.0 / max(self.fps, 1.0), 0.08)
        return self.reviewed_until_sec >= (self.duration_sec - end_margin)

    def unclosed_marker_names(self) -> list[str]:
        names: list[str] = []
        if self.active_state_mark is not None:
            names.append(f"{self.active_state_mark[0]}@{self.active_state_mark[1]:.2f}s")
        if self.active_blink_start is not None:
            names.append(f"BLINK@{self.active_blink_start:.3f}s")
        for ctx, st in self.active_contexts.items():
            names.append(f"{ctx}@{st:.2f}s")
        return names

    def has_unclosed_markers(self) -> bool:
        return bool(self.unclosed_marker_names())

    def _push_undo(self) -> None:
        snap = (
            list(self._state_segments),
            list(self._blink_events),
            list(self._context_segments),
            self.active_state_mark,
            self.active_blink_start,
            dict(self.active_contexts),
        )
        self._undo_stack.append(snap)
        if len(self._undo_stack) > self._max_undo:
            self._undo_stack.pop(0)

    def undo(self) -> bool:
        """Revert the last timeline mutation (keeps monotonic reviewed_until_sec)."""
        if not self._undo_stack:
            return False
        (
            self._state_segments,
            self._blink_events,
            self._context_segments,
            self.active_state_mark,
            self.active_blink_start,
            self.active_contexts,
        ) = self._undo_stack.pop()
        self.dirty = True
        return True

    def _clamp_t(self, t: float) -> float:
        return round(max(0.0, min(self.duration_sec, float(t))), 4)

    def paint_state_interval(self, start_sec: float, end_sec: float, state: str) -> None:
        """Overwrite [start_sec, end_sec] with `state` ('OPEN'|'CLOSED'|'UNKNOWN') and keep blinks consistent."""
        if state not in VALID_GT_STATES:
            raise ValueError(f"Invalid state: {state!r}")
        s = self._clamp_t(min(start_sec, end_sec))
        e = self._clamp_t(max(start_sec, end_sec))
        if e <= s:
            return
        self._push_undo()
        self._paint_state_no_undo(s, e, state)
        self.mark_reviewed_to(e)
        self.dirty = True

    def _paint_state_no_undo(self, s: float, e: float, state: str) -> None:
        # Keep blink_events consistent: painting OPEN or UNKNOWN over a region removes blinks inside it
        if state in ("OPEN", "UNKNOWN"):
            self._blink_events = [
                (bs, be) for (bs, be) in self._blink_events if (be <= s or bs >= e)
            ]

        updated: list[_StateSeg] = []
        for seg in self._state_segments:
            if seg.end_sec <= s or seg.start_sec >= e:
                updated.append(seg)
            else:
                if seg.start_sec < s:
                    updated.append(_StateSeg(seg.start_sec, s, seg.state))
                if seg.end_sec > e:
                    updated.append(_StateSeg(e, seg.end_sec, seg.state))
        updated.append(_StateSeg(s, e, state))
        updated.sort(key=lambda x: (x.start_sec, x.end_sec))

        merged: list[_StateSeg] = []
        for seg in updated:
            if seg.end_sec <= seg.start_sec:
                continue
            if merged and merged[-1].state == seg.state and abs(merged[-1].end_sec - seg.start_sec) <= 1e-3:
                merged[-1] = _StateSeg(merged[-1].start_sec, max(merged[-1].end_sec, seg.end_sec), seg.state)
            else:
                merged.append(seg)
        self._state_segments = merged

    def toggle_state_mark(self, state: str, now_sec: float) -> str:
        """Start or finish a CLOSED / UNKNOWN / OPEN interval at `now_sec`."""
        if state not in VALID_GT_STATES:
            raise ValueError(f"Invalid state: {state!r}")
        t = self._clamp_t(now_sec)
        self.mark_reviewed_to(t)
        self._push_undo()

        if self.active_state_mark is None:
            self.active_state_mark = (state, t)
            self.dirty = True
            return f"Bắt đầu {state} tại {t:.2f}s"

        mark_state, start_t = self.active_state_mark
        s, e = min(start_t, t), max(start_t, t)
        if mark_state == state:
            if e > s:
                self._paint_state_no_undo(s, e, mark_state)
            self.active_state_mark = None
            self.dirty = True
            return f"Kết thúc {mark_state}: [{s:.2f}s - {e:.2f}s]"

        if e > s:
            self._paint_state_no_undo(s, e, mark_state)
        self.active_state_mark = (state, t)
        self.dirty = True
        return f"Lưu {mark_state} [{s:.2f}s-{e:.2f}s], bắt đầu {state} tại {t:.2f}s"

    def toggle_blink_mark(self, now_sec: float) -> str:
        """Start or finish a frame-accurate blink event AND paint exact CLOSED frames."""
        t = self._clamp_t(now_sec)
        self.mark_reviewed_to(t)
        self._push_undo()
        if self.active_blink_start is None:
            self.active_blink_start = t
            self.dirty = True
            return f"Bắt đầu Blink tại {t:.3f}s (bấm B lần nữa khi mắt mở lại)"

        s = min(self.active_blink_start, t)
        e = max(self.active_blink_start, t)
        if e - s < 0.015:
            e = self._clamp_t(s + max(1.0 / max(self.fps, 1.0), 0.033))
        self._blink_events.append((round(s, 4), round(e, 4)))
        self._blink_events.sort()
        self._paint_state_no_undo(s, e, "CLOSED")
        self.active_blink_start = None
        self.dirty = True
        return f"Đã lưu Blink + CLOSED [{s:.3f}s - {e:.3f}s] ({(e - s) * 1000:.0f}ms)"

    def toggle_context(self, context: str, now_sec: float) -> str:
        """Start or finish a canonical context tag overlapping freely with eye_state."""
        if context not in CANONICAL_CONTEXT_LABELS:
            raise ValueError(f"Unknown context label: {context!r}")
        t = self._clamp_t(now_sec)
        self.mark_reviewed_to(t)
        self._push_undo()
        if context not in self.active_contexts:
            self.active_contexts[context] = t
            self.dirty = True
            return f"Bắt đầu ngữ cảnh '{context}' tại {t:.2f}s"

        start_t = self.active_contexts.pop(context)
        s, e = min(start_t, t), max(start_t, t)
        if e > s:
            self._context_segments.append(_ContextSeg(round(s, 4), round(e, 4), context))
            self._context_segments.sort(key=lambda c: (c.start_sec, c.end_sec, c.context))
        self.dirty = True
        return f"Đã lưu ngữ cảnh '{context}': [{s:.2f}s - {e:.2f}s]"

    def delete_markers_at(self, now_sec: float) -> str:
        """Delete any saved blink (restoring its frames to OPEN) or context segment at `now_sec`."""
        t = self._clamp_t(now_sec)
        blinks_hit = [(bs, be) for (bs, be) in self._blink_events if bs <= t <= be]
        ctx_hit = [c for c in self._context_segments if c.start_sec <= t <= c.end_sec]
        if not blinks_hit and not ctx_hit:
            return f"Không có Blink hay ngữ cảnh nào tại {t:.2f}s để xóa."

        self._push_undo()
        for bs, be in blinks_hit:
            self._paint_state_no_undo(bs, be, "OPEN")
        if ctx_hit:
            self._context_segments = [c for c in self._context_segments if not (c.start_sec <= t <= c.end_sec)]
        self.dirty = True
        return f"Đã xóa {len(blinks_hit)} Blink và {len(ctx_hit)} ngữ cảnh tại {t:.2f}s."

    def _effective_state_segments(self) -> list[_StateSeg]:
        """Return state segments where unreviewed tail (reviewed_until_sec, duration_sec] is UNKNOWN."""
        if self.is_review_complete:
            return list(self._state_segments)

        cut = self.reviewed_until_sec
        out: list[_StateSeg] = []
        for seg in self._state_segments:
            if seg.start_sec >= cut:
                continue
            out.append(_StateSeg(seg.start_sec, min(seg.end_sec, cut), seg.state))
        if cut < self.duration_sec:
            if out and out[-1].state == "UNKNOWN" and abs(out[-1].end_sec - cut) <= 1e-3:
                out[-1] = _StateSeg(out[-1].start_sec, self.duration_sec, "UNKNOWN")
            else:
                out.append(_StateSeg(cut, self.duration_sec, "UNKNOWN"))
        return out

    def state_at(self, t: float) -> str:
        for seg in self._effective_state_segments():
            if seg.start_sec <= t <= seg.end_sec:
                return seg.state
        return "UNKNOWN"

    def to_annotation_dict(self, *, confirmed_by_owner: bool = True) -> dict[str, Any]:
        """Export canonical DMS RGB annotation dict; never marks incomplete/unclosed draft as confirmed."""
        eff_segs = self._effective_state_segments()
        unclosed = self.unclosed_marker_names()
        actually_confirmed = bool(confirmed_by_owner) and self.is_review_complete and (not unclosed)

        prolonged = [
            {
                "start_sec": seg.start_sec,
                "end_sec": seg.end_sec,
                "kind": "simulated_prolonged_closure",
            }
            for seg in eff_segs
            if seg.state == "CLOSED" and (seg.end_sec - seg.start_sec) >= PROLONGED_DERIVATION_SEC
        ]
        # Keep only blinks whose frames are actually CLOSED inside reviewed region
        blinks = [
            (bs, be)
            for (bs, be) in self._blink_events
            if be <= self.reviewed_until_sec + 1e-3
        ]
        for seg in eff_segs:
            dur = seg.end_sec - seg.start_sec
            if seg.state == "CLOSED" and 0.015 <= dur <= BLINK_MAX_DERIVATION_SEC:
                overlaps = any(not (b_e < seg.start_sec or b_s > seg.end_sec) for b_s, b_e in blinks)
                if not overlaps:
                    blinks.append((seg.start_sec, seg.end_sec))
        blinks.sort()

        return {
            "schema_version": "dms_rgb_eval_v1",
            "session_id": self.session_id,
            "split": self.split,
            "subject_id": self.subject_id,
            "consent_recorded": True,
            "annotation_confirmed_by_owner": actually_confirmed,
            "review_complete": self.is_review_complete,
            "reviewed_until_sec": self.reviewed_until_sec,
            "unclosed_markers_at_save": unclosed,
            "annotated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "video_path": self.video_path_rel,
            "environment": {
                "notes": "Annotated visually via local src.evaluation.rgb_annotator (no EAR/SVM bias).",
            },
            "eye_state_segments": [
                {"start_sec": seg.start_sec, "end_sec": seg.end_sec, "state": seg.state}
                for seg in eff_segs
            ],
            "blink_events": [
                {"start_sec": s, "end_sec": e, "kind": "visual_blink"} for s, e in blinks
            ],
            "prolonged_closure_events": prolonged,
            "context_segments": [
                {"start_sec": c.start_sec, "end_sec": c.end_sec, "context": c.context}
                for c in self._context_segments
            ],
        }

    def save_json(self, output_path: str | Path, *, confirmed_by_owner: bool = True) -> tuple[Path, bool]:
        """Save validated JSON and return (saved_path, actually_confirmed)."""
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = self.to_annotation_dict(confirmed_by_owner=confirmed_by_owner)
        out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        load_rgb_annotation(out)
        self.dirty = False
        return out, bool(payload["annotation_confirmed_by_owner"])

    @classmethod
    def load_existing(
        cls,
        annotation_path: str | Path,
        *,
        video_path_rel: str,
        duration_sec: float,
        fps: float,
    ) -> "AnnotationTimeline":
        data = load_rgb_annotation(annotation_path)
        saved_rev = float(
            data.get(
                "reviewed_until_sec",
                duration_sec if data.get("annotation_confirmed_by_owner") else 0.0,
            )
        )
        tl = cls(
            session_id=str(data["session_id"]),
            split=str(data["split"]),
            subject_id=str(data.get("subject_id", "S01")),
            video_path_rel=video_path_rel,
            duration_sec=duration_sec,
            fps=fps,
            reviewed_until_sec=saved_rev,
        )
        segs = [
            _StateSeg(float(s["start_sec"]), float(s["end_sec"]), str(s["state"]))
            for s in data.get("eye_state_segments", [])
        ]
        if segs:
            # Keep user labels up to reviewed_until_sec; unreviewed tail restores to default OPEN as user continues viewing
            restored: list[_StateSeg] = []
            for seg in sorted(segs, key=lambda x: x.start_sec):
                if not tl.is_review_complete and seg.start_sec >= tl.reviewed_until_sec and seg.state == "UNKNOWN":
                    restored.append(_StateSeg(seg.start_sec, seg.end_sec, "OPEN"))
                else:
                    restored.append(seg)
            tl._state_segments = restored
        tl._blink_events = sorted(
            (float(b["start_sec"]), float(b["end_sec"])) for b in data.get("blink_events", [])
        )
        tl._context_segments = sorted(
            (
                _ContextSeg(float(c["start_sec"]), float(c["end_sec"]), str(c["context"]))
                for c in data.get("context_segments", [])
            ),
            key=lambda x: x.start_sec,
        )
        tl.dirty = False
        return tl


def _draw_annotator_overlay(
    frame: np.ndarray,
    timeline: AnnotationTimeline,
    *,
    frame_idx: int,
    total_frames: int,
    now_sec: float,
    paused: bool,
    speed: float,
    status_msg: str,
) -> np.ndarray:
    """Render clean Vietnamese desktop annotation HUD + colored timeline bar onto a copy of frame."""
    disp = frame.copy()
    h, w = disp.shape[:2]
    tr = get_default_text_renderer()

    top_h = 62
    draw_filled_rect(disp, 0, 0, w, top_h, SURFACE_BG, alpha=0.86)
    cv2.line(disp, (0, top_h), (w, top_h), BORDER_SUBTLE, 1)

    cur_state = timeline.state_at(now_sec)
    st_col = COLOR_OK_BRIGHT if cur_state == "OPEN" else (COLOR_L3_RED if cur_state == "CLOSED" else COLOR_INFO_AMBER)
    play_txt = "TẠM DỪNG" if paused else f"ĐANG PHÁT {speed:.2f}x"
    rev_pct = int(round(100.0 * timeline.reviewed_until_sec / max(timeline.duration_sec, 1e-6)))
    header = f"Gán nhãn RGB: {timeline.session_id} ({timeline.split.upper()}) | {play_txt} | Đã xem {rev_pct}%"
    tr.draw_text(disp, header, 12, 8, TEXT_PRIMARY, size=15, bold=True, max_width=w - 360)

    time_txt = f"{now_sec:06.3f}s / {timeline.duration_sec:06.2f}s  [Frame {frame_idx}/{total_frames}]"
    tr.draw_text(disp, time_txt, w - 345, 10, COLOR_L1_YELLOW, size=14, bold=True, mono=True)

    active_parts: list[str] = [f"Nhãn tại đây: {cur_state}"]
    if timeline.active_state_mark is not None:
        active_parts.append(f"ĐANG MỞ {timeline.active_state_mark[0]} từ {timeline.active_state_mark[1]:.2f}s")
    if timeline.active_blink_start is not None:
        active_parts.append(f"ĐANG MỞ BLINK từ {timeline.active_blink_start:.3f}s")
    if timeline.active_contexts:
        active_parts.append("Ngữ cảnh đang mở: " + ", ".join(timeline.active_contexts.keys()))
    tr.draw_text(disp, "  •  ".join(active_parts), 12, 35, st_col, size=13, bold=True, max_width=w - 24)

    bot_h = 96
    y0 = h - bot_h
    draw_filled_rect(disp, 0, y0, w, h, SURFACE_BG, alpha=0.88)
    cv2.line(disp, (0, y0), (w, y0), BORDER_SUBTLE, 1)

    bar_x, bar_y, bar_w, bar_h = 16, y0 + 12, w - 32, 18
    cv2.rectangle(disp, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (40, 40, 40), -1)
    dur = max(timeline.duration_sec, 1e-6)
    for seg in timeline._effective_state_segments():
        x1 = bar_x + int((seg.start_sec / dur) * bar_w)
        x2 = bar_x + int((seg.end_sec / dur) * bar_w)
        col = COLOR_OK_BRIGHT if seg.state == "OPEN" else (COLOR_L3_RED if seg.state == "CLOSED" else COLOR_MUTED)
        cv2.rectangle(disp, (x1, bar_y), (max(x1 + 1, x2), bar_y + bar_h), col, -1)
    for b_s, _b_e in timeline._blink_events:
        bx = bar_x + int((b_s / dur) * bar_w)
        cv2.line(disp, (bx, bar_y - 3), (bx, bar_y + bar_h + 3), COLOR_L1_YELLOW, 2)
    px = bar_x + int((now_sec / dur) * bar_w)
    cv2.line(disp, (px, bar_y - 5), (px, bar_y + bar_h + 5), COLOR_WHITE, 2)
    cv2.rectangle(disp, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), BORDER_SUBTLE, 1)

    keys1 = "[Space] Phát/Dừng | [A/D] -/+1 frame | [J/L] -/+2s | [[/]] Tốc độ | [1] OPEN | [2] CLOSED | [3] UNKNOWN | [B] Blink"
    keys2 = "[4] Híp nhẹ | [5] Híp mạnh | [6] Ngáp | [7] Góc đầu | [8] Ánh sáng/KC | [9] Kính | [X] Xóa tại đây | [Z] Undo | [S] Lưu | [Q] Thoát"
    tr.draw_text(disp, keys1, 14, y0 + 36, TEXT_PRIMARY, size=11, max_width=w - 28)
    tr.draw_text(disp, keys2, 14, y0 + 55, TEXT_SECONDARY, size=11, max_width=w - 28)
    if status_msg:
        tr.draw_text(disp, f"Thông báo: {status_msg}", 14, y0 + 75, COLOR_L1_YELLOW, size=12, bold=True, max_width=w - 28)

    return disp


def run_interactive_annotator(
    video_path: str | Path,
    *,
    split: str,
    subject_id: str = "S01",
    output_path: str | Path | None = None,
) -> Path:
    """Launch local OpenCV interactive annotator for a single RGB video."""
    vpath = Path(video_path).resolve()
    if not vpath.is_file():
        raise FileNotFoundError(f"Không tìm thấy video: {vpath}")

    out_path = (
        Path(output_path).resolve()
        if output_path is not None
        else (vpath.parent.parent / "annotations" / f"{vpath.stem}.json").resolve()
    )
    rel_vid = f"../videos/{vpath.name}" if out_path.parent.name == "annotations" else str(vpath)

    cap = cv2.VideoCapture(str(vpath))
    if not cap.isOpened():
        raise RuntimeError(f"Không mở được video: {vpath}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration_sec = total_frames / fps if (fps > 0 and total_frames > 0) else 1.0

    start_frame = 0
    if out_path.is_file():
        timeline = AnnotationTimeline.load_existing(
            out_path, video_path_rel=rel_vid, duration_sec=duration_sec, fps=fps
        )
        if not timeline.is_review_complete and timeline.reviewed_until_sec > 0.0:
            start_frame = min(max(0, total_frames - 1), int(round(timeline.reviewed_until_sec * fps)))
            status_msg = f"Tiếp tục bản nháp từ {timeline.reviewed_until_sec:.2f}s ({out_path.name})."
        else:
            status_msg = f"Đã nạp lại file gán nhãn hoàn chỉnh: {out_path.name} (có thể xem/sửa và bấm S để lưu)."
    else:
        timeline = AnnotationTimeline(
            session_id=vpath.stem,
            split=split,
            subject_id=subject_id,
            video_path_rel=rel_vid,
            duration_sec=duration_sec,
            fps=fps,
        )
        status_msg = "Bấm Space để phát (0.5x). Đoạn đã xem mặc định OPEN; đoạn chưa xem giữ UNKNOWN."

    win_name = f"Gán nhãn RGB — {vpath.name}"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(win_name, 1280, 720)

    speeds = [0.25, 0.5, 1.0, 2.0]
    speed_idx = 1
    paused = True
    frame_idx = start_frame
    is_fullscreen = False
    canvas: np.ndarray | None = None
    geom: tuple[int, int, int, int] | None = None

    def _seek_and_read(target_idx: int) -> tuple[int, np.ndarray | None, float]:
        clamped = max(0, min(max(0, total_frames - 1), int(target_idx)))
        cap.set(cv2.CAP_PROP_POS_FRAMES, clamped)
        ok, fr = cap.read()
        if not ok or fr is None:
            return clamped, None, clamped / max(fps, 1.0)
        pos_ms = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
        t_s = (pos_ms / 1000.0) if pos_ms > 0 else (clamped / max(fps, 1.0))
        return clamped, fr, t_s

    try:
        frame_idx, cur_frame, now_sec = _seek_and_read(start_frame)
        timeline.mark_reviewed_to(now_sec)
        while cur_frame is not None:
            disp = _draw_annotator_overlay(
                cur_frame,
                timeline,
                frame_idx=frame_idx,
                total_frames=total_frames,
                now_sec=now_sec,
                paused=paused,
                speed=speeds[speed_idx],
                status_msg=status_msg,
            )
            h, w = disp.shape[:2]
            rendered = disp
            try:
                _wx, _wy, ww, wh = cv2.getWindowImageRect(win_name)
                if ww > 0 and wh > 0 and (ww != w or wh != h):
                    g = (w, h, int(ww), int(wh))
                    g_chg = g != geom or canvas is None
                    if g_chg:
                        canvas = np.empty((int(wh), int(ww), 3), dtype=disp.dtype)
                        geom = g
                    rendered = fit_frame_to_window(disp, ww, wh, out_canvas=canvas, init_borders=g_chg)
            except Exception:
                rendered = disp

            cv2.imshow(win_name, rendered)
            wait_ms = 30 if paused else max(1, int(round(1000.0 / (fps * speeds[speed_idx]))))
            key = cv2.waitKey(wait_ms) & 0xFF

            if key in (ord("q"), ord("Q"), 27):
                break
            elif key == ord(" "):
                paused = not paused
            elif key in (ord("d"), ord("D"), ord(".")):
                paused = True
                frame_idx, cur_frame, now_sec = _seek_and_read(frame_idx + 1)
                timeline.mark_reviewed_to(now_sec)
            elif key in (ord("a"), ord("A"), ord(",")):
                paused = True
                frame_idx, cur_frame, now_sec = _seek_and_read(frame_idx - 1)
            elif key in (ord("l"), ord("L")):
                frame_idx, cur_frame, now_sec = _seek_and_read(frame_idx + int(round(2.0 * fps)))
                timeline.mark_reviewed_to(now_sec)
            elif key in (ord("j"), ord("J")):
                frame_idx, cur_frame, now_sec = _seek_and_read(frame_idx - int(round(2.0 * fps)))
            elif key == ord("["):
                speed_idx = max(0, speed_idx - 1)
                status_msg = f"Tốc độ phát: {speeds[speed_idx]:.2f}x"
            elif key == ord("]"):
                speed_idx = min(len(speeds) - 1, speed_idx + 1)
                status_msg = f"Tốc độ phát: {speeds[speed_idx]:.2f}x"
            elif key in (ord("1"), ord("o"), ord("O")):
                status_msg = timeline.toggle_state_mark("OPEN", now_sec)
            elif key in (ord("2"), ord("c"), ord("C")):
                status_msg = timeline.toggle_state_mark("CLOSED", now_sec)
            elif key in (ord("3"), ord("u"), ord("U")):
                status_msg = timeline.toggle_state_mark("UNKNOWN", now_sec)
            elif key in (ord("b"), ord("B")):
                status_msg = timeline.toggle_blink_mark(now_sec)
            elif key in (ord("x"), ord("X")):
                status_msg = timeline.delete_markers_at(now_sec)
            elif key < 128 and chr(key) in CONTEXT_HOTKEYS:
                ctx_key, _label_vi = CONTEXT_HOTKEYS[chr(key)]
                status_msg = timeline.toggle_context(ctx_key, now_sec)
            elif key in (ord("z"), ord("Z")):
                status_msg = "Đã hoàn tác (Undo)." if timeline.undo() else "Không còn thao tác để hoàn tác."
            elif key in (ord("s"), ord("S")):
                _saved, confirmed = timeline.save_json(out_path, confirmed_by_owner=True)
                unclosed = timeline.unclosed_marker_names()
                if confirmed:
                    status_msg = f"ĐÃ LƯU HOÀN CHỈNH (ĐÃ XÁC NHẬN) -> {out_path.name}"
                elif unclosed:
                    status_msg = f"ĐÃ LƯU NHÁP — còn đoạn CHƯA ĐÓNG: {', '.join(unclosed)}!"
                else:
                    status_msg = (
                        f"ĐÃ LƯU NHÁP (mới xem tới {timeline.reviewed_until_sec:.1f}s/{timeline.duration_sec:.1f}s; "
                        "phần chưa xem giữ UNKNOWN)."
                    )
            elif key in (ord("f"), ord("F")):
                is_fullscreen = not is_fullscreen
                cv2.setWindowProperty(
                    win_name,
                    cv2.WND_PROP_FULLSCREEN,
                    cv2.WINDOW_FULLSCREEN if is_fullscreen else cv2.WINDOW_NORMAL,
                )
            elif not paused:
                ok, next_fr = cap.read()
                if ok and next_fr is not None:
                    frame_idx += 1
                    cur_frame = next_fr
                    pos_ms = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
                    now_sec = (pos_ms / 1000.0) if pos_ms > 0 else (frame_idx / max(fps, 1.0))
                    timeline.mark_reviewed_to(now_sec)
                else:
                    paused = True
                    timeline.mark_reviewed_to(timeline.duration_sec)
                    unclosed = timeline.unclosed_marker_names()
                    if unclosed:
                        status_msg = f"Hết video! CẢNH BÁO còn đoạn chưa đóng: {', '.join(unclosed)} — hãy đóng rồi bấm [S]."
                    else:
                        status_msg = "Đã xem hết video! Bấm [S] để lưu bản gán nhãn đã xác nhận."

            try:
                if cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1:
                    break
            except Exception:
                break
    finally:
        # Auto-save draft safely if user closed window (Q, ESC, or clicking X) with unsaved edits
        if timeline.dirty or timeline.reviewed_until_sec > 0.0:
            _saved, confirmed = timeline.save_json(out_path, confirmed_by_owner=True)
            tag = "HOÀN CHỈNH" if confirmed else "BẢN NHÁP (có thể mở lại tiếp tục)"
            print(f"[RGB Annotator] Đã lưu {tag} -> {out_path}")
        cap.release()
        cv2.destroyAllWindows()

    return out_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Local single-hotkey RGB video ground-truth annotator (DMS-ML-04 Phase B)."
    )
    parser.add_argument(
        "--video",
        required=True,
        help="Path to local RGB video (e.g. data/local_rgb/dev/videos/rgb_dev_s01_001.mp4)",
    )
    parser.add_argument("--split", choices=VALID_SPLITS, required=True, help="Dataset split: 'dev' or 'test'")
    parser.add_argument("--subject-id", default="S01", help="Participant ID (default: S01)")
    parser.add_argument("--out", default=None, help="Optional output annotation JSON path")
    args = parser.parse_args(argv)

    out = run_interactive_annotator(
        args.video,
        split=args.split,
        subject_id=args.subject_id,
        output_path=args.out,
    )
    print(f"[RGB Annotator] Done. Output path: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
