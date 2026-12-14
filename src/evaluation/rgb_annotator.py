"""Local single-hotkey interactive RGB video annotation tool (DMS-ML-04 Phase B).

Design principles (Clean Code + UI/UX Pro Max desktop + Privacy):
- 100% local execution using existing OpenCV + Pillow UnicodeTextRenderer (ZERO new dependencies,
  ZERO network calls, NEVER displays EAR/SVM/MediaPipe outputs so ground truth stays unbiased).
- Minimizes Owner effort: video starts defaulted to OPEN; Owner only marks non-OPEN intervals
  (CLOSED, UNKNOWN), frame-accurate Blinks, and Context tags (Squint, Yawn, Head Pose, Lighting)
  using single hotkeys and saves directly to schema-validated JSON without ever editing JSON manually.
- Pure data model (`AnnotationTimeline`) is decoupled from OpenCV GUI for deterministic unit testing.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

import cv2
import numpy as np

from src.evaluation.rgb_eval import VALID_GT_STATES, VALID_SPLITS, load_rgb_annotation
from src.hud import (
    BORDER_SUBTLE,
    COLOR_INFO_AMBER,
    COLOR_L1_YELLOW,
    COLOR_L3_RED,
    COLOR_MUTED,
    COLOR_OK_BRIGHT,
    COLOR_WHITE,
    SURFACE_BG,
    TEXT_DARK,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    draw_filled_rect,
    fit_frame_to_window,
)
from src.unicode_text import get_default_text_renderer


PROLONGED_DERIVATION_SEC = 1.20
BLINK_MAX_DERIVATION_SEC = 0.60

CONTEXT_HOTKEYS: dict[str, tuple[str, str]] = {
    "4": ("mild_squint", "Híp mắt nhẹ"),
    "5": ("strong_squint", "Híp mắt mạnh"),
    "6": ("yawn", "Ngáp"),
    "7": ("head_pose", "Góc đầu (ngửa/cúi/nghiêng/quay)"),
    "8": ("distance_or_lighting", "Khoảng cách / Ánh sáng"),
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

        # Default full timeline to OPEN so Owner only marks deviations (CLOSED, UNKNOWN, Blinks)
        self._state_segments: list[_StateSeg] = [_StateSeg(0.0, self.duration_sec, "OPEN")]
        self._blink_events: list[tuple[float, float]] = []
        self._context_segments: list[_ContextSeg] = []

        # Active open-ended markers while user is stepping/playing
        self.active_state_mark: tuple[str, float] | None = None  # ("CLOSED"|"UNKNOWN", start_sec)
        self.active_blink_start: float | None = None
        self.active_contexts: dict[str, float] = {}  # context_name -> start_sec

        # Bounded undo stack (max 200 snapshots)
        self._undo_stack: list[tuple[Any, ...]] = []
        self._max_undo = 200
        self.dirty = False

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
        """Revert the last timeline mutation. Returns True if an undo step was applied."""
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
        """Overwrite [start_sec, end_sec] with `state` ('OPEN'|'CLOSED'|'UNKNOWN') and normalize."""
        if state not in VALID_GT_STATES:
            raise ValueError(f"Invalid state: {state!r}")
        s = self._clamp_t(min(start_sec, end_sec))
        e = self._clamp_t(max(start_sec, end_sec))
        if e <= s:
            return

        self._push_undo()
        self._paint_state_no_undo(s, e, state)
        self.dirty = True

    def _paint_state_no_undo(self, s: float, e: float, state: str) -> None:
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
        self._push_undo()

        if self.active_state_mark is None:
            self.active_state_mark = (state, t)
            self.dirty = True
            return f"Bắt đầu {state} tại {t:.2f}s"

        mark_state, start_t = self.active_state_mark
        if mark_state == state:
            if t > start_t:
                self._paint_state_no_undo(start_t, t, mark_state)
            self.active_state_mark = None
            self.dirty = True
            return f"Kết thúc {mark_state}: [{start_t:.2f}s - {t:.2f}s]"

        # Switching directly to another state closes previous mark and starts new one
        if t > start_t:
            self._paint_state_no_undo(start_t, t, mark_state)
        self.active_state_mark = (state, t)
        self.dirty = True
        return f"Lưu {mark_state} [{start_t:.2f}s-{t:.2f}s], bắt đầu {state} tại {t:.2f}s"

    def toggle_blink_mark(self, now_sec: float) -> str:
        """Start or finish a frame-accurate blink event (also marks interval as CLOSED)."""
        t = self._clamp_t(now_sec)
        self._push_undo()
        if self.active_blink_start is None:
            self.active_blink_start = t
            self.dirty = True
            return f"Bắt đầu Blink tại {t:.3f}s (bấm B lần nữa khi mắt mở lại)"

        s = min(self.active_blink_start, t)
        e = max(self.active_blink_start, t)
        if e - s < 0.015:
            # Single-tap fallback if user pressed B twice on same frame: mark 1-frame blink
            e = self._clamp_t(s + max(1.0 / max(self.fps, 1.0), 0.033))
        self._blink_events.append((round(s, 4), round(e, 4)))
        self._blink_events.sort()
        self._paint_state_no_undo(s, e, "CLOSED")
        self.active_blink_start = None
        self.dirty = True
        return f"Đã lưu Blink [{s:.3f}s - {e:.3f}s] ({(e - s) * 1000:.0f}ms)"

    def toggle_context(self, context: str, now_sec: float) -> str:
        """Start or finish a context tag (e.g. mild_squint, yawn, head_pose)."""
        t = self._clamp_t(now_sec)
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

    def state_at(self, t: float) -> str:
        for seg in self._state_segments:
            if seg.start_sec <= t <= seg.end_sec:
                return seg.state
        return "UNKNOWN"

    def to_annotation_dict(self, *, confirmed_by_owner: bool = True) -> dict[str, Any]:
        """Export canonical DMS RGB annotation dict compatible with src.evaluation.rgb_eval."""
        prolonged = [
            {
                "start_sec": seg.start_sec,
                "end_sec": seg.end_sec,
                "kind": "simulated_prolonged_closure",
            }
            for seg in self._state_segments
            if seg.state == "CLOSED" and (seg.end_sec - seg.start_sec) >= PROLONGED_DERIVATION_SEC
        ]
        # Include explicit blinks plus any short CLOSED segments not already covered by an explicit blink
        blinks = list(self._blink_events)
        for seg in self._state_segments:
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
            "annotation_confirmed_by_owner": bool(confirmed_by_owner),
            "annotated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "video_path": self.video_path_rel,
            "environment": {
                "notes": "Annotated visually via local src.evaluation.rgb_annotator (no EAR/SVM bias).",
            },
            "eye_state_segments": [
                {"start_sec": seg.start_sec, "end_sec": seg.end_sec, "state": seg.state}
                for seg in self._state_segments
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

    def save_json(self, output_path: str | Path, *, confirmed_by_owner: bool = True) -> Path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = self.to_annotation_dict(confirmed_by_owner=confirmed_by_owner)
        out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        # Self-validate against canonical evaluator loader immediately after write
        load_rgb_annotation(out)
        self.dirty = False
        return out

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
        tl = cls(
            session_id=str(data["session_id"]),
            split=str(data["split"]),
            subject_id=str(data.get("subject_id", "S01")),
            video_path_rel=video_path_rel,
            duration_sec=duration_sec,
            fps=fps,
        )
        segs = [
            _StateSeg(float(s["start_sec"]), float(s["end_sec"]), str(s["state"]))
            for s in data.get("eye_state_segments", [])
        ]
        if segs:
            tl._state_segments = sorted(segs, key=lambda x: x.start_sec)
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
    # Scale large 1280x720 video slightly if needed or draw directly onto copy
    disp = frame.copy()
    h, w = disp.shape[:2]
    tr = get_default_text_renderer()

    # Top bar: file, timestamp, playback state, active markers
    top_h = 60
    draw_filled_rect(disp, 0, 0, w, top_h, SURFACE_BG, alpha=0.86)
    cv2.line(disp, (0, top_h), (w, top_h), BORDER_SUBTLE, 1)

    cur_state = timeline.state_at(now_sec)
    st_col = COLOR_OK_BRIGHT if cur_state == "OPEN" else (COLOR_L3_RED if cur_state == "CLOSED" else COLOR_INFO_AMBER)
    play_txt = "TẠM DỪNG" if paused else f"ĐANG PHÁT {speed:.2f}x"
    header = f"Gán nhãn RGB: {timeline.session_id} ({timeline.split.upper()})  |  {play_txt}"
    tr.draw_text(disp, header, 12, 8, TEXT_PRIMARY, size=16, bold=True, max_width=w - 280)

    time_txt = f"{now_sec:06.3f}s / {timeline.duration_sec:06.2f}s  [Frame {frame_idx}/{total_frames}]"
    tr.draw_text(disp, time_txt, w - 340, 10, COLOR_L1_YELLOW, size=14, bold=True, mono=True)

    active_parts: list[str] = [f"Nhãn tại đây: {cur_state}"]
    if timeline.active_state_mark is not None:
        active_parts.append(f"ĐANG ĐÁNH DẤU {timeline.active_state_mark[0]} từ {timeline.active_state_mark[1]:.2f}s")
    if timeline.active_blink_start is not None:
        active_parts.append(f"ĐANG ĐÁNH DẤU BLINK từ {timeline.active_blink_start:.3f}s")
    if timeline.active_contexts:
        ctx_list = ", ".join(timeline.active_contexts.keys())
        active_parts.append(f"Ngữ cảnh đang mở: {ctx_list}")
    tr.draw_text(disp, "  •  ".join(active_parts), 12, 34, st_col, size=13, bold=True, max_width=w - 24)

    # Bottom bar: visual timeline + hotkeys + status toast
    bot_h = 92
    y0 = h - bot_h
    draw_filled_rect(disp, 0, y0, w, h, SURFACE_BG, alpha=0.88)
    cv2.line(disp, (0, y0), (w, y0), BORDER_SUBTLE, 1)

    # Timeline track
    bar_x, bar_y, bar_w, bar_h = 16, y0 + 12, w - 32, 18
    cv2.rectangle(disp, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (40, 40, 40), -1)
    dur = max(timeline.duration_sec, 1e-6)
    for seg in timeline._state_segments:
        x1 = bar_x + int((seg.start_sec / dur) * bar_w)
        x2 = bar_x + int((seg.end_sec / dur) * bar_w)
        col = COLOR_OK_BRIGHT if seg.state == "OPEN" else (COLOR_L3_RED if seg.state == "CLOSED" else COLOR_MUTED)
        cv2.rectangle(disp, (x1, bar_y), (max(x1 + 1, x2), bar_y + bar_h), col, -1)
    # Blink markers (bright yellow ticks)
    for b_s, _b_e in timeline._blink_events:
        bx = bar_x + int((b_s / dur) * bar_w)
        cv2.line(disp, (bx, bar_y - 3), (bx, bar_y + bar_h + 3), COLOR_L1_YELLOW, 2)
    # Playhead
    px = bar_x + int((now_sec / dur) * bar_w)
    cv2.line(disp, (px, bar_y - 5), (px, bar_y + bar_h + 5), COLOR_WHITE, 2)
    cv2.rectangle(disp, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), BORDER_SUBTLE, 1)

    # Hotkey cheat sheet (2 compact lines)
    keys1 = "[Space] Phát/Dừng | [A/D] -/+1 frame | [J/L] -/+2s | [[/]] Tốc độ | [2] Nhắm (CLOSED) | [3] UNKNOWN | [B] Blink"
    keys2 = "[4] Híp nhẹ | [5] Híp mạnh | [6] Ngáp | [7] Góc đầu | [8] Ánh sáng/KC | [Z] Undo | [S] Lưu JSON | [Q] Thoát"
    tr.draw_text(disp, keys1, 14, y0 + 36, TEXT_PRIMARY, size=12, max_width=w - 28)
    tr.draw_text(disp, keys2, 14, y0 + 56, TEXT_SECONDARY, size=12, max_width=w - 28)
    if status_msg:
        tr.draw_text(disp, f"Thông báo: {status_msg}", 14, y0 + 74, COLOR_L1_YELLOW, size=12, bold=True, max_width=w - 28)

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

    if out_path.is_file():
        timeline = AnnotationTimeline.load_existing(
            out_path, video_path_rel=rel_vid, duration_sec=duration_sec, fps=fps
        )
        status_msg = f"Đã nạp lại file gán nhãn sẵn có: {out_path.name}"
    else:
        timeline = AnnotationTimeline(
            session_id=vpath.stem,
            split=split,
            subject_id=subject_id,
            video_path_rel=rel_vid,
            duration_sec=duration_sec,
            fps=fps,
        )
        status_msg = "Mặc định toàn video là OPEN. Bấm Space để phát, [2] đánh dấu CLOSED, [B] đánh dấu Blink."

    win_name = f"Gán nhãn RGB — {vpath.name}"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow(win_name, 1280, 720)

    speeds = [0.25, 0.5, 1.0, 2.0]
    speed_idx = 1  # Start at 0.5x so Owner catches blinks easily
    paused = True
    frame_idx = 0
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
        frame_idx, cur_frame, now_sec = _seek_and_read(0)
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
                if timeline.dirty:
                    timeline.save_json(out_path, confirmed_by_owner=True)
                    print(f"[RGB Annotator] Tự động lưu trước khi thoát -> {out_path}")
                break
            elif key == ord(" "):
                paused = not paused
            elif key in (ord("d"), ord("D"), ord(".")):
                paused = True
                frame_idx, cur_frame, now_sec = _seek_and_read(frame_idx + 1)
            elif key in (ord("a"), ord("A"), ord(",")):
                paused = True
                frame_idx, cur_frame, now_sec = _seek_and_read(frame_idx - 1)
            elif key in (ord("l"), ord("L")):
                frame_idx, cur_frame, now_sec = _seek_and_read(frame_idx + int(round(2.0 * fps)))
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
            elif chr(key) in CONTEXT_HOTKEYS if key < 128 else False:
                ctx_key, _label_vi = CONTEXT_HOTKEYS[chr(key)]
                status_msg = timeline.toggle_context(ctx_key, now_sec)
            elif key in (ord("z"), ord("Z")):
                status_msg = "Đã hoàn tác (Undo)." if timeline.undo() else "Không còn thao tác để hoàn tác."
            elif key in (ord("s"), ord("S")):
                timeline.save_json(out_path, confirmed_by_owner=True)
                status_msg = f"ĐÃ LƯU THÀNH CÔNG -> {out_path.name}"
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
                else:
                    paused = True
                    status_msg = "Đã hết video. Bấm [S] để lưu JSON hoặc [J]/[A] để xem lại."

            try:
                if cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1:
                    break
            except Exception:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()

    return out_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Local single-hotkey RGB video ground-truth annotator (DMS-ML-04 Phase B)."
    )
    parser.add_argument("--video", required=True, help="Path to local RGB video (e.g. data/local_rgb/dev/videos/rgb_dev_s01_001.mp4)")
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
