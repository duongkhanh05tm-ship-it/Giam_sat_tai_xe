"""PySide6 cooperative worker thread, bounded 1-slot frame buffer, and async history loader.

Architecture guarantees (DMS-UI-01 Phase C & H):
- Inference runs on ONE worker thread (`MonitoringWorker(QThread)`) using the single canonical
  `MonitoringEngine`, `VideoSource`, `AlertSystem`, and `SessionLogger`.
- ZERO QWidget calls from worker thread; communicates strictly via Qt Signals & bounded slot.
- `LatestFrameSlot` enforces max buffer size = 1 for display frames so the UI event queue
  NEVER grows unboundedly; dropped display frames NEVER skip inference frames (temporal
  detector receives 100% of frames with exact timestamps!).
- Cooperative stop via `threading.Event()` (NEVER uses `QThread.terminate()`).
- `SessionHistoryLoader(QThread)` parses CSV logs off the UI thread so large logs never freeze UI.
"""

from __future__ import annotations

from collections import deque
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import threading
import time
from typing import Any

import cv2
from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QImage

from src.alert_system import AlertSystem
from src.calibration import CalibrationProfile, CalibrationProgressInfo
from src.config import BaselineConfig
from src.head_pose import ArbitratedAlert, HeadPoseSnapshot
from src.hud import draw_eye_contours
from src.monitoring_engine import MonitoringEngine
from src.session_logger import SessionLogger
from src.temporal_detector import DriverStateSnapshot
from src.ui.widgets import bgr_to_owned_qimage
from src.video_source import VideoSource


@dataclass
class DisplayFramePacket:
    """Thread-safe packet holding Qt-owned QImages and immutable telemetry for the UI."""

    frame_qimage: QImage
    left_roi_qimage: QImage | None
    right_roi_qimage: QImage | None
    snapshot: DriverStateSnapshot
    head_snapshot: HeadPoseSnapshot
    arbitrated_alert: ArbitratedAlert
    calibration_profile: CalibrationProfile | None
    calibration_info: CalibrationProgressInfo | None
    inference_fps: float
    inference_ms: float
    elapsed_session_sec: float
    frame_index: int
    total_video_frames: int
    video_fps: float
    display_frames_dropped: int


class LatestFrameSlot:
    """Bounded 1-slot thread-safe display buffer (latest-frame policy, max_size=1)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._latest: DisplayFramePacket | None = None
        self.frames_pushed: int = 0
        self.frames_popped: int = 0
        self.display_frames_dropped: int = 0

    @property
    def max_size(self) -> int:
        return 1

    def push(self, packet: DisplayFramePacket) -> bool:
        """Store latest packet; return True if slot was empty (caller should emit signal)."""
        with self._lock:
            was_empty = self._latest is None
            if not was_empty:
                self.display_frames_dropped += 1
            self._latest = packet
            self.frames_pushed += 1
            return was_empty

    def pop(self) -> DisplayFramePacket | None:
        with self._lock:
            pkt = self._latest
            self._latest = None
            if pkt is not None:
                self.frames_popped += 1
            return pkt

    def clear(self) -> None:
        with self._lock:
            self._latest = None


@dataclass
class SessionFinishedSummary:
    """Final session statistics emitted once MonitoringWorker cleans up."""

    source_desc: str
    is_live: bool
    ended_reason: str  # "STOPPED" | "EOF" | "ERROR"
    frames_processed: int
    faces_detected: int
    blink_count: int
    eye_episode_count: int
    head_episode_count: int
    duration_sec: float
    avg_inference_fps: float
    display_frames_dropped: int
    log_path: str | None
    calibration_ok: bool | None
    calibration_thr: float | None
    error_message: str = ""


class MonitoringWorker(QThread):
    """Canonical worker running MonitoringEngine + AlertSystem + SessionLogger off UI thread."""

    frame_available = Signal()
    status_changed = Signal(str, str)       # (state_code, vi_message)
    error_occurred = Signal(str)
    session_finished = Signal(object)       # SessionFinishedSummary

    def __init__(
        self,
        *,
        source: str | int,
        config: BaselineConfig,
        mode: str = "hybrid",
        compare_mode: bool = True,
        run_calibration: bool = True,
        enable_log: bool = True,
        show_overlay: bool = True,
        technical_mode: bool = False,
        pace_realtime: bool = False,
        max_frames: int | None = None,
        frame_slot: LatestFrameSlot | None = None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._source = source
        self._config = BaselineConfig(**config.to_dict())
        self._mode = mode
        self._compare_mode = bool(compare_mode)
        self._run_calibration = bool(run_calibration)
        self._enable_log = bool(enable_log)
        self._max_frames = max_frames
        self._pace_realtime = bool(pace_realtime)

        self.frame_slot = frame_slot if frame_slot is not None else LatestFrameSlot()

        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self._recal_event = threading.Event()
        self._state_lock = threading.Lock()
        self._show_overlay = bool(show_overlay)
        self._technical_mode = bool(technical_mode)
        self._audio_enabled = bool(self._config.enable_audio)
        self._head_warning_enabled = bool(self._config.enable_head_pose_warning)
        self._head_warning_dirty = False
        self._audio_dirty = False

    def request_stop(self) -> None:
        self._stop_event.set()
        self._pause_event.clear()

    def set_paused(self, paused: bool) -> None:
        if paused:
            self._pause_event.set()
        else:
            self._pause_event.clear()

    def request_recalibration(self) -> None:
        self._recal_event.set()

    def set_overlay_enabled(self, enabled: bool) -> None:
        with self._state_lock:
            self._show_overlay = bool(enabled)

    def set_technical_mode(self, enabled: bool) -> None:
        with self._state_lock:
            self._technical_mode = bool(enabled)

    def set_audio_enabled(self, enabled: bool) -> None:
        with self._state_lock:
            self._audio_enabled = bool(enabled)
            self._audio_dirty = True

    def set_head_pose_warning_enabled(self, enabled: bool) -> None:
        with self._state_lock:
            self._head_warning_enabled = bool(enabled)
            self._head_warning_dirty = True

    def run(self) -> None:  # type: ignore[override]
        video: VideoSource | None = None
        engine: MonitoringEngine | None = None
        alerter: AlertSystem | None = None
        session_logger: SessionLogger | None = None

        ended_reason = "STOPPED"
        error_msg = ""
        is_live = isinstance(self._source, int)
        t_start_wall = time.perf_counter()
        last_ts_sec = 0.0
        frame_times: deque[float] = deque(maxlen=30)
        inf_fps = 0.0
        inf_ms_list: list[float] = []

        try:
            self.status_changed.emit("OPENING", "Đang mở nguồn camera/video và nạp mô hình…")
            engine = MonitoringEngine(
                config=self._config,
                mode=self._mode,
                compare_mode=self._compare_mode,
                run_calibration=self._run_calibration,
            )
            alerter = AlertSystem(
                cooldown_sec=self._config.alert_cooldown_sec,
                enable_audio=self._audio_enabled,
                repeat_intervals={
                    1: self._config.alert_repeat_level1_sec,
                    2: self._config.alert_repeat_level2_sec,
                    3: self._config.alert_repeat_level3_sec,
                },
                config=self._config,
            )

            video = VideoSource(
                source=self._source,
                width=self._config.camera_width,
                height=self._config.camera_height,
            )
            is_live = video.is_live
            total_video_frames = 0 if is_live else max(0, int(video._cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0))
            video_fps = float(video.nominal_fps or 30.0)
            source_type = "webcam" if is_live else "video"

            if self._enable_log:
                session_logger = SessionLogger(
                    log_dir=self._config.log_dir,
                    log_interval_sec=self._config.csv_log_interval_sec,
                    flush_interval_sec=self._config.csv_flush_interval_sec,
                    source_type=source_type,
                )
                session_logger.write_metadata(
                    str(self._source),
                    self._config.to_dict(),
                    None,
                    extra_meta=engine.build_session_extra_meta(),
                )

            self.status_changed.emit(
                "CALIBRATING" if self._run_calibration else "MONITORING",
                "Đang hiệu chuẩn (nhìn thẳng, mở mắt tự nhiên)…" if self._run_calibration else "Đang giám sát",
            )
            t_start_wall = time.perf_counter()
            prev_video_ts = None

            while not self._stop_event.is_set():
                if self._max_frames is not None and engine.frames_processed >= self._max_frames:
                    ended_reason = "EOF"
                    break

                if self._pause_event.is_set():
                    if alerter is not None:
                        alerter.clear()
                    time.sleep(0.03)
                    continue

                # Apply live user control updates safely
                if self._recal_event.is_set():
                    self._recal_event.clear()
                    engine.request_recalibration()
                    alerter.clear()
                    self.status_changed.emit("CALIBRATING", "Đang hiệu chuẩn lại (nhìn thẳng, mở mắt tự nhiên)…")

                with self._state_lock:
                    show_overlay = self._show_overlay
                    tech_mode = self._technical_mode
                    if self._head_warning_dirty:
                        engine.set_head_pose_warning_enabled(self._head_warning_enabled)
                        self._head_warning_dirty = False
                    if self._audio_dirty:
                        if not self._audio_enabled:
                            alerter.clear()
                        self._audio_dirty = False
                    audio_now = self._audio_enabled

                tf0 = time.perf_counter()
                packet = video.read()
                if packet is None:
                    ended_reason = "EOF"
                    break

                # Optional real-time pacing for video playback (never changes video timestamps!)
                if not is_live and self._pace_realtime and prev_video_ts is not None:
                    target_dt = max(0.0, packet.timestamp_sec - prev_video_ts)
                    elapsed_dt = time.perf_counter() - tf0
                    if target_dt > elapsed_dt and target_dt < 1.0:
                        rem = target_dt - elapsed_dt
                        if self._stop_event.wait(timeout=rem):
                            break
                prev_video_ts = packet.timestamp_sec
                last_ts_sec = packet.timestamp_sec

                res = engine.process_frame(
                    packet.frame,
                    timestamp_sec=packet.timestamp_sec,
                    timestamp_ms=packet.timestamp_ms,
                    extract_contours=show_overlay,
                    extract_roi_when_ear=tech_mode,
                )
                inf_ms = (time.perf_counter() - tf0) * 1000.0
                inf_ms_list.append(inf_ms)

                now_p = time.perf_counter()
                frame_times.append(now_p)
                if len(frame_times) >= 2:
                    span = frame_times[-1] - frame_times[0]
                    inf_fps = (len(frame_times) - 1) / span if span > 1e-6 else 0.0

                if res.calibration_just_finished and res.calibration_profile is not None:
                    if session_logger is not None:
                        session_logger.write_metadata(
                            str(self._source),
                            self._config.to_dict(),
                            res.calibration_profile,
                            extra_meta=engine.build_session_extra_meta(),
                        )
                    self.status_changed.emit("MONITORING", "Đang giám sát")

                # Single AlertSystem controlled strictly by canonical AlertArbitrator
                if audio_now and res.arbitrated_alert.audio_level > 0:
                    alerter.trigger(res.arbitrated_alert.audio_level)
                else:
                    alerter.clear()

                if session_logger is not None:
                    session_logger.log_snapshot(
                        res.snapshot,
                        packet.timestamp_ms,
                        inf_fps,
                        frame_index=engine.frames_processed,
                        head_orientation=res.head_snapshot.head_orientation,
                        head_cal_status=res.head_snapshot.calibration_status,
                        alert_source=res.arbitrated_alert.active_source,
                        head_distraction_episodes=res.head_snapshot.distraction_episode_count,
                    )

                # Prepare Qt-owned QImage copy for display (never mutating raw inference buffer)
                disp = packet.frame.copy() if (show_overlay or (is_live and self._config.mirror_webcam)) else packet.frame
                if show_overlay and res.left_contour is not None and res.right_contour is not None:
                    draw_eye_contours(disp, res.left_contour, res.right_contour, res.snapshot.eye_state)
                if is_live and self._config.mirror_webcam:
                    disp = cv2.flip(disp, 1)

                frame_qimg = bgr_to_owned_qimage(disp)
                left_roi_qimg = right_roi_qimg = None
                if tech_mode and res.dual_roi is not None:
                    if res.dual_roi.left.roi_bgr is not None and res.dual_roi.left.roi_bgr.size > 0:
                        left_roi_qimg = bgr_to_owned_qimage(res.dual_roi.left.roi_bgr)
                    if res.dual_roi.right.roi_bgr is not None and res.dual_roi.right.roi_bgr.size > 0:
                        right_roi_qimg = bgr_to_owned_qimage(res.dual_roi.right.roi_bgr)

                pkt = DisplayFramePacket(
                    frame_qimage=frame_qimg,
                    left_roi_qimage=left_roi_qimg,
                    right_roi_qimage=right_roi_qimg,
                    snapshot=res.snapshot,
                    head_snapshot=res.head_snapshot,
                    arbitrated_alert=res.arbitrated_alert,
                    calibration_profile=res.calibration_profile,
                    calibration_info=res.calibration_info,
                    inference_fps=round(inf_fps, 1),
                    inference_ms=round(inf_ms, 2),
                    elapsed_session_sec=round(last_ts_sec if not is_live else (time.perf_counter() - t_start_wall), 2),
                    frame_index=engine.frames_processed,
                    total_video_frames=total_video_frames,
                    video_fps=video_fps,
                    display_frames_dropped=self.frame_slot.display_frames_dropped,
                )
                if self.frame_slot.push(pkt):
                    self.frame_available.emit()

            cal_final = engine.finalize_if_calibrating()
            if session_logger is not None and cal_final is not None:
                session_logger.write_metadata(
                    str(self._source),
                    self._config.to_dict(),
                    cal_final,
                    extra_meta=engine.build_session_extra_meta(),
                )

        except Exception as exc:
            ended_reason = "ERROR"
            raw_msg = str(exc)
            if isinstance(exc, FileNotFoundError) or "neither a webcam index nor an existing file" in raw_msg or "Could not open video source" in raw_msg:
                error_msg = f"Không thể mở nguồn camera/video ({self._source}): {raw_msg}"
            else:
                error_msg = f"Lỗi xử lý luồng giám sát: {raw_msg}"
            self.error_occurred.emit(error_msg)
        finally:
            self.status_changed.emit("STOPPING", "Đang giải phóng tài nguyên…")
            if alerter is not None:
                try:
                    alerter.close()
                except Exception:
                    pass
            log_path = None
            if session_logger is not None:
                log_path = session_logger.get_path()
                try:
                    session_logger.close()
                except Exception:
                    pass
            if engine is not None:
                try:
                    engine.close()
                except Exception:
                    pass
            if video is not None:
                try:
                    video.release()
                except Exception:
                    pass

            avg_fps = (
                round(1000.0 / (sum(inf_ms_list) / len(inf_ms_list)), 2)
                if inf_ms_list
                else 0.0
            )
            last_snap = engine.last_snapshot if engine is not None else None
            cal_p = engine.calibration_profile if engine is not None else None
            summary = SessionFinishedSummary(
                source_desc=str(self._source),
                is_live=is_live,
                ended_reason=ended_reason,
                frames_processed=engine.frames_processed if engine is not None else 0,
                faces_detected=engine.faces_detected if engine is not None else 0,
                blink_count=last_snap.blink_count if last_snap is not None else 0,
                eye_episode_count=last_snap.episode_count if last_snap is not None else 0,
                head_episode_count=engine.head_analyzer._episode_count if engine is not None else 0,
                duration_sec=round(last_ts_sec if not is_live else (time.perf_counter() - t_start_wall), 2),
                avg_inference_fps=avg_fps,
                display_frames_dropped=self.frame_slot.display_frames_dropped,
                log_path=log_path,
                calibration_ok=cal_p.calibrated if cal_p is not None else None,
                calibration_thr=cal_p.ear_threshold if cal_p is not None else None,
                error_message=error_msg,
            )
            self.session_finished.emit(summary)


@dataclass
class SessionHistoryRecord:
    """Parsed summary of one historical CSV session log (read asynchronously)."""

    session_id: str
    csv_path: str
    created_at: str
    source_type: str
    active_mode: str
    duration_sec: float
    row_count: int
    blink_count: int
    eye_episodes: int
    head_episodes: int
    tracking_ok_pct: float
    l1_rows: int
    l2_rows: int
    l3_rows: int
    head_warn_rows: int
    # Downsampled timelines for chart rendering (max 600 points per session)
    ts_series: list[float]
    ear_series: list[float | None]
    yaw_series: list[float | None]
    pitch_series: list[float | None]
    alert_series: list[int]


def parse_session_csv_record(csv_path: Path, max_timeline_points: int = 600) -> SessionHistoryRecord:
    """Parse one existing SessionLogger CSV (+ optional .meta.json) safely and backward-compatibly."""
    meta_path = csv_path.with_suffix(".meta.json")
    meta: dict[str, Any] = {}
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except Exception:
            meta = {}

    rows: list[dict[str, str]] = []
    with csv_path.open("r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(r)

    session_id = str(meta.get("session_id") or csv_path.stem)
    created_at = str(meta.get("created_at") or (rows[0].get("timestamp", "") if rows else ""))
    source_type = str(meta.get("source_type") or (rows[0].get("source_type", "unknown") if rows else "unknown"))
    active_mode = str(meta.get("active_mode") or (rows[0].get("active_mode", "ear") if rows else "ear"))

    if not rows:
        return SessionHistoryRecord(
            session_id=session_id,
            csv_path=str(csv_path),
            created_at=created_at,
            source_type=source_type,
            active_mode=active_mode,
            duration_sec=0.0,
            row_count=0,
            blink_count=0,
            eye_episodes=0,
            head_episodes=0,
            tracking_ok_pct=0.0,
            l1_rows=0,
            l2_rows=0,
            l3_rows=0,
            head_warn_rows=0,
            ts_series=[],
            ear_series=[],
            yaw_series=[],
            pitch_series=[],
            alert_series=[],
        )

    def _f(val: str | None) -> float | None:
        if val is None or val == "":
            return None
        try:
            return float(val)
        except ValueError:
            return None

    def _i(val: str | None) -> int:
        if val is None or val == "":
            return 0
        try:
            return int(float(val))
        except ValueError:
            return 0

    t_first = _f(rows[0].get("elapsed_sec")) or 0.0
    t_last = _f(rows[-1].get("elapsed_sec")) or t_first
    duration_sec = max(0.0, t_last - t_first)
    blinks = max(_i(r.get("blink_count")) for r in rows)
    eye_eps = max(_i(r.get("episode_count")) for r in rows)
    head_eps = max(_i(r.get("head_distraction_episodes")) for r in rows)
    trk_ok = sum(1 for r in rows if r.get("tracking_status") == "TRACKING_OK")
    l1 = sum(1 for r in rows if _i(r.get("alert_level")) == 1)
    l2 = sum(1 for r in rows if _i(r.get("alert_level")) == 2)
    l3 = sum(1 for r in rows if _i(r.get("alert_level")) >= 3)
    hw = sum(1 for r in rows if r.get("head_state") == "DISTRACTION_WARNING")

    stride = max(1, len(rows) // max_timeline_points)
    sampled = rows[::stride]
    return SessionHistoryRecord(
        session_id=session_id,
        csv_path=str(csv_path),
        created_at=created_at[:19],
        source_type=source_type,
        active_mode=active_mode,
        duration_sec=round(duration_sec, 1),
        row_count=len(rows),
        blink_count=blinks,
        eye_episodes=eye_eps,
        head_episodes=head_eps,
        tracking_ok_pct=round(trk_ok / len(rows) * 100.0, 1),
        l1_rows=l1,
        l2_rows=l2,
        l3_rows=l3,
        head_warn_rows=hw,
        ts_series=[(_f(r.get("elapsed_sec")) or 0.0) for r in sampled],
        ear_series=[_f(r.get("ear_avg")) for r in sampled],
        yaw_series=[_f(r.get("rel_yaw_deg")) for r in sampled],
        pitch_series=[_f(r.get("rel_pitch_deg")) for r in sampled],
        alert_series=[_i(r.get("alert_level")) for r in sampled],
    )


class SessionHistoryLoader(QThread):
    """Asynchronous loader for logs/session_*.csv (never blocks Qt UI thread)."""

    loaded = Signal(list)   # list[SessionHistoryRecord]
    failed = Signal(str)

    def __init__(self, log_dir: str | Path = "logs", max_sessions: int = 100, parent=None) -> None:
        super().__init__(parent)
        self._log_dir = Path(log_dir)
        self._max_sessions = int(max_sessions)

    def run(self) -> None:  # type: ignore[override]
        try:
            if not self._log_dir.is_dir():
                self.loaded.emit([])
                return
            files = sorted(self._log_dir.glob("session_*.csv"), key=lambda p: p.stat().st_mtime, reverse=True)
            records: list[SessionHistoryRecord] = []
            for p in files[: self._max_sessions]:
                try:
                    records.append(parse_session_csv_record(p))
                except Exception:
                    continue
            self.loaded.emit(records)
        except Exception as exc:
            self.failed.emit(str(exc))
