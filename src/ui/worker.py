"""PySide6 cooperative worker thread, bounded 1-slot frame buffer, and async history loader.

Architecture guarantees (DMS-UI-01 Phase C & H):
- Inference runs on ONE Python-managed thread using the single canonical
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
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import dataclass
import json
import logging
import math
from pathlib import Path
import threading
import time
from typing import Any, Callable, NamedTuple

import cv2
from PySide6.QtCore import QObject, QThread, Signal
from PySide6.QtGui import QImage

from src.alert_system import AlertSystem
from src.calibration import CalibrationProfile, CalibrationProgressInfo
from src.config import BaselineConfig
from src.head_pose import ArbitratedAlert, HeadPoseSnapshot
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
    capture_started: float = 0.0
    # Detached source pixels, only for Qt painting after inference (at most 2 x 16).
    contours: tuple[tuple[tuple[int, int], ...], ...] = ()
    mirrored: bool = False


class LatestFrameSlot:
    """Bounded 1-slot thread-safe display buffer (latest-frame policy, max_size=1)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._latest: DisplayFramePacket | QImage | None = None
        self.frames_pushed: int = 0
        self.frames_popped: int = 0
        self.display_frames_dropped: int = 0

    @property
    def max_size(self) -> int:
        return 1

    def push(self, packet: DisplayFramePacket | QImage) -> bool:
        """Preview images share the slot but are never counted as inference packets."""
        with self._lock:
            was_empty = self._latest is None
            if not was_empty and not isinstance(self._latest, QImage):
                self.display_frames_dropped += 1
            self._latest = packet
            if not isinstance(packet, QImage):
                self.frames_pushed += 1
            return was_empty

    def pop(self) -> DisplayFramePacket | QImage | None:
        with self._lock:
            pkt = self._latest
            self._latest = None
            if pkt is not None and not isinstance(pkt, QImage):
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


class MonitoringWorker(QObject):
    """One cooperative thread per session, with Qt signals for delivery.

    On CPython 3.12, threading.current_thread() inside an externally created
    QThread can leave a dummy thread registered after exit. MediaPipe's serial
    dispatcher calls it. A Python-created thread unregisters itself on exit.
    """

    finished = Signal()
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
        camera_preview: bool = False,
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
        self._camera_preview = camera_preview and isinstance(source, int)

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
        self._thread = threading.Thread(target=self._run_session, name="MonitoringWorker", daemon=False)

    def start(self) -> None:
        self._thread.start()

    def _run_session(self) -> None:
        try:
            self.run()
        finally:
            self.finished.emit()

    def isRunning(self) -> bool:
        return self._thread.is_alive()

    def wait(self, wait_ms: int | None = None) -> bool:
        if self.isRunning():
            self._thread.join(None if wait_ms is None else max(0, wait_ms) / 1000)
        return not self.isRunning()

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

    def set_head_pose_warning_enabled(self, enabled: bool) -> None:
        with self._state_lock:
            self._head_warning_enabled = bool(enabled)
            self._head_warning_dirty = True

    def _open_source(self) -> VideoSource:
        return VideoSource(source=self._source, width=self._config.camera_width,
                           height=self._config.camera_height)

    def _create_engine(self) -> MonitoringEngine:
        return MonitoringEngine(config=self._config, mode=self._mode,
                                compare_mode=self._compare_mode, run_calibration=self._run_calibration)

    def _preview_once(self, video: VideoSource) -> None:
        # DirectShow may return intermittent empty reads during warmup.
        # Retry on the same capture, only before calibration starts.
        deadline = time.monotonic() + 1.2
        packet = video.read()
        while packet is None and time.monotonic() < deadline:
            if self._stop_event.wait(.04):
                return
            packet = video.read()
        if self._stop_event.is_set():
            return
        if packet is None:
            raise RuntimeError("Không đọc được hình từ camera.")
        pixels = cv2.flip(packet.frame, 1) if self._config.mirror_webcam else packet.frame
        if self.frame_slot.push(bgr_to_owned_qimage(pixels)):
            self.frame_available.emit()

    def run(self) -> None:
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
        inference_ms_total = 0.0

        try:
            if self._stop_event.is_set():
                return
            if self._camera_preview:
                self.status_changed.emit("OPENING", "Đang mở camera")
                video = self._open_source()
                if self._stop_event.is_set():
                    return
                self._preview_once(video)
                if self._stop_event.is_set():
                    return
                self.status_changed.emit("INITIALIZING", "Đang nạp mô hình")
                # Only construction runs on the helper. Capture, inference and
                # disposal stay on this worker. Never reopen the camera.
                with ThreadPoolExecutor(max_workers=1, thread_name_prefix="ModelInit") as loader:
                    pending = loader.submit(self._create_engine)
                    try:
                        while not pending.done() and not self._stop_event.is_set():
                            self._preview_once(video)
                        if self._stop_event.is_set():
                            video.release()
                            video = None
                    finally:
                        # Also take ownership on preview failure so cleanup closes the engine.
                        engine = pending.result()
            else:
                self.status_changed.emit("INITIALIZING", "Đang nạp mô hình")
                engine = self._create_engine()
            if self._stop_event.is_set():
                return
            if video is None:
                self.status_changed.emit("OPENING", "Đang mở nguồn")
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

            if self._stop_event.is_set():
                return
            if video is None:
                video = self._open_source()
            if self._stop_event.is_set():
                return
            is_live = video.is_live
            total_video_frames = video.frame_count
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

            if self._camera_preview:
                video.finish_camera_preview()
            self.status_changed.emit(
                "CALIBRATING" if self._run_calibration else "MONITORING",
                "Đang hiệu chuẩn (nhìn thẳng, mở mắt tự nhiên)…" if self._run_calibration else "Đang giám sát",
            )
            t_start_wall = time.perf_counter()
            playback_origin = None

            while not self._stop_event.is_set():
                if self._max_frames is not None and engine.frames_processed >= self._max_frames:
                    ended_reason = "EOF"
                    break

                if self._pause_event.is_set():
                    if alerter is not None:
                        alerter.clear()
                    playback_origin = None
                    self._stop_event.wait(0.03)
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
                    audio_now = self._audio_enabled and (is_live or self._pace_realtime)

                if audio_now and not alerter.enable_audio:
                    alerter.close()
                    alerter = AlertSystem(enable_audio=True, config=self._config)
                elif not audio_now and alerter.enable_audio:
                    alerter.clear()

                capture_started = tf0 = time.perf_counter()
                packet = video.read()
                if packet is None:
                    if is_live or not engine.frames_processed:
                        raise RuntimeError("Không đọc được khung hình từ nguồn camera/video.")
                    ended_reason = "EOF"
                    break

                # Anchor playback to source PTS so inference time is not added to each interval.
                if not is_live and self._pace_realtime:
                    if playback_origin is None:
                        playback_origin = tf0 - packet.timestamp_sec
                    deadline = playback_origin + packet.timestamp_sec
                    while not self._stop_event.is_set() and not self._pause_event.is_set():
                        remaining = deadline - time.perf_counter()
                        if remaining <= 0:
                            break
                        self._stop_event.wait(min(remaining, 0.03))
                    if self._stop_event.is_set():
                        break
                    if self._pause_event.is_set():
                        alerter.clear()
                        while self._pause_event.is_set() and not self._stop_event.wait(0.03):
                            continue
                        if self._stop_event.is_set():
                            break
                        playback_origin = time.perf_counter() - packet.timestamp_sec
                    tf0 = time.perf_counter()
                last_ts_sec = packet.timestamp_sec

                res = engine.process_frame(
                    packet.frame,
                    timestamp_sec=packet.timestamp_sec,
                    timestamp_ms=packet.timestamp_ms,
                    extract_contours=show_overlay,
                    extract_roi_when_ear=tech_mode,
                )
                inf_ms = (time.perf_counter() - tf0) * 1000.0
                inference_ms_total += inf_ms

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
                if (audio_now and res.arbitrated_alert.audio_level > 0
                        and not self._stop_event.is_set() and not self._pause_event.is_set()):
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

                # Keep the display image clean. The canvas draws only displayed contours,
                # in screen coordinates so a large preview cannot amplify the stroke.
                contours = ()
                if show_overlay and res.left_contour is not None and res.right_contour is not None:
                    contours = tuple(tuple(map(tuple, points.tolist()))
                                     for points in (res.left_contour, res.right_contour))
                mirrored = is_live and self._config.mirror_webcam
                frame_qimg = bgr_to_owned_qimage(cv2.flip(packet.frame, 1) if mirrored else packet.frame)
                left_roi_qimg = right_roi_qimg = None
                if tech_mode and res.dual_roi is not None:
                    if res.dual_roi.left.roi_bgr is not None and res.dual_roi.left.roi_bgr.size > 0:
                        left_roi_qimg = bgr_to_owned_qimage(res.dual_roi.left.roi_bgr)
                    if res.dual_roi.right.roi_bgr is not None and res.dual_roi.right.roi_bgr.size > 0:
                        right_roi_qimg = bgr_to_owned_qimage(res.dual_roi.right.roi_bgr)

                pkt = DisplayFramePacket(
                    capture_started=capture_started,
                    contours=contours,
                    mirrored=mirrored,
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
            log_path = session_logger.get_path() if session_logger else None
            for resource in (alerter, session_logger, engine, video):
                if resource is None:
                    continue
                try:
                    if resource is video:
                        video.release()
                    else:
                        resource.close()
                except Exception as exc:
                    logging.getLogger(__name__).exception("Session cleanup failed")
                    ended_reason = "ERROR"
                    error_msg += f" Lỗi đóng {type(resource).__name__}: {exc}"
                    self.error_occurred.emit(error_msg)
            avg_fps = (
                round(1000.0 * engine.frames_processed / inference_ms_total, 2)
                if engine and inference_ms_total > 0 else 0.0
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
                duration_sec=round(time.perf_counter() - t_start_wall, 2)
                if is_live and engine is not None and engine.frames_processed else round(last_ts_sec, 2),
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


def _finite(value: str | None) -> float | None:
    if not value:
        return None
    try:
        number = float(value)
    except ValueError:
        return None
    return number if math.isfinite(number) else None


class _ChartPoint(NamedTuple):
    timestamp: float
    values: tuple[float | None, ...]
    level: int
    index: int
    last_missing: tuple[int, ...]


def parse_session_csv_record(
    csv_path: Path, max_timeline_points: int = 600, *, cancelled: Callable[[], bool] | None = None
) -> SessionHistoryRecord:
    """Stream counters over every row, retaining only a bounded chart and its last point."""
    if max_timeline_points < 2:
        raise ValueError("A timeline needs at least two endpoints")
    meta_path = csv_path.with_suffix(".meta.json")
    meta: dict[str, Any] = {}
    if meta_path.is_file():
        try:
            parsed = json.loads(meta_path.read_text(encoding="utf-8"))
            if not isinstance(parsed, dict):
                raise ValueError("Expected metadata object")
            meta = parsed
        except (OSError, ValueError) as exc:
            logging.getLogger(__name__).warning("Using CSV without %s: %s", meta_path.name, exc)

    first = {}
    start = end = None
    n = blinks = eye_eps = head_eps = trk_ok = head_warn = 0
    levels = [0, 0, 0, 0]
    stride = 1
    sampled = []
    # Track gaps independently. A single missing value can otherwise disappear
    # when we double the stride or skip a row in a long session.
    missing = [-1, -1, -1]
    last = None
    with csv_path.open("r", encoding="utf-8-sig", errors="replace", newline="") as stream:
        for row in csv.DictReader(stream):
            if cancelled and cancelled():
                raise InterruptedError("History load cancelled")
            if n == 0:
                first = row
            ts = _finite(row.get("elapsed_sec"))
            if ts is not None:
                if start is None:
                    start = ts
                end = ts
            blinks = max(blinks, int(_finite(row.get("blink_count")) or 0))
            eye_eps = max(eye_eps, int(_finite(row.get("episode_count")) or 0))
            head_eps = max(head_eps, int(_finite(row.get("head_distraction_episodes")) or 0))
            trk_ok += row.get("tracking_status") == "TRACKING_OK"
            head_warn += row.get("head_state") == "DISTRACTION_WARNING"
            level = int(_finite(row.get("alert_level")) or 0)
            level = level if 0 <= level <= 3 else 0
            levels[level] += 1
            values = (_finite(row.get("ear_avg")), _finite(row.get("rel_yaw_deg")),
                      _finite(row.get("rel_pitch_deg")))
            for index, value in enumerate(values):
                if value is None:
                    missing[index] = n
            last = _ChartPoint(end or 0.0, values, level, n, tuple(missing))
            if n % stride == 0:
                if len(sampled) >= max_timeline_points:
                    sampled = sampled[::2]
                    stride *= 2
                if n % stride == 0:
                    sampled.append(last)
            n += 1
    if last is not None and sampled[-1] is not last:
        if len(sampled) == max_timeline_points:
            sampled.pop()
        sampled.append(last)

    def timeline(channel):
        data = [point.values[channel] for point in sampled]
        for i in range(1, len(sampled)):
            # Mask one bucket, without shifting timestamps or adding chart points.
            previous, current = sampled[i - 1], sampled[i]
            if previous.index < current.last_missing[channel] < current.index and data[i - 1] is not None:
                pos = i - 1 if i > 1 and i == len(data) - 1 else i
                data[pos] = None
        return data

    return SessionHistoryRecord(
        session_id=str(meta.get("session_id") or csv_path.stem),
        csv_path=str(csv_path),
        created_at=str(meta.get("created_at") or first.get("timestamp") or "")[:19],
        source_type=str(meta.get("source_type") or first.get("source_type") or "unknown"),
        active_mode=str(meta.get("active_mode") or first.get("active_mode") or "ear"),
        duration_sec=round(max(0.0, (end or 0.0) - (start or 0.0)), 1),
        row_count=n, blink_count=blinks, eye_episodes=eye_eps, head_episodes=head_eps,
        tracking_ok_pct=round(100 * trk_ok / n, 1) if n else 0.0,
        l1_rows=levels[1], l2_rows=levels[2], l3_rows=levels[3], head_warn_rows=head_warn,
        ts_series=[x.timestamp for x in sampled], ear_series=timeline(0),
        yaw_series=timeline(1), pitch_series=timeline(2),
        alert_series=[x.level for x in sampled],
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
                if self.isInterruptionRequested():
                    return
                try:
                    records.append(parse_session_csv_record(p, cancelled=self.isInterruptionRequested))
                except InterruptedError:
                    return
                except (OSError, csv.Error, ValueError) as exc:
                    logging.getLogger(__name__).warning("Cannot read %s: %s", p.name, exc)
            if not self.isInterruptionRequested():
                self.loaded.emit(records)
        except OSError as exc:
            self.failed.emit(str(exc))
