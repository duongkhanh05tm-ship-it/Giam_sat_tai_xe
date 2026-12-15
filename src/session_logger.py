"""Buffered session CSV logger and runtime rotating file logger.

Origin:
- SessionLogger: ADAPTED from A1 (murugavel03/AI-Driver-Drowsiness-Distraction-Monitor,
  commit 0863f68d29bc67cc84259d56567799db9bcac574, utils/session_logger.py, MIT License).
  Copyright (c) 2026 Murugavel J (MIT License) - preserved per THIRD_PARTY_NOTICES.md.
- setup_runtime_logger(): ADAPTED from B6 (kishore1035/Drowsiness-Detector,
  commit 960777e3489fa2a2dc731b6195aeb4ab13917232, main.py RotatingFileHandler, MIT License).
  Copyright (c) 2026 kishore1035 (MIT License) - preserved per THIRD_PARTY_NOTICES.md.

Key fixes & upgrades for DMS-BASE-01:
- Fixed A1 monitor.py bug (`int(elapsed) % 1 == 0`) that logged and flushed on every frame.
- Uses time-interval throttling (csv_log_interval_sec) plus immediate logging on events
  or state transitions, with periodic flushing (csv_flush_interval_sec) and guaranteed
  flush+close via context manager.
- Logs decoupled R01/R02/R03/R07 fields and companion session metadata JSON.
"""

from __future__ import annotations

import csv
from dataclasses import asdict
from datetime import datetime
import json
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
import time
from typing import Any, Callable

from src.calibration import CalibrationProfile
from src.temporal_detector import DriverStateSnapshot


def setup_runtime_logger(
    log_dir: str | Path | None = "logs",
    log_filename: str = "runtime.log",
    level: int = logging.INFO,
) -> logging.Logger:
    """Configure StreamHandler and optional RotatingFileHandler (from B6).

    Pass log_dir=None to avoid creating files (e.g. when --no-log is set).
    """
    app_logger = logging.getLogger("giam_sat_tai_xe")
    app_logger.setLevel(level)
    close_runtime_logger(app_logger)

    formatter = logging.Formatter("%(asctime)s %(levelname)s [%(name)s]: %(message)s")

    if log_dir is not None:
        log_path = Path(log_dir)
        log_path.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            log_path / log_filename,
            maxBytes=1_000_000,
            backupCount=3,
            encoding="utf-8",
        )
        file_handler.setFormatter(formatter)
        app_logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    app_logger.addHandler(stream_handler)

    return app_logger


def close_runtime_logger(app_logger: logging.Logger | None = None) -> None:
    """Close and detach all handlers so log files are not locked on Windows."""
    target = app_logger if app_logger is not None else logging.getLogger("giam_sat_tai_xe")
    for handler in list(target.handlers):
        target.removeHandler(handler)
        try:
            try:
                handler.flush()
            finally:
                handler.close()
        except OSError as exc:
            logging.getLogger(__name__).warning("Runtime log cleanup failed: %s", exc)


class SessionLogger:
    """Buffered CSV session logger with periodic flush and metadata JSON sidecar."""

    SCHEMA_VERSION: str = "dms_ml_03_v1"

    HEADERS: list[str] = [
        "session_id",
        "source_type",
        "timestamp",
        "elapsed_sec",
        "frame_index",
        "source_ts_ms",
        "active_mode",
        "tracking_status",
        "eye_state",
        "ear_eye_state",
        "drowsiness_state",
        "head_state",
        "alert_level",
        "ear_left",
        "ear_right",
        "ear_avg",
        "ear_threshold",
        "svm_left_label",
        "svm_right_label",
        "svm_left_margin",
        "svm_right_margin",
        "roi_quality_left",
        "roi_quality_right",
        "roi_reason_left",
        "roi_reason_right",
        "svm_agg_label",
        "svm_agg_margin",
        "svm_agg_reason",
        "hybrid_reason",
        "hybrid_ear_zone",
        "mar",
        "rel_pitch_deg",
        "rel_yaw_deg",
        "rel_roll_deg",
        "observed_closed_sec",
        "closure_evidence_sec",
        "stable_open_sec",
        "head_deviation_sec",
        "blink_count",
        "episode_count",
        "fps",
        "svm_infer_ms",
        "event",
        # DMS-POSE-01 backward-compatible head-pose & arbitration columns
        "head_orientation",
        "head_cal_status",
        "alert_source",
        "head_distraction_episodes",
    ]

    def __init__(
        self,
        log_dir: str | Path = "logs",
        log_interval_sec: float = 0.25,
        flush_interval_sec: float = 2.0,
        session_prefix: str = "session",
        clock: Callable[[], float] = time.monotonic,
        source_type: str = "unknown",
    ) -> None:
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.log_interval_sec = max(0.0, float(log_interval_sec))
        self.flush_interval_sec = max(0.1, float(flush_interval_sec))
        self._clock = clock
        self.source_type = str(source_type)

        created = datetime.now()
        self.created_at = created.isoformat(timespec="seconds")
        ts = created.strftime("%Y%m%d_%H%M%S_%f")[:-3]
        for attempt in range(100):
            suffix = f"_{attempt}" if attempt else ""
            self.session_id = f"{session_prefix}_{ts}{suffix}"
            self.filepath = self.log_dir / f"{self.session_id}.csv"
            self.metadata_path = self.filepath.with_suffix(".meta.json")
            if self.metadata_path.exists():
                continue
            try:
                self._file = self.filepath.open("x", newline="", encoding="utf-8")
                break
            except FileExistsError:
                continue
        else:
            raise FileExistsError(f"Cannot reserve a unique session file for {ts}")
        self._writer = csv.DictWriter(self._file, fieldnames=self.HEADERS)
        self._writer.writeheader()
        self._file.flush()

        self._closed = False
        self._last_log_ts: float = -1e9
        self._last_flush_wall: float = self._clock()
        self._last_state_signature: tuple[str, str, str, int] | None = None
        self.rows_written: int = 0
        self.flush_count: int = 1

    @staticmethod
    def _fmt(val: float | None, digits: int = 4) -> str:
        if val is None:
            return ""
        return f"{val:.{digits}f}"

    def write_metadata(
        self,
        source_desc: str,
        config_dict: dict[str, Any],
        calibration: CalibrationProfile | None = None,
        extra_meta: dict[str, Any] | None = None,
    ) -> None:
        """Persist session configuration, model hash/fingerprints, and calibration profile."""
        payload: dict[str, Any] = {
            "schema_version": self.SCHEMA_VERSION,
            "session_id": self.session_id,
            "source_type": self.source_type,
            "created_at": self.created_at,
            "csv_path": str(self.filepath),
            "source": source_desc,
            "config": config_dict,
            "calibration": asdict(calibration) if calibration is not None else None,
        }
        if extra_meta:
            payload.update(extra_meta)
        with self.metadata_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

    def log_snapshot(
        self,
        snapshot: DriverStateSnapshot,
        source_ts_ms: int,
        fps: float,
        force: bool = False,
        frame_index: int = 0,
        head_orientation: str = "",
        head_cal_status: str = "",
        alert_source: str = "",
        head_distraction_episodes: int = 0,
    ) -> bool:
        """Log snapshot if interval elapsed, state changed, event occurred, or forced."""
        if self._closed:
            return False

        sig = (
            snapshot.tracking_status,
            snapshot.drowsiness_state,
            snapshot.head_state,
            snapshot.alert_level,
        )
        state_changed = sig != self._last_state_signature
        discrete_event = snapshot.event in (
            "blink_detected",
            "episode_started",
            "eye_recovery_confirmed",
            "camera_black_frame",
            "tracking_lost",
            "eye_state_unknown",
        )
        interval_due = (snapshot.timestamp_sec - self._last_log_ts) >= self.log_interval_sec

        if not (force or state_changed or discrete_event or interval_due):
            return False

        row = {
            "session_id": self.session_id,
            "source_type": self.source_type,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
            "elapsed_sec": f"{snapshot.timestamp_sec:.3f}",
            "frame_index": int(frame_index),
            "source_ts_ms": int(source_ts_ms),
            "active_mode": snapshot.active_mode,
            "tracking_status": snapshot.tracking_status,
            "eye_state": snapshot.eye_state,
            "ear_eye_state": snapshot.ear_eye_state,
            "drowsiness_state": snapshot.drowsiness_state,
            "head_state": snapshot.head_state,
            "alert_level": snapshot.alert_level,
            "ear_left": self._fmt(snapshot.ear_left, 4),
            "ear_right": self._fmt(snapshot.ear_right, 4),
            "ear_avg": self._fmt(snapshot.ear_avg, 4),
            "ear_threshold": f"{snapshot.ear_threshold:.4f}",
            "svm_left_label": snapshot.svm_left_label,
            "svm_right_label": snapshot.svm_right_label,
            "svm_left_margin": self._fmt(snapshot.svm_left_margin, 4),
            "svm_right_margin": self._fmt(snapshot.svm_right_margin, 4),
            "roi_quality_left": snapshot.roi_quality_left,
            "roi_quality_right": snapshot.roi_quality_right,
            "roi_reason_left": snapshot.roi_reason_left,
            "roi_reason_right": snapshot.roi_reason_right,
            "svm_agg_label": snapshot.svm_agg_label,
            "svm_agg_margin": self._fmt(snapshot.svm_agg_margin, 4),
            "svm_agg_reason": snapshot.svm_agg_reason,
            "hybrid_reason": snapshot.hybrid_reason,
            "hybrid_ear_zone": snapshot.hybrid_ear_zone,
            "mar": self._fmt(snapshot.mar, 4),
            "rel_pitch_deg": self._fmt(snapshot.rel_pitch_deg, 2),
            "rel_yaw_deg": self._fmt(snapshot.rel_yaw_deg, 2),
            "rel_roll_deg": self._fmt(snapshot.rel_roll_deg, 2),
            "observed_closed_sec": f"{snapshot.observed_closed_sec:.3f}",
            "closure_evidence_sec": f"{snapshot.closure_evidence_sec:.3f}",
            "stable_open_sec": f"{snapshot.stable_open_sec:.3f}",
            "head_deviation_sec": f"{snapshot.head_deviation_sec:.3f}",
            "blink_count": snapshot.blink_count,
            "episode_count": snapshot.episode_count,
            "fps": f"{fps:.2f}",
            "svm_infer_ms": self._fmt(snapshot.svm_infer_ms, 3),
            "event": snapshot.event,
            "head_orientation": head_orientation,
            "head_cal_status": head_cal_status,
            "alert_source": alert_source,
            "head_distraction_episodes": int(head_distraction_episodes),
        }
        self._writer.writerow(row)
        self.rows_written += 1
        self._last_log_ts = snapshot.timestamp_sec
        self._last_state_signature = sig

        now_wall = self._clock()
        if (now_wall - self._last_flush_wall) >= self.flush_interval_sec:
            self._file.flush()
            self._last_flush_wall = now_wall
            self.flush_count += 1
        return True

    def close(self) -> None:
        if not self._closed:
            try:
                self._file.flush()
                self.flush_count += 1
            finally:
                self._file.close()
                self._closed = True

    @property
    def is_closed(self) -> bool:
        return self._closed

    def get_path(self) -> str:
        return str(self.filepath)

    def __enter__(self) -> "SessionLogger":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()
