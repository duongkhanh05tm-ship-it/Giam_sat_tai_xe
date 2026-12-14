"""Adaptive personalized EAR and neutral head-pose baseline calibration.

Origin: ADAPTED from A1 (murugavel03, monitor.py::calibrate, MIT) and
A4 (esraaH2/DrowSim-FYP, server/server4.py median calibration, MIT).

Upgrades for DMS-BASE-03 & DMS-ML-04 (R04 & R05):
- Waits for stable face tracking (consecutive valid frames) before starting the
  collection duration timer so initial camera warm-up / settling does not starve calibration.
- Adaptively extends collection beyond calibration_duration_sec up to
  calibration_max_duration_sec (default 10.0s) if valid samples < min_samples.
- Uses blink-filtered robust median (rejects downward blink dips < 0.75 * raw_median instead
  of discarding the lower 30% of relaxed open-eye samples, eliminating the 65th-percentile
  upper-bias that caused Sticky CLOSED on RGB Dev evaluation).
- Reports clear progress, sample counts, and explicit success/timeout failure status;
  never silently treats default fallback as a successful calibration.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


@dataclass
class CalibrationProfile:
    """Personalized baseline parameters (experimental — not universal thresholds)."""

    calibrated: bool
    ear_base_avg: float
    ear_base_left: float
    ear_base_right: float
    ear_threshold: float
    sample_count: int
    neutral_pitch_deg: float = 0.0
    neutral_yaw_deg: float = 0.0
    neutral_roll_deg: float = 0.0
    timed_out: bool = False
    status_message: str = ""


@dataclass
class CalibrationProgressInfo:
    """Live progress snapshot for HUD display during calibration."""

    phase: str               # WAITING_FACE | COLLECTING | EXTENDING | DONE
    progress: float          # 0.0 .. 1.0
    sample_count: int
    min_samples: int
    elapsed_sec: float
    max_duration_sec: float


class BaselineCalibrator:
    """Adaptive calibrator requiring stable face tracking and sufficient valid EAR samples."""

    def __init__(
        self,
        duration_sec: float = 3.0,
        min_samples: int = 25,
        multiplier: float = 0.75,
        default_threshold: float = 0.23,
        max_duration_sec: float = 10.0,
        stable_frames_required: int = 5,
    ) -> None:
        self.duration_sec = float(duration_sec)
        self.max_duration_sec = max(float(max_duration_sec), self.duration_sec)
        self.min_samples = int(min_samples)
        self.multiplier = float(multiplier)
        self.default_threshold = float(default_threshold)
        self.stable_frames_required = max(1, int(stable_frames_required))

        self._created_ts: float | None = None
        self._collect_start_ts: float | None = None
        self._consecutive_valid_frames: int = 0
        self._ear_left_samples: list[float] = []
        self._ear_right_samples: list[float] = []
        self._ear_avg_samples: list[float] = []
        self._pitch_samples: list[float] = []
        self._yaw_samples: list[float] = []
        self._roll_samples: list[float] = []
        self._profile: CalibrationProfile | None = None

    @property
    def is_finished(self) -> bool:
        return self._profile is not None

    @property
    def profile(self) -> CalibrationProfile | None:
        return self._profile

    @property
    def sample_count(self) -> int:
        return len(self._ear_avg_samples)

    def progress(self, timestamp_sec: float) -> float:
        """Return scalar calibration progress in [0.0, 1.0]."""
        return self.progress_info(timestamp_sec).progress

    def progress_info(self, timestamp_sec: float) -> CalibrationProgressInfo:
        """Return structured live progress for HUD/logging."""
        count = len(self._ear_avg_samples)
        if self._profile is not None:
            elapsed = 0.0 if self._created_ts is None else max(0.0, timestamp_sec - self._created_ts)
            return CalibrationProgressInfo(
                phase="DONE",
                progress=1.0,
                sample_count=count,
                min_samples=self.min_samples,
                elapsed_sec=elapsed,
                max_duration_sec=self.max_duration_sec,
            )

        elapsed_total = (
            0.0 if self._created_ts is None else max(0.0, timestamp_sec - self._created_ts)
        )
        if self._collect_start_ts is None:
            wait_pct = float(
                np.clip(self._consecutive_valid_frames / self.stable_frames_required, 0.0, 1.0)
            ) * 0.15
            return CalibrationProgressInfo(
                phase="WAITING_FACE",
                progress=wait_pct,
                sample_count=count,
                min_samples=self.min_samples,
                elapsed_sec=elapsed_total,
                max_duration_sec=self.max_duration_sec,
            )

        collect_elapsed = max(0.0, timestamp_sec - self._collect_start_ts)
        time_pct = 1.0 if self.duration_sec <= 0.0 else min(1.0, collect_elapsed / self.duration_sec)
        sample_pct = 1.0 if self.min_samples <= 0 else min(1.0, count / self.min_samples)
        phase = "EXTENDING" if (collect_elapsed >= self.duration_sec and count < self.min_samples) else "COLLECTING"
        # Combine time and sample completion so progress never reaches 100% until both are satisfied
        combined = min(time_pct, sample_pct)
        return CalibrationProgressInfo(
            phase=phase,
            progress=float(np.clip(combined, 0.0, 0.99)),
            sample_count=count,
            min_samples=self.min_samples,
            elapsed_sec=elapsed_total,
            max_duration_sec=self.max_duration_sec,
        )

    @staticmethod
    def _is_valid_ear_pair(ear_left: float | None, ear_right: float | None) -> bool:
        return (
            ear_left is not None
            and ear_right is not None
            and math.isfinite(ear_left)
            and math.isfinite(ear_right)
            and 0.08 <= ear_left <= 0.65
            and 0.08 <= ear_right <= 0.65
        )

    def add_sample(
        self,
        timestamp_sec: float,
        ear_left: float | None,
        ear_right: float | None,
        head_pose: tuple[float, float, float] | None = None,
    ) -> CalibrationProfile | None:
        """Add one frame observation; extends adaptively up to max_duration_sec if needed."""
        if self._profile is not None:
            return self._profile
        if not math.isfinite(timestamp_sec):
            return None

        if self._created_ts is None:
            self._created_ts = timestamp_sec

        valid = self._is_valid_ear_pair(ear_left, ear_right)
        if valid:
            self._consecutive_valid_frames += 1
            if self._collect_start_ts is None:
                if self._consecutive_valid_frames >= self.stable_frames_required:
                    self._collect_start_ts = timestamp_sec
            if self._collect_start_ts is not None:
                self._ear_left_samples.append(float(ear_left))
                self._ear_right_samples.append(float(ear_right))
                self._ear_avg_samples.append(0.5 * (float(ear_left) + float(ear_right)))
                if head_pose is not None and all(math.isfinite(v) for v in head_pose):
                    self._pitch_samples.append(float(head_pose[0]))
                    self._yaw_samples.append(float(head_pose[1]))
                    self._roll_samples.append(float(head_pose[2]))
        else:
            if self._collect_start_ts is None:
                self._consecutive_valid_frames = 0

        # Success condition: stable collection elapsed >= duration_sec AND enough valid samples
        if (
            self._collect_start_ts is not None
            and (timestamp_sec - self._collect_start_ts) >= self.duration_sec
            and len(self._ear_avg_samples) >= self.min_samples
        ):
            self._profile = self.finalize(timed_out=False)
            return self._profile

        # Hard timeout condition: total elapsed >= max_duration_sec
        if (timestamp_sec - self._created_ts) >= self.max_duration_sec:
            self._profile = self.finalize(timed_out=True)
            return self._profile

        return None

    @staticmethod
    def _robust_open_eye_median(values: list[float], blink_dip_ratio: float = 0.75) -> float:
        """Compute true open-eye median after rejecting downward blink dips (< 0.75 * raw_median).

        Replaces upper-70% trimmed median (which biased baseline upward to ~65th percentile and
        increased Sticky CLOSED false alarms on Eyeblink8 + Talking Face Dev evaluation).
        """
        arr = np.asarray(values, dtype=np.float64)
        raw_med = float(np.median(arr))
        non_blink = arr[arr >= blink_dip_ratio * raw_med]
        if non_blink.size < max(5, int(0.30 * arr.size)):
            return raw_med
        return float(np.median(non_blink))

    def finalize(self, timed_out: bool = False) -> CalibrationProfile:
        """Finalize calibration using valid collected samples (or explicit failure fallback)."""
        count = len(self._ear_avg_samples)
        if count < self.min_samples:
            default_base = self.default_threshold / self.multiplier
            reason = "timed out" if timed_out else "ended early"
            self._profile = CalibrationProfile(
                calibrated=False,
                ear_base_avg=round(default_base, 4),
                ear_base_left=round(default_base, 4),
                ear_base_right=round(default_base, 4),
                ear_threshold=round(self.default_threshold, 4),
                sample_count=count,
                timed_out=timed_out,
                status_message=(
                    f"Calibration {reason}: insufficient valid samples ({count}/{self.min_samples}); "
                    f"using experimental default EAR threshold {self.default_threshold:.3f} (press 'c' to retry)."
                ),
            )
            return self._profile

        base_left = self._robust_open_eye_median(self._ear_left_samples)
        base_right = self._robust_open_eye_median(self._ear_right_samples)
        base_avg = self._robust_open_eye_median(self._ear_avg_samples)

        threshold = float(np.clip(base_avg * self.multiplier, 0.10, 0.40))

        neutral_pitch = float(np.median(self._pitch_samples)) if self._pitch_samples else 0.0
        neutral_yaw = float(np.median(self._yaw_samples)) if self._yaw_samples else 0.0
        neutral_roll = float(np.median(self._roll_samples)) if self._roll_samples else 0.0

        self._profile = CalibrationProfile(
            calibrated=True,
            ear_base_avg=round(base_avg, 4),
            ear_base_left=round(base_left, 4),
            ear_base_right=round(base_right, 4),
            ear_threshold=round(threshold, 4),
            sample_count=count,
            neutral_pitch_deg=round(neutral_pitch, 2),
            neutral_yaw_deg=round(neutral_yaw, 2),
            neutral_roll_deg=round(neutral_roll, 2),
            timed_out=False,
            status_message=(
                f"Calibrated median open EAR={base_avg:.3f} -> "
                f"experimental threshold={threshold:.3f} ({count} samples)."
            ),
        )
        return self._profile
