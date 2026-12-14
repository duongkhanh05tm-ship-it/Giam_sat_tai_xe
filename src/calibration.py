"""Personalized EAR and neutral head-pose baseline calibration.

Origin: ADAPTED from A1 (murugavel03, monitor.py::calibrate, MIT) and
A4 (esraaH2/DrowSim-FYP, server/server4.py median calibration, MIT).

Upgrades for R04 & R05:
- Uses trimmed median (upper 70% of valid open-eye EAR samples) instead of raw mean
  so involuntary blinks during calibration do not drag down the personal baseline.
- Computes per-eye baselines (left, right) and average baseline.
- Validates minimum valid sample count and value range; falls back safely with
  explicit calibrated=False status if calibration data is insufficient.
- Records neutral head-pose median offsets (pitch, yaw, roll) when available (R05).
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
    status_message: str = ""


class BaselineCalibrator:
    """Collects open-eye EAR and neutral head-pose samples over a time window."""

    def __init__(
        self,
        duration_sec: float = 3.0,
        min_samples: int = 25,
        multiplier: float = 0.75,
        default_threshold: float = 0.23,
    ) -> None:
        self.duration_sec = float(duration_sec)
        self.min_samples = int(min_samples)
        self.multiplier = float(multiplier)
        self.default_threshold = float(default_threshold)

        self._start_ts: float | None = None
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

    def progress(self, timestamp_sec: float) -> float:
        """Return calibration progress in [0.0, 1.0]."""
        if self._profile is not None:
            return 1.0
        if self._start_ts is None or self.duration_sec <= 0.0:
            return 0.0
        return float(np.clip((timestamp_sec - self._start_ts) / self.duration_sec, 0.0, 1.0))

    def add_sample(
        self,
        timestamp_sec: float,
        ear_left: float | None,
        ear_right: float | None,
        head_pose: tuple[float, float, float] | None = None,
    ) -> CalibrationProfile | None:
        """Add one frame observation; returns CalibrationProfile once duration elapses."""
        if self._profile is not None:
            return self._profile
        if not math.isfinite(timestamp_sec):
            return None

        if self._start_ts is None:
            self._start_ts = timestamp_sec

        if (
            ear_left is not None
            and ear_right is not None
            and math.isfinite(ear_left)
            and math.isfinite(ear_right)
            and 0.08 <= ear_left <= 0.65
            and 0.08 <= ear_right <= 0.65
        ):
            self._ear_left_samples.append(float(ear_left))
            self._ear_right_samples.append(float(ear_right))
            self._ear_avg_samples.append(0.5 * (float(ear_left) + float(ear_right)))

            if head_pose is not None and all(math.isfinite(v) for v in head_pose):
                self._pitch_samples.append(float(head_pose[0]))
                self._yaw_samples.append(float(head_pose[1]))
                self._roll_samples.append(float(head_pose[2]))

        if (timestamp_sec - self._start_ts) >= self.duration_sec:
            self._profile = self.finalize()
            return self._profile
        return None

    @staticmethod
    def _trimmed_upper_median(values: list[float], keep_upper_fraction: float = 0.70) -> float:
        """Compute median of the upper fraction of EAR values to reject blink dips."""
        arr = np.sort(np.asarray(values, dtype=np.float64))
        n = len(arr)
        keep_n = max(1, int(math.ceil(n * keep_upper_fraction)))
        upper = arr[n - keep_n :]
        return float(np.median(upper))

    def finalize(self) -> CalibrationProfile:
        """Finalize calibration using valid collected samples (or safe fallback)."""
        count = len(self._ear_avg_samples)
        if count < self.min_samples:
            default_base = self.default_threshold / self.multiplier
            self._profile = CalibrationProfile(
                calibrated=False,
                ear_base_avg=round(default_base, 4),
                ear_base_left=round(default_base, 4),
                ear_base_right=round(default_base, 4),
                ear_threshold=round(self.default_threshold, 4),
                sample_count=count,
                status_message=(
                    f"Insufficient calibration samples ({count}/{self.min_samples}); "
                    f"using experimental default EAR threshold {self.default_threshold:.3f}."
                ),
            )
            return self._profile

        base_left = self._trimmed_upper_median(self._ear_left_samples)
        base_right = self._trimmed_upper_median(self._ear_right_samples)
        base_avg = self._trimmed_upper_median(self._ear_avg_samples)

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
            status_message=(
                f"Calibrated median open EAR={base_avg:.3f} -> "
                f"experimental threshold={threshold:.3f} ({count} samples)."
            ),
        )
        return self._profile
