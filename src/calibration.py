"""Adaptive & robust personalized EAR and neutral head-pose baseline calibration.

Origin: ADAPTED from A1 (murugavel03, monitor.py::calibrate, MIT) and
A4 (esraaH2/DrowSim-FYP, server/server4.py median calibration, MIT).

Upgrades for DMS-BASE-03, DMS-ML-04 & DMS-HYBRID-03 (R04 & R05):
- Waits for stable face tracking (consecutive valid frames) before starting the
  collection duration timer so initial camera warm-up / settling does not starve calibration.
- Rejects single-eye occlusion / severe left-right EAR asymmetry and extreme head-pose
  frames (|pitch| > 25 deg, |yaw| > 25 deg, |roll| > 22 deg) during sample collection.
- Detects prolonged eye closure (>= 0.45s of ear_avg < 0.12) during calibration, prompts
  the user to open eyes naturally (OPEN_EYES_PROMPT), and resets contaminated samples
  while remaining strictly bounded by calibration_max_duration_sec (default 10.0s).
- Adaptively extends collection beyond calibration_duration_sec up to
  calibration_max_duration_sec when valid sample count or window valid-frame ratio is low.
- Uses blink-filtered robust median (rejects downward blink dips < 0.75 * raw_median).
- Explicitly distinguishes technical completion from reliable calibration: marks
  unreliable=True (calibrated=False) if baseline EAR < 0.14, IQR > 0.12, or window
  valid-frame ratio < 0.60, falling back explicitly to default_threshold (press 'c' to retry).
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
    # DMS-HYBRID-03 reliability diagnostics (defaults preserve full backward compatibility)
    unreliable: bool = False
    failure_reason: str = ""
    resets_triggered: int = 0
    valid_ratio: float = 1.0
    ear_iqr: float = 0.0


@dataclass
class CalibrationProgressInfo:
    """Live progress snapshot for HUD display during calibration."""

    phase: str               # WAITING_FACE | OPEN_EYES_PROMPT | COLLECTING | EXTENDING | DONE
    progress: float          # 0.0 .. 1.0
    sample_count: int
    min_samples: int
    elapsed_sec: float
    max_duration_sec: float


class BaselineCalibrator:
    """Canonical robust adaptive calibrator shared by runtime and offline evaluators."""

    def __init__(
        self,
        duration_sec: float = 3.0,
        min_samples: int = 25,
        multiplier: float = 0.75,
        default_threshold: float = 0.23,
        max_duration_sec: float = 10.0,
        stable_frames_required: int = 5,
        # DMS-HYBRID-03 C1 Dev-validated quality & reliability gates
        ear_min_sample: float = 0.10,
        ear_max_sample: float = 0.65,
        max_eye_asym_abs: float = 0.10,
        min_eye_asym_ratio: float = 0.60,
        max_abs_pitch_deg: float = 25.0,
        max_abs_yaw_deg: float = 25.0,
        max_abs_roll_deg: float = 22.0,
        closure_ear_cutoff: float = 0.12,
        closure_reset_sec: float = 0.45,
        min_reliable_base_ear: float = 0.14,
        max_reliable_iqr: float = 0.12,
        min_valid_ratio_in_window: float = 0.60,
    ) -> None:
        self.duration_sec = float(duration_sec)
        self.max_duration_sec = max(float(max_duration_sec), self.duration_sec)
        self.min_samples = int(min_samples)
        self.multiplier = float(multiplier)
        self.default_threshold = float(default_threshold)
        self.stable_frames_required = max(1, int(stable_frames_required))

        self.ear_min_sample = float(ear_min_sample)
        self.ear_max_sample = float(ear_max_sample)
        self.max_eye_asym_abs = float(max_eye_asym_abs)
        self.min_eye_asym_ratio = float(min_eye_asym_ratio)
        self.max_abs_pitch_deg = float(max_abs_pitch_deg)
        self.max_abs_yaw_deg = float(max_abs_yaw_deg)
        self.max_abs_roll_deg = float(max_abs_roll_deg)
        self.closure_ear_cutoff = float(closure_ear_cutoff)
        self.closure_reset_sec = float(closure_reset_sec)
        self.min_reliable_base_ear = float(min_reliable_base_ear)
        self.max_reliable_iqr = float(max_reliable_iqr)
        self.min_valid_ratio_in_window = float(min_valid_ratio_in_window)

        self._created_ts: float | None = None
        self._collect_start_ts: float | None = None
        self._consecutive_valid_frames: int = 0
        self._closure_start_ts: float | None = None
        self._eyes_closed_now: bool = False
        self._window_frames: int = 0
        self._resets_triggered: int = 0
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

    def _clear_window(self) -> None:
        """Discard contaminated samples after prolonged closure while keeping created_ts cap."""
        self._collect_start_ts = None
        self._consecutive_valid_frames = 0
        self._window_frames = 0
        self._ear_left_samples.clear()
        self._ear_right_samples.clear()
        self._ear_avg_samples.clear()
        self._pitch_samples.clear()
        self._yaw_samples.clear()
        self._roll_samples.clear()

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
        if self._eyes_closed_now:
            return CalibrationProgressInfo(
                phase="OPEN_EYES_PROMPT",
                progress=0.0,
                sample_count=count,
                min_samples=self.min_samples,
                elapsed_sec=elapsed_total,
                max_duration_sec=self.max_duration_sec,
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
        v_ratio = count / max(self._window_frames, 1)
        extending = (
            collect_elapsed >= self.duration_sec
            and (count < self.min_samples or v_ratio < self.min_valid_ratio_in_window)
        )
        phase = "EXTENDING" if extending else "COLLECTING"
        combined = min(time_pct, sample_pct)
        return CalibrationProgressInfo(
            phase=phase,
            progress=float(np.clip(combined, 0.0, 0.99)),
            sample_count=count,
            min_samples=self.min_samples,
            elapsed_sec=elapsed_total,
            max_duration_sec=self.max_duration_sec,
        )

    def _is_valid_sample(
        self,
        ear_left: float | None,
        ear_right: float | None,
        head_pose: tuple[float, float, float] | None = None,
    ) -> bool:
        if (
            ear_left is None
            or ear_right is None
            or not math.isfinite(ear_left)
            or not math.isfinite(ear_right)
        ):
            return False
        el = float(ear_left)
        er = float(ear_right)
        if not (self.ear_min_sample <= el <= self.ear_max_sample and self.ear_min_sample <= er <= self.ear_max_sample):
            return False
        hi = max(el, er)
        lo = min(el, er)
        if abs(el - er) > self.max_eye_asym_abs:
            return False
        if hi > 1e-6 and (lo / hi) < self.min_eye_asym_ratio:
            return False
        if head_pose is not None and all(math.isfinite(v) for v in head_pose):
            p, y, r = float(head_pose[0]), float(head_pose[1]), float(head_pose[2])
            if (
                abs(p) > self.max_abs_pitch_deg
                or abs(y) > self.max_abs_yaw_deg
                or abs(r) > self.max_abs_roll_deg
            ):
                return False
        return True

    def add_sample(
        self,
        timestamp_sec: float,
        ear_left: float | None,
        ear_right: float | None,
        head_pose: tuple[float, float, float] | None = None,
    ) -> CalibrationProfile | None:
        """Add one frame observation; filters closures/outliers and extends up to max_duration_sec."""
        if self._profile is not None:
            return self._profile
        if not math.isfinite(timestamp_sec):
            return None

        if self._created_ts is None:
            self._created_ts = timestamp_sec

        has_ears = (
            ear_left is not None
            and ear_right is not None
            and math.isfinite(ear_left)
            and math.isfinite(ear_right)
        )
        ear_avg = 0.5 * (float(ear_left) + float(ear_right)) if has_ears else None

        # Detect prolonged eye closure (>= closure_reset_sec) during calibration:
        # normal blinks (< 0.45s) do not trigger a reset; microsleep/closed-eye startup does.
        is_closed_like = bool(ear_avg is not None and ear_avg < self.closure_ear_cutoff)
        self._eyes_closed_now = is_closed_like
        if is_closed_like:
            if self._closure_start_ts is None:
                self._closure_start_ts = timestamp_sec
            elif (timestamp_sec - self._closure_start_ts) >= self.closure_reset_sec:
                if self._collect_start_ts is not None or self._ear_avg_samples:
                    self._clear_window()
                    self._resets_triggered += 1
        else:
            self._closure_start_ts = None

        valid = self._is_valid_sample(ear_left, ear_right, head_pose)
        if self._collect_start_ts is not None:
            self._window_frames += 1

        if valid:
            self._consecutive_valid_frames += 1
            if self._collect_start_ts is None:
                if self._consecutive_valid_frames >= self.stable_frames_required:
                    self._collect_start_ts = timestamp_sec
                    self._window_frames = 1
            if self._collect_start_ts is not None:
                self._ear_left_samples.append(float(ear_left))
                self._ear_right_samples.append(float(ear_right))
                self._ear_avg_samples.append(float(ear_avg))
                if head_pose is not None and all(math.isfinite(v) for v in head_pose):
                    self._pitch_samples.append(float(head_pose[0]))
                    self._yaw_samples.append(float(head_pose[1]))
                    self._roll_samples.append(float(head_pose[2]))
        else:
            if self._collect_start_ts is None:
                self._consecutive_valid_frames = 0

        # Success condition: stable collection elapsed >= duration_sec, enough valid samples,
        # and reliable valid-frame ratio in window (otherwise extend up to max_duration_sec).
        if (
            self._collect_start_ts is not None
            and (timestamp_sec - self._collect_start_ts) >= self.duration_sec
            and len(self._ear_avg_samples) >= self.min_samples
        ):
            v_ratio = len(self._ear_avg_samples) / max(self._window_frames, 1)
            if (
                v_ratio >= self.min_valid_ratio_in_window
                or (timestamp_sec - self._created_ts) >= self.max_duration_sec
            ):
                self._profile = self.finalize(
                    timed_out=(timestamp_sec - self._created_ts) >= self.max_duration_sec
                )
                return self._profile

        # Hard timeout condition: total elapsed >= max_duration_sec
        if (timestamp_sec - self._created_ts) >= self.max_duration_sec:
            self._profile = self.finalize(timed_out=True)
            return self._profile

        return None

    @staticmethod
    def _robust_open_eye_median(values: list[float], blink_dip_ratio: float = 0.75) -> float:
        """Compute true open-eye median after rejecting downward blink dips (< 0.75 * raw_median)."""
        arr = np.asarray(values, dtype=np.float64)
        raw_med = float(np.median(arr))
        non_blink = arr[arr >= blink_dip_ratio * raw_med]
        if non_blink.size < max(5, int(0.30 * arr.size)):
            return raw_med
        return float(np.median(non_blink))

    def finalize(self, timed_out: bool = False) -> CalibrationProfile:
        """Finalize calibration with explicit reliability gate (never reports fake success)."""
        count = len(self._ear_avg_samples)
        v_ratio = count / max(self._window_frames, 1) if self._window_frames > 0 else 0.0
        default_base = self.default_threshold / self.multiplier

        if count < self.min_samples:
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
                unreliable=False,
                failure_reason="INSUFFICIENT_SAMPLES",
                resets_triggered=self._resets_triggered,
                valid_ratio=round(v_ratio, 4),
                ear_iqr=0.0,
            )
            return self._profile

        base_left = self._robust_open_eye_median(self._ear_left_samples)
        base_right = self._robust_open_eye_median(self._ear_right_samples)
        base_avg = self._robust_open_eye_median(self._ear_avg_samples)
        arr = np.asarray(self._ear_avg_samples, dtype=np.float64)
        iqr = float(np.percentile(arr, 75) - np.percentile(arr, 25))

        unreliable_reasons: list[str] = []
        if base_avg < self.min_reliable_base_ear:
            unreliable_reasons.append(f"LOW_BASE_EAR({base_avg:.3f})")
        if iqr > self.max_reliable_iqr:
            unreliable_reasons.append(f"UNSTABLE_IQR({iqr:.3f})")
        if v_ratio < self.min_valid_ratio_in_window:
            unreliable_reasons.append(f"LOW_VALID_RATIO({v_ratio:.2f})")

        if unreliable_reasons:
            reason_str = "|".join(unreliable_reasons)
            self._profile = CalibrationProfile(
                calibrated=False,
                ear_base_avg=round(default_base, 4),
                ear_base_left=round(default_base, 4),
                ear_base_right=round(default_base, 4),
                ear_threshold=round(self.default_threshold, 4),
                sample_count=count,
                timed_out=timed_out,
                status_message=(
                    f"Calibration unreliable ({reason_str}); using experimental default EAR threshold "
                    f"{self.default_threshold:.3f} (open eyes naturally and press 'c' to retry)."
                ),
                unreliable=True,
                failure_reason=reason_str,
                resets_triggered=self._resets_triggered,
                valid_ratio=round(v_ratio, 4),
                ear_iqr=round(iqr, 4),
            )
            return self._profile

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
            unreliable=False,
            failure_reason="",
            resets_triggered=self._resets_triggered,
            valid_ratio=round(v_ratio, 4),
            ear_iqr=round(iqr, 4),
        )
        return self._profile
