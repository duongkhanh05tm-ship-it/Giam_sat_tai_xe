"""Canonical Head Pose Estimation, Neutral Calibration, Temporal Distraction & Alert Arbitration.

Origin: NEW for DMS-POSE-01 (reuses MediaPipe FaceLandmarker 4x4 facial_transformation_matrix
computed in the single existing inference pass; NEVER runs a second FaceLandmarker).

Design Guarantees (R01-R05 & Clean Code):
- Single canonical owner for head pose coordinate convention, neutral head-pose calibration,
  temporal distraction detection, and unified eye+head alert arbitration.
- Driver-centric right-handed Euler convention (empirically verified on AFLW2000-3D & synthetic
  3D rotation matrices):
    * pitch_deg > 0 : HEAD_UP    (looking up)      | pitch_deg < 0 : HEAD_DOWN  (looking down)
    * yaw_deg   > 0 : HEAD_RIGHT (driver's right)  | yaw_deg   < 0 : HEAD_LEFT  (driver's left)
    * roll_deg  > 0 : tilting right ear down       | roll_deg  < 0 : tilting left ear down
  When `is_mirrored_input=True`, yaw and roll are negated automatically so output remains
  consistent across mirrored and non-mirrored frames.
- Neutral head-pose calibration is decoupled from frozen Eye Calibration C1 (src/calibration.py);
  shares the same single-pass landmarks/poses without modifying C1 or frozen eye modules.
- Temporal distraction detector is strictly timestamp-driven (never frame-counted), supports
  bounded EMA smoothing + hysteresis + recovery, never adds tracking-loss/UNKNOWN time to
  deviation duration, and does NOT treat roll-only (HEAD_TILT) as distraction by default.
- AlertArbitrator guarantees Eye Closure Risk (L1/L2/L3) strictly outranks Head Distraction
  on the single AlertSystem worker without overlapping audio or cross-clearing active alerts.
- Scientific disclaimer: head pose measures 3D head orientation relative to neutral posture,
  NOT eye gaze direction or cognitive attention.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional, Sequence

import cv2
import numpy as np

from src.face_metrics import HEAD_POSE_LANDMARKS, MODEL_POINTS_3D, _extract_xy_points


EPSILON = 1e-6

# Distinct audio key inside AlertSystem (strictly lower priority than Eye L1/L2/L3)
HEAD_DISTRACTION_AUDIO_KEY = 10


def _wrap_deg(angle_deg: float) -> float:
    """Wrap angle cleanly into [-180.0, 180.0]."""
    wrapped = (float(angle_deg) + 180.0) % 360.0 - 180.0
    return wrapped


@dataclass(frozen=True)
class HeadPoseConfig:
    """Configurable, Dev-validated head pose & temporal distraction thresholds."""

    # Method selection: "transform_matrix" (Method A, canonical) | "solvepnp" (Method B benchmark)
    method: str = "transform_matrix"
    enable_warning: bool = False  # R05: experimental warning OFF by default unless enabled
    # Relative orientation thresholds (degrees from calibrated neutral pose — P2 Dev-selected)
    yaw_threshold_deg: float = 30.0
    pitch_down_threshold_deg: float = 20.0
    pitch_up_threshold_deg: float = 24.0
    roll_threshold_deg: float = 25.0
    hysteresis_deg: float = 4.0
    # Bounded EMA smoothing alpha in (0, 1]; 1.0 = no smoothing, 0.35 = fast low-lag smoothing
    ema_alpha: float = 0.35
    # Temporal thresholds in seconds (timestamp-driven)
    distraction_duration_sec: float = 2.0
    recovery_forward_sec: float = 0.5
    roll_triggers_distraction: bool = False  # Roll alone does NOT equal distraction by default
    tracking_lost_grace_sec: float = 0.3
    deviation_decay_rate: float = 2.0
    max_dt_sec: float = 0.25
    # Validity & outlier guards
    max_valid_abs_angle_deg: float = 89.0
    max_ortho_error: float = 0.15
    # Independent neutral head-pose calibration settings
    cal_duration_sec: float = 3.0
    cal_max_duration_sec: float = 10.0
    cal_min_samples: int = 25
    cal_stable_frames: int = 5
    cal_max_abs_yaw_deg: float = 35.0
    cal_max_abs_pitch_deg: float = 30.0
    cal_max_abs_roll_deg: float = 25.0
    cal_max_iqr_deg: float = 12.0
    cal_min_valid_ratio: float = 0.55

    def validate(self) -> None:
        if self.method not in ("transform_matrix", "solvepnp"):
            raise ValueError(f"Unsupported head pose method: {self.method!r}")
        if not (5.0 <= self.yaw_threshold_deg <= 60.0):
            raise ValueError(f"yaw_threshold_deg must be in [5, 60], got {self.yaw_threshold_deg}")
        if not (5.0 <= self.pitch_down_threshold_deg <= 50.0):
            raise ValueError(f"pitch_down_threshold_deg must be in [5, 50], got {self.pitch_down_threshold_deg}")
        if not (5.0 <= self.pitch_up_threshold_deg <= 50.0):
            raise ValueError(f"pitch_up_threshold_deg must be in [5, 50], got {self.pitch_up_threshold_deg}")
        if not (5.0 <= self.roll_threshold_deg <= 60.0):
            raise ValueError(f"roll_threshold_deg must be in [5, 60], got {self.roll_threshold_deg}")
        if not (0.0 <= self.hysteresis_deg < min(self.yaw_threshold_deg, self.pitch_down_threshold_deg)):
            raise ValueError(f"Invalid hysteresis_deg={self.hysteresis_deg}")
        if not (0.05 <= self.ema_alpha <= 1.0):
            raise ValueError(f"ema_alpha must be in [0.05, 1.0], got {self.ema_alpha}")
        if self.distraction_duration_sec <= 0.0 or self.recovery_forward_sec < 0.0:
            raise ValueError("Temporal distraction durations must be positive.")


@dataclass(frozen=True)
class HeadPoseMeasurement:
    """Single-frame 3D head pose measurement in canonical driver-centric degrees."""

    pitch_deg: Optional[float]
    yaw_deg: Optional[float]
    roll_deg: Optional[float]
    valid: bool
    source: str       # "transform_matrix" | "solvepnp" | "none"
    reason_code: str  # "OK" | "NO_MATRIX" | "INVALID_MATRIX" | "NON_ORTHOGONAL" | "OUTLIER_ANGLE" | "SOLVEPNP_FAILED"


def rotation_matrix_from_driver_angles(
    pitch_deg: float,
    yaw_deg: float,
    roll_deg: float,
) -> np.ndarray:
    """Build a canonical 4x4 MediaPipe-compatible facial transformation matrix from driver angles.

    Inverse of `extract_head_pose_from_matrix` (used for deterministic synthetic rotation tests):
    MediaPipe RQDecomp3x3 satisfies R = R_x(rx) @ R_y(ry) @ R_z(rz) where
    (rx, ry, rz) = (-pitch_deg, -yaw_deg, -roll_deg).
    """
    rx = math.radians(float(pitch_deg))
    ry = math.radians(float(yaw_deg))
    rz = math.radians(float(roll_deg))

    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)

    # Exact inverse of cv2.RQDecomp3x3: Q = Qz @ Qy @ Qx (clockwise active matrices)
    q_x = np.array([[1.0, 0.0, 0.0], [0.0, cx, sx], [0.0, -sx, cx]], dtype=np.float64)
    q_y = np.array([[cy, 0.0, -sy], [0.0, 1.0, 0.0], [sy, 0.0, cy]], dtype=np.float64)
    q_z = np.array([[cz, sz, 0.0], [-sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    r3 = q_z @ q_y @ q_x
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = r3
    return mat


def extract_head_pose_from_matrix(
    transform_matrix: np.ndarray | None,
    *,
    is_mirrored_input: bool = False,
    max_valid_abs_angle_deg: float = 89.0,
    max_ortho_error: float = 0.15,
) -> HeadPoseMeasurement:
    """Extract canonical driver-centric (pitch, yaw, roll) in degrees from MediaPipe 4x4 matrix."""
    if transform_matrix is None:
        return HeadPoseMeasurement(None, None, None, False, "none", "NO_MATRIX")

    mat = np.asarray(transform_matrix, dtype=np.float64)
    if mat.shape != (4, 4) or not np.all(np.isfinite(mat)):
        return HeadPoseMeasurement(None, None, None, False, "transform_matrix", "INVALID_MATRIX")

    r = mat[:3, :3]
    col_norms = np.linalg.norm(r, axis=0)
    if np.any(col_norms <= EPSILON):
        return HeadPoseMeasurement(None, None, None, False, "transform_matrix", "INVALID_MATRIX")

    r_ortho = r / col_norms
    # Verify proper right-handed rotation matrix (reject reflections & sheared garbage)
    det = float(np.linalg.det(r_ortho))
    ortho_err = float(np.linalg.norm(r_ortho.T @ r_ortho - np.eye(3), ord="fro"))
    if det < 0.5 or ortho_err > max_ortho_error:
        return HeadPoseMeasurement(None, None, None, False, "transform_matrix", "NON_ORTHOGONAL")

    angles, *_ = cv2.RQDecomp3x3(r_ortho)
    rq_pitch = float(np.asarray(angles[0]).item())
    rq_yaw = float(np.asarray(angles[1]).item())
    rq_roll = float(np.asarray(angles[2]).item())
    if not (math.isfinite(rq_pitch) and math.isfinite(rq_yaw) and math.isfinite(rq_roll)):
        return HeadPoseMeasurement(None, None, None, False, "transform_matrix", "INVALID_MATRIX")

    # Verified driver-centric Euler mapping (AFLW2000-3D & physical landmark audit):
    # pitch > 0 = UP, yaw > 0 = driver's RIGHT, roll > 0 = right ear down
    pitch = _wrap_deg(-rq_pitch)
    yaw = _wrap_deg(-rq_yaw)
    roll = _wrap_deg(-rq_roll)

    if is_mirrored_input:
        yaw = -yaw
        roll = -roll

    if (
        abs(pitch) > max_valid_abs_angle_deg
        or abs(yaw) > max_valid_abs_angle_deg
        or abs(roll) > max_valid_abs_angle_deg
    ):
        return HeadPoseMeasurement(None, None, None, False, "transform_matrix", "OUTLIER_ANGLE")

    return HeadPoseMeasurement(
        pitch_deg=round(pitch, 3),
        yaw_deg=round(yaw, 3),
        roll_deg=round(roll, 3),
        valid=True,
        source="transform_matrix",
        reason_code="OK",
    )


def extract_head_pose_solvepnp(
    landmarks: Sequence[object] | None,
    frame_w: int,
    frame_h: int,
    *,
    is_mirrored_input: bool = False,
    max_valid_abs_angle_deg: float = 89.0,
) -> HeadPoseMeasurement:
    """Axis-corrected 6-point OpenCV solvePnP head pose (Method B benchmark & fallback).

    Fixes the +/-180 deg roll flip present in naive Y-up MODEL_POINTS_3D by converting
    the OpenCV camera rotation (X-right, Y-down, Z-forward) into canonical driver-centric
    axes before Euler decomposition.
    """
    if landmarks is None:
        return HeadPoseMeasurement(None, None, None, False, "solvepnp", "NO_LANDMARKS")
    image_points = _extract_xy_points(landmarks, HEAD_POSE_LANDMARKS, frame_w, frame_h)
    if image_points is None:
        return HeadPoseMeasurement(None, None, None, False, "solvepnp", "INVALID_LANDMARKS")

    # OpenCV camera coords (+X right, +Y down, +Z into scene) with face facing camera (-Z)
    model_pts = np.array(
        [
            (0.0, 0.0, 0.0),          # Nose tip
            (0.0, 330.0, 65.0),       # Chin
            (225.0, -170.0, 135.0),   # Subject left eye outer (image right)
            (-225.0, -170.0, 135.0),  # Subject right eye outer (image left)
            (150.0, 150.0, 125.0),    # Subject left mouth corner
            (-150.0, 150.0, 125.0),   # Subject right mouth corner
        ],
        dtype=np.float64,
    )

    focal_length = float(frame_w)
    center = (float(frame_w) / 2.0, float(frame_h) / 2.0)
    camera_matrix = np.array(
        [[focal_length, 0.0, center[0]], [0.0, focal_length, center[1]], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    dist_coeffs = np.zeros((4, 1), dtype=np.float64)
    rvec_init = np.zeros((3, 1), dtype=np.float64)
    tvec_init = np.array([[0.0], [0.0], [1000.0]], dtype=np.float64)

    success, rvec, _tvec = cv2.solvePnP(
        model_pts,
        image_points,
        camera_matrix,
        dist_coeffs,
        rvec=rvec_init,
        tvec=tvec_init,
        useExtrinsicGuess=True,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not success or not np.all(np.isfinite(rvec)):
        return HeadPoseMeasurement(None, None, None, False, "solvepnp", "SOLVEPNP_FAILED")

    rmat, _ = cv2.Rodrigues(rvec)
    angles, *_ = cv2.RQDecomp3x3(rmat)
    pitch = _wrap_deg(float(np.asarray(angles[0]).item()))
    yaw = _wrap_deg(float(np.asarray(angles[1]).item()))
    roll = _wrap_deg(-float(np.asarray(angles[2]).item()))
    if is_mirrored_input:
        yaw = -yaw
        roll = -roll
    if (
        abs(pitch) > max_valid_abs_angle_deg
        or abs(yaw) > max_valid_abs_angle_deg
        or abs(roll) > max_valid_abs_angle_deg
    ):
        return HeadPoseMeasurement(None, None, None, False, "solvepnp", "OUTLIER_ANGLE")
    return HeadPoseMeasurement(
        pitch_deg=round(pitch, 3),
        yaw_deg=round(yaw, 3),
        roll_deg=round(roll, 3),
        valid=True,
        source="solvepnp",
        reason_code="OK",
    )


@dataclass
class HeadPoseCalibrationProfile:
    """Independent neutral head-pose baseline (decoupled from Eye Calibration C1)."""

    calibrated: bool
    neutral_pitch_deg: float = 0.0
    neutral_yaw_deg: float = 0.0
    neutral_roll_deg: float = 0.0
    sample_count: int = 0
    unreliable: bool = False
    failure_reason: str = ""
    iqr_yaw_deg: float = 0.0
    iqr_pitch_deg: float = 0.0
    valid_ratio: float = 0.0
    timed_out: bool = False


@dataclass
class HeadPoseCalibrationProgress:
    """Live progress snapshot for head-pose neutral calibration."""

    phase: str  # WAITING_FACE | COLLECTING | EXTENDING | DONE
    progress: float
    sample_count: int
    min_samples: int
    elapsed_sec: float
    max_duration_sec: float


class HeadPoseCalibrator:
    """Independent neutral head-pose calibrator (NEVER modifies Eye C1 or auto-drifts)."""

    def __init__(self, config: HeadPoseConfig | None = None) -> None:
        self.config = config if config is not None else HeadPoseConfig()
        self._created_ts: float | None = None
        self._collect_start_ts: float | None = None
        self._consecutive_valid: int = 0
        self._window_frames: int = 0
        self._pitches: list[float] = []
        self._yaws: list[float] = []
        self._rolls: list[float] = []
        self._profile: HeadPoseCalibrationProfile | None = None

    @property
    def is_finished(self) -> bool:
        return self._profile is not None

    @property
    def profile(self) -> HeadPoseCalibrationProfile | None:
        return self._profile

    def progress_info(self, timestamp_sec: float) -> HeadPoseCalibrationProgress:
        count = len(self._yaws)
        elapsed_total = 0.0 if self._created_ts is None else max(0.0, timestamp_sec - self._created_ts)
        if self._profile is not None:
            return HeadPoseCalibrationProgress(
                phase="DONE",
                progress=1.0,
                sample_count=count,
                min_samples=self.config.cal_min_samples,
                elapsed_sec=elapsed_total,
                max_duration_sec=self.config.cal_max_duration_sec,
            )
        if self._collect_start_ts is None:
            pct = float(np.clip(self._consecutive_valid / max(self.config.cal_stable_frames, 1), 0.0, 1.0)) * 0.15
            return HeadPoseCalibrationProgress(
                phase="WAITING_FACE",
                progress=pct,
                sample_count=count,
                min_samples=self.config.cal_min_samples,
                elapsed_sec=elapsed_total,
                max_duration_sec=self.config.cal_max_duration_sec,
            )
        collect_elapsed = max(0.0, timestamp_sec - self._collect_start_ts)
        time_pct = min(1.0, collect_elapsed / max(self.config.cal_duration_sec, 1e-6))
        samp_pct = min(1.0, count / max(self.config.cal_min_samples, 1))
        v_ratio = count / max(self._window_frames, 1)
        extending = collect_elapsed >= self.config.cal_duration_sec and (
            count < self.config.cal_min_samples or v_ratio < self.config.cal_min_valid_ratio
        )
        return HeadPoseCalibrationProgress(
            phase="EXTENDING" if extending else "COLLECTING",
            progress=float(np.clip(min(time_pct, samp_pct), 0.0, 0.99)),
            sample_count=count,
            min_samples=self.config.cal_min_samples,
            elapsed_sec=elapsed_total,
            max_duration_sec=self.config.cal_max_duration_sec,
        )

    def add_sample(
        self,
        timestamp_sec: float,
        measurement: HeadPoseMeasurement | None,
    ) -> HeadPoseCalibrationProfile | None:
        if self._profile is not None:
            return self._profile
        if not math.isfinite(timestamp_sec) or timestamp_sec < 0.0:
            raise ValueError(f"Invalid timestamp_sec: {timestamp_sec}")
        if self._created_ts is None:
            self._created_ts = timestamp_sec

        valid = (
            measurement is not None
            and measurement.valid
            and measurement.pitch_deg is not None
            and measurement.yaw_deg is not None
            and measurement.roll_deg is not None
            and abs(measurement.yaw_deg) <= self.config.cal_max_abs_yaw_deg
            and abs(measurement.pitch_deg) <= self.config.cal_max_abs_pitch_deg
            and abs(measurement.roll_deg) <= self.config.cal_max_abs_roll_deg
        )

        if self._collect_start_ts is not None:
            self._window_frames += 1

        if valid:
            assert measurement is not None
            self._consecutive_valid += 1
            if self._collect_start_ts is None and self._consecutive_valid >= self.config.cal_stable_frames:
                self._collect_start_ts = timestamp_sec
                self._window_frames = 1
            if self._collect_start_ts is not None:
                self._pitches.append(float(measurement.pitch_deg))
                self._yaws.append(float(measurement.yaw_deg))
                self._rolls.append(float(measurement.roll_deg))
        else:
            if self._collect_start_ts is None:
                self._consecutive_valid = 0

        if (
            self._collect_start_ts is not None
            and (timestamp_sec - self._collect_start_ts) >= self.config.cal_duration_sec
            and len(self._yaws) >= self.config.cal_min_samples
        ):
            v_ratio = len(self._yaws) / max(self._window_frames, 1)
            if v_ratio >= self.config.cal_min_valid_ratio or (timestamp_sec - self._created_ts) >= self.config.cal_max_duration_sec:
                self._profile = self.finalize(timed_out=False)
                return self._profile

        if (timestamp_sec - self._created_ts) >= self.config.cal_max_duration_sec:
            self._profile = self.finalize(timed_out=True)
            return self._profile

        return None

    def finalize(self, timed_out: bool = False) -> HeadPoseCalibrationProfile:
        count = len(self._yaws)
        v_ratio = round(count / max(self._window_frames, 1), 4) if self._window_frames > 0 else 0.0
        if count < self.config.cal_min_samples:
            self._profile = HeadPoseCalibrationProfile(
                calibrated=False,
                sample_count=count,
                unreliable=False,
                failure_reason=f"INSUFFICIENT_SAMPLES({count}/{self.config.cal_min_samples})",
                valid_ratio=v_ratio,
                timed_out=timed_out,
            )
            return self._profile

        p_arr = np.asarray(self._pitches, dtype=np.float64)
        y_arr = np.asarray(self._yaws, dtype=np.float64)
        r_arr = np.asarray(self._rolls, dtype=np.float64)

        iqr_y = float(np.percentile(y_arr, 75) - np.percentile(y_arr, 25))
        iqr_p = float(np.percentile(p_arr, 75) - np.percentile(p_arr, 25))
        reasons: list[str] = []
        if iqr_y > self.config.cal_max_iqr_deg:
            reasons.append(f"UNSTABLE_YAW_IQR({iqr_y:.1f})")
        if iqr_p > self.config.cal_max_iqr_deg:
            reasons.append(f"UNSTABLE_PITCH_IQR({iqr_p:.1f})")
        if v_ratio < self.config.cal_min_valid_ratio:
            reasons.append(f"LOW_VALID_RATIO({v_ratio:.2f})")

        if reasons:
            self._profile = HeadPoseCalibrationProfile(
                calibrated=False,
                sample_count=count,
                unreliable=True,
                failure_reason="|".join(reasons),
                iqr_yaw_deg=round(iqr_y, 2),
                iqr_pitch_deg=round(iqr_p, 2),
                valid_ratio=v_ratio,
                timed_out=timed_out,
            )
            return self._profile

        self._profile = HeadPoseCalibrationProfile(
            calibrated=True,
            neutral_pitch_deg=round(float(np.median(p_arr)), 2),
            neutral_yaw_deg=round(float(np.median(y_arr)), 2),
            neutral_roll_deg=round(float(np.median(r_arr)), 2),
            sample_count=count,
            unreliable=False,
            failure_reason="",
            iqr_yaw_deg=round(iqr_y, 2),
            iqr_pitch_deg=round(iqr_p, 2),
            valid_ratio=v_ratio,
            timed_out=False,
        )
        return self._profile


@dataclass
class HeadPoseSnapshot:
    """Decoupled per-frame head-pose & distraction state snapshot (R01/R02/R05)."""

    timestamp_sec: float
    head_orientation: str      # CALIBRATING | FORWARD | HEAD_LEFT | HEAD_RIGHT | HEAD_DOWN | HEAD_UP | HEAD_TILT | UNKNOWN
    head_state: str            # NORMAL | DISTRACTION_WARNING | CALIBRATING | UNKNOWN | EXPERIMENTAL_DISABLED
    calibration_status: str    # NONE | CALIBRATING | OK | UNRELIABLE | INSUFFICIENT
    raw_pitch_deg: Optional[float]
    raw_yaw_deg: Optional[float]
    raw_roll_deg: Optional[float]
    rel_pitch_deg: Optional[float]
    rel_yaw_deg: Optional[float]
    rel_roll_deg: Optional[float]
    head_deviation_sec: float
    stable_forward_sec: float
    distraction_episode_count: int
    distraction_active: bool
    event: str = ""


class HeadDistractionAnalyzer:
    """Timestamp-driven temporal head-orientation & distraction detector."""

    def __init__(
        self,
        config: HeadPoseConfig | None = None,
        neutral_pose: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> None:
        self.config = config if config is not None else HeadPoseConfig()
        self.config.validate()
        self.neutral_pitch, self.neutral_yaw, self.neutral_roll = (
            float(neutral_pose[0]),
            float(neutral_pose[1]),
            float(neutral_pose[2]),
        )
        self._calibration_status: str = "NONE"

        self._last_ts: float | None = None
        self._ema_pitch: float | None = None
        self._ema_yaw: float | None = None
        self._ema_roll: float | None = None
        self._last_orientation: str = "UNKNOWN"
        self._deviation_sec: float = 0.0
        self._stable_forward_sec: float = 0.0
        self._tracking_lost_sec: float = 0.0
        self._in_distraction_episode: bool = False
        self._episode_count: int = 0

    def set_calibration(self, profile: HeadPoseCalibrationProfile) -> None:
        if profile.calibrated:
            self.neutral_pitch = float(profile.neutral_pitch_deg)
            self.neutral_yaw = float(profile.neutral_yaw_deg)
            self.neutral_roll = float(profile.neutral_roll_deg)
            self._calibration_status = "OK"
        else:
            self.neutral_pitch = 0.0
            self.neutral_yaw = 0.0
            self.neutral_roll = 0.0
            self._calibration_status = "UNRELIABLE" if profile.unreliable else "INSUFFICIENT"

    def reset(self, clear_history: bool = True) -> None:
        self._last_ts = None
        self._ema_pitch = None
        self._ema_yaw = None
        self._ema_roll = None
        self._last_orientation = "UNKNOWN"
        self._deviation_sec = 0.0
        self._stable_forward_sec = 0.0
        self._tracking_lost_sec = 0.0
        self._in_distraction_episode = False
        if clear_history:
            self._episode_count = 0

    def _compute_dt(self, timestamp_sec: float) -> float:
        if not math.isfinite(timestamp_sec) or timestamp_sec < 0.0:
            raise ValueError(f"Invalid timestamp_sec: {timestamp_sec}")
        if self._last_ts is None:
            self._last_ts = timestamp_sec
            return 0.0
        raw_dt = timestamp_sec - self._last_ts
        if raw_dt < 0.0:
            raise ValueError(f"Non-monotonic timestamp_sec: {timestamp_sec} < {self._last_ts}")
        self._last_ts = timestamp_sec
        return min(raw_dt, self.config.max_dt_sec)

    def _classify_orientation(self, rel_p: float, rel_y: float, rel_r: float) -> str:
        """Classify instantaneous head orientation with hysteresis on exit."""
        cfg = self.config
        hyst = cfg.hysteresis_deg
        prev = self._last_orientation

        # Hysteresis exit check for current active non-forward direction
        if prev == "HEAD_RIGHT" and rel_y >= (cfg.yaw_threshold_deg - hyst):
            return "HEAD_RIGHT"
        if prev == "HEAD_LEFT" and rel_y <= -(cfg.yaw_threshold_deg - hyst):
            return "HEAD_LEFT"
        if prev == "HEAD_DOWN" and rel_p <= -(cfg.pitch_down_threshold_deg - hyst):
            return "HEAD_DOWN"
        if prev == "HEAD_UP" and rel_p >= (cfg.pitch_up_threshold_deg - hyst):
            return "HEAD_UP"

        # Entry check: Yaw & Pitch prioritized over Roll (pick dominant axis by excess ratio)
        candidates: list[tuple[float, str]] = []
        if rel_y >= cfg.yaw_threshold_deg:
            candidates.append((rel_y / cfg.yaw_threshold_deg, "HEAD_RIGHT"))
        elif rel_y <= -cfg.yaw_threshold_deg:
            candidates.append((abs(rel_y) / cfg.yaw_threshold_deg, "HEAD_LEFT"))

        if rel_p <= -cfg.pitch_down_threshold_deg:
            candidates.append((abs(rel_p) / cfg.pitch_down_threshold_deg, "HEAD_DOWN"))
        elif rel_p >= cfg.pitch_up_threshold_deg:
            candidates.append((rel_p / cfg.pitch_up_threshold_deg, "HEAD_UP"))

        if candidates:
            candidates.sort(key=lambda x: x[0], reverse=True)
            return candidates[0][1]

        # Roll check (only when yaw & pitch are forward)
        roll_exit = cfg.roll_threshold_deg - hyst if prev == "HEAD_TILT" else cfg.roll_threshold_deg
        if abs(rel_r) >= roll_exit:
            return "HEAD_TILT"

        return "FORWARD"

    def _is_distracting_orientation(self, orientation: str) -> bool:
        if orientation in ("HEAD_LEFT", "HEAD_RIGHT", "HEAD_DOWN", "HEAD_UP"):
            return True
        if orientation == "HEAD_TILT" and self.config.roll_triggers_distraction:
            return True
        return False

    def update(
        self,
        timestamp_sec: float,
        measurement: HeadPoseMeasurement | None,
        *,
        calibrating: bool = False,
        is_black_frame: bool = False,
    ) -> HeadPoseSnapshot:
        """Advance head orientation and temporal distraction state by one frame."""
        dt = self._compute_dt(timestamp_sec)
        event = ""

        if calibrating:
            # Never accumulate distraction during neutral pose calibration
            self._deviation_sec = 0.0
            self._stable_forward_sec = 0.0
            self._in_distraction_episode = False
            self._ema_pitch = self._ema_yaw = self._ema_roll = None
            self._last_orientation = "CALIBRATING"
            return HeadPoseSnapshot(
                timestamp_sec=timestamp_sec,
                head_orientation="CALIBRATING",
                head_state="CALIBRATING",
                calibration_status="CALIBRATING",
                raw_pitch_deg=measurement.pitch_deg if (measurement and measurement.valid) else None,
                raw_yaw_deg=measurement.yaw_deg if (measurement and measurement.valid) else None,
                raw_roll_deg=measurement.roll_deg if (measurement and measurement.valid) else None,
                rel_pitch_deg=None,
                rel_yaw_deg=None,
                rel_roll_deg=None,
                head_deviation_sec=0.0,
                stable_forward_sec=0.0,
                distraction_episode_count=self._episode_count,
                distraction_active=False,
                event="",
            )

        if (
            is_black_frame
            or measurement is None
            or not measurement.valid
            or measurement.pitch_deg is None
            or measurement.yaw_deg is None
            or measurement.roll_deg is None
        ):
            # R03/Phase D: NEVER add tracking-loss or UNKNOWN duration to head_deviation_sec
            self._tracking_lost_sec += dt
            self._stable_forward_sec = 0.0
            self._ema_pitch = self._ema_yaw = self._ema_roll = None
            if self._tracking_lost_sec > self.config.tracking_lost_grace_sec:
                self._deviation_sec = max(0.0, self._deviation_sec - self.config.deviation_decay_rate * dt)
                if self._deviation_sec == 0.0:
                    self._in_distraction_episode = False
            self._last_orientation = "UNKNOWN"
            return HeadPoseSnapshot(
                timestamp_sec=timestamp_sec,
                head_orientation="UNKNOWN",
                head_state="UNKNOWN" if self.config.enable_warning else "EXPERIMENTAL_DISABLED",
                calibration_status=self._calibration_status,
                raw_pitch_deg=None,
                raw_yaw_deg=None,
                raw_roll_deg=None,
                rel_pitch_deg=None,
                rel_yaw_deg=None,
                rel_roll_deg=None,
                head_deviation_sec=round(self._deviation_sec, 4),
                stable_forward_sec=0.0,
                distraction_episode_count=self._episode_count,
                distraction_active=False,
                event="",
            )

        self._tracking_lost_sec = 0.0
        raw_p, raw_y, raw_r = float(measurement.pitch_deg), float(measurement.yaw_deg), float(measurement.roll_deg)
        cur_p = _wrap_deg(raw_p - self.neutral_pitch)
        cur_y = _wrap_deg(raw_y - self.neutral_yaw)
        cur_r = _wrap_deg(raw_r - self.neutral_roll)

        alpha = self.config.ema_alpha
        if self._ema_pitch is None:
            self._ema_pitch, self._ema_yaw, self._ema_roll = cur_p, cur_y, cur_r
        else:
            self._ema_pitch = alpha * cur_p + (1.0 - alpha) * self._ema_pitch
            self._ema_yaw = alpha * cur_y + (1.0 - alpha) * self._ema_yaw
            self._ema_roll = alpha * cur_r + (1.0 - alpha) * self._ema_roll

        rel_p, rel_y, rel_r = self._ema_pitch, self._ema_yaw, self._ema_roll
        orientation = self._classify_orientation(rel_p, rel_y, rel_r)
        self._last_orientation = orientation

        if self._is_distracting_orientation(orientation):
            self._deviation_sec += dt
            self._stable_forward_sec = 0.0
        else:
            # FORWARD or non-distracting HEAD_TILT
            self._stable_forward_sec += dt
            self._deviation_sec = max(0.0, self._deviation_sec - self.config.deviation_decay_rate * dt)
            if self._stable_forward_sec >= self.config.recovery_forward_sec:
                if self._in_distraction_episode:
                    event = "head_recovery_confirmed"
                self._in_distraction_episode = False
                self._deviation_sec = 0.0

        distraction_active = False
        if not self.config.enable_warning:
            head_state = "EXPERIMENTAL_DISABLED"
        else:
            if self._deviation_sec >= self.config.distraction_duration_sec:
                if not self._in_distraction_episode:
                    self._in_distraction_episode = True
                    self._episode_count += 1
                    event = "head_distraction_started"
                distraction_active = True
                head_state = "DISTRACTION_WARNING"
            elif self._in_distraction_episode and self._stable_forward_sec < self.config.recovery_forward_sec:
                # Hold distraction active only until brief recovery confirmation is met
                distraction_active = self._is_distracting_orientation(orientation)
                head_state = "DISTRACTION_WARNING" if distraction_active else "NORMAL"
            else:
                head_state = "NORMAL"

        return HeadPoseSnapshot(
            timestamp_sec=timestamp_sec,
            head_orientation=orientation,
            head_state=head_state,
            calibration_status=self._calibration_status,
            raw_pitch_deg=round(raw_p, 2),
            raw_yaw_deg=round(raw_y, 2),
            raw_roll_deg=round(raw_r, 2),
            rel_pitch_deg=round(rel_p, 2),
            rel_yaw_deg=round(rel_y, 2),
            rel_roll_deg=round(rel_r, 2),
            head_deviation_sec=round(self._deviation_sec, 4),
            stable_forward_sec=round(self._stable_forward_sec, 4),
            distraction_episode_count=self._episode_count,
            distraction_active=distraction_active,
            event=event,
        )


@dataclass(frozen=True)
class ArbitratedAlert:
    """Deterministic output of unified Eye + Head alert arbitration."""

    active_source: str          # "EYE" | "HEAD" | "NONE"
    audio_level: int            # 0 | 1 | 2 | 3 (eye) | 10 (HEAD_DISTRACTION_AUDIO_KEY)
    eye_alert_level: int        # 0 | 1 | 2 | 3 (preserved independently)
    head_alert_active: bool     # True when DISTRACTION_WARNING is active
    reason_code: str


class AlertArbitrator:
    """Deterministic priority arbitrator between Eye Closure Risk and Head Orientation Risk.

    Priority Policy (immutable safety invariant):
      1. Eye Closure Risk (L3 > L2 > L1) ALWAYS outranks Head Distraction.
      2. Head Orientation / Yawning NEVER vetoes or cancels an active Eye Closure alert.
      3. Recovery of one risk stream NEVER clears an active alert from the other stream.
      4. Maps to a single AlertSystem audio slot so two sounds NEVER overlap.
    """

    @staticmethod
    def arbitrate(eye_alert_level: int, head_alert_active: bool) -> ArbitratedAlert:
        eye_lvl = max(0, int(eye_alert_level))
        head_on = bool(head_alert_active)
        if eye_lvl >= 1:
            return ArbitratedAlert(
                active_source="EYE",
                audio_level=eye_lvl,
                eye_alert_level=eye_lvl,
                head_alert_active=head_on,
                reason_code="EYE_PRIORITY_OVER_HEAD" if head_on else "EYE_ONLY",
            )
        if head_on:
            return ArbitratedAlert(
                active_source="HEAD",
                audio_level=HEAD_DISTRACTION_AUDIO_KEY,
                eye_alert_level=0,
                head_alert_active=True,
                reason_code="HEAD_ONLY",
            )
        return ArbitratedAlert(
            active_source="NONE",
            audio_level=0,
            eye_alert_level=0,
            head_alert_active=False,
            reason_code="ALL_CLEAR",
        )
