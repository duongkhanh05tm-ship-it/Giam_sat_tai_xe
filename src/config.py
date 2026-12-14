"""Centralized configuration for Giam_Sat_Tai_Xe baseline.

Origin: NEW (designed for DMS-BASE-01 to avoid scattered thresholds).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any


DEFAULT_CONFIG_PATH = Path("configs/baseline_config.json")


@dataclass
class BaselineConfig:
    """Runtime and experimental threshold configuration for the EAR baseline."""

    model_path: str = "models/face_landmarker.task"
    camera_width: int = 640
    camera_height: int = 480
    mirror_webcam: bool = True

    # MediaPipe FaceLandmarker options
    min_face_detection_confidence: float = 0.5
    min_face_presence_confidence: float = 0.5
    min_tracking_confidence: float = 0.5
    output_face_blendshapes: bool = False
    output_facial_transformation_matrixes: bool = True

    # Experimental EAR & adaptive calibration settings (R04: not universal thresholds)
    ear_threshold_default: float = 0.23
    ear_hysteresis_margin: float = 0.02
    ear_calibration_multiplier: float = 0.75
    calibration_duration_sec: float = 3.0
    calibration_max_duration_sec: float = 10.0
    calibration_min_samples: int = 25
    calibration_stable_frames: int = 5

    # Experimental MAR threshold (logged; not a direct drowsiness alarm)
    mar_threshold_experimental: float = 0.65

    # Temporal eye-closure escalation & recovery settings in seconds (R02/R03)
    prolonged_closure_sec: float = 1.2      # Level 1
    drowsiness_warning_sec: float = 2.0     # Level 2
    severe_drowsiness_sec: float = 4.0      # Level 3
    recovery_open_sec: float = 0.5
    evidence_cap_sec: float = 6.0
    evidence_decay_open_rate: float = 2.0
    evidence_decay_lost_rate: float = 1.0
    tracking_lost_grace_sec: float = 0.3
    max_dt_sec: float = 0.25
    black_frame_mean_thresh: float = 5.0
    black_frame_std_thresh: float = 2.0
    black_frame_duration_sec: float = 1.0

    # Experimental head-pose distraction settings (R05: disabled by default)
    enable_head_pose_warning: bool = False
    head_yaw_threshold_deg: float = 30.0
    head_pitch_threshold_deg: float = 20.0
    head_distraction_sec: float = 2.0

    # Alert & logging settings
    alert_cooldown_sec: float = 2.0
    alert_repeat_level1_sec: float = 2.0
    alert_repeat_level2_sec: float = 1.0
    alert_repeat_level3_sec: float = 0.5
    enable_audio: bool = True
    csv_log_interval_sec: float = 0.25
    csv_flush_interval_sec: float = 2.0
    log_dir: str = "logs"

    # Real-time SVM & Eye ROI settings (DMS-ML-03; experimental defaults)
    detection_mode: str = "ear"  # "ear" | "svm"
    svm_model_path: str = "models/eye_state_svm.joblib"
    svm_metadata_path: str = "models/eye_state_svm.metadata.json"
    svm_verify_sha256: bool = True
    svm_batch_two_eyes: bool = True
    svm_aggregation_policy: str = "mean_margin_conflict_guard"
    svm_single_eye_policy: str = "unknown"
    svm_conflict_abs_margin: float = 0.25
    svm_extreme_asymmetry_gap: float = 2.0
    roi_padding_scale: float = 1.6
    roi_enable_roll_alignment: bool = True
    roi_min_size_px: int = 16
    roi_max_oob_ratio: float = 0.12

    def validate(self) -> None:
        """Validate numeric ranges and invariants."""
        if not (0.05 <= self.ear_threshold_default <= 0.45):
            raise ValueError(
                f"ear_threshold_default must be in [0.05, 0.45], got {self.ear_threshold_default}"
            )
        if not (0.0 <= self.ear_hysteresis_margin <= 0.15):
            raise ValueError(
                f"ear_hysteresis_margin must be in [0.0, 0.15], got {self.ear_hysteresis_margin}"
            )
        if not (0.4 <= self.ear_calibration_multiplier <= 0.95):
            raise ValueError(
                "ear_calibration_multiplier must be in [0.4, 0.95], "
                f"got {self.ear_calibration_multiplier}"
            )
        if not (0.30 <= self.mar_threshold_experimental <= 1.50):
            raise ValueError(
                f"mar_threshold_experimental must be in [0.30, 1.50], got {self.mar_threshold_experimental}"
            )
        if self.prolonged_closure_sec <= 0.0:
            raise ValueError("prolonged_closure_sec must be > 0")
        if self.drowsiness_warning_sec < self.prolonged_closure_sec:
            raise ValueError(
                "drowsiness_warning_sec must be >= prolonged_closure_sec"
            )
        if self.severe_drowsiness_sec < self.drowsiness_warning_sec:
            raise ValueError(
                "severe_drowsiness_sec must be >= drowsiness_warning_sec"
            )
        if self.calibration_max_duration_sec < self.calibration_duration_sec:
            raise ValueError(
                "calibration_max_duration_sec must be >= calibration_duration_sec"
            )
        if self.recovery_open_sec <= 0.0:
            raise ValueError("recovery_open_sec must be > 0")
        if self.evidence_cap_sec < self.severe_drowsiness_sec:
            raise ValueError("evidence_cap_sec must be >= severe_drowsiness_sec")
        if self.max_dt_sec <= 0.0:
            raise ValueError("max_dt_sec must be > 0")
        if self.alert_cooldown_sec < 0.0:
            raise ValueError("alert_cooldown_sec must be >= 0")
        if self.detection_mode not in ("ear", "svm"):
            raise ValueError(f"detection_mode must be 'ear' or 'svm', got {self.detection_mode!r}")
        if not (1.0 <= self.roi_padding_scale <= 3.0):
            raise ValueError(f"roi_padding_scale must be in [1.0, 3.0], got {self.roi_padding_scale}")
        if self.roi_min_size_px < 8:
            raise ValueError(f"roi_min_size_px must be >= 8, got {self.roi_min_size_px}")
        if not (0.0 <= self.roi_max_oob_ratio <= 0.5):
            raise ValueError(f"roi_max_oob_ratio must be in [0.0, 0.5], got {self.roi_max_oob_ratio}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def load(cls, path: str | Path | None = None) -> "BaselineConfig":
        """Load configuration from JSON file if provided/present, else defaults."""
        if path is None:
            cfg = cls()
            cfg.validate()
            return cfg

        cfg_path = Path(path)
        with cfg_path.open("r", encoding="utf-8") as f:
            raw = json.load(f)

        valid_fields = set(cls.__dataclass_fields__.keys())
        filtered = {k: v for k, v in raw.items() if k in valid_fields}
        cfg = cls(**filtered)
        cfg.validate()
        return cfg
