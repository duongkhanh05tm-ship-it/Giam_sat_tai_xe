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
    ear_hysteresis_margin: float = 0.015
    ear_calibration_multiplier: float = 0.70
    calibration_duration_sec: float = 3.0
    calibration_max_duration_sec: float = 10.0
    calibration_min_samples: int = 25
    calibration_stable_frames: int = 5

    # Experimental MAR threshold (logged; not a direct drowsiness alarm)
    mar_threshold_experimental: float = 0.65

    # Temporal eye-closure escalation & recovery settings in seconds (R02/R03)
    blink_min_duration_sec: float = 0.025   # Allows 1-frame fast blink at 30 FPS (~33ms) while rejecting 0-dt
    blink_max_duration_sec: float = 0.60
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

    # Experimental head-pose distraction settings (R05: disabled by default; DMS-POSE-01 P2)
    enable_head_pose_warning: bool = False
    head_pose_method: str = "transform_matrix"
    head_yaw_threshold_deg: float = 30.0
    head_pitch_threshold_deg: float = 20.0
    head_pitch_down_threshold_deg: float = 20.0
    head_pitch_up_threshold_deg: float = 24.0
    head_roll_threshold_deg: float = 25.0
    head_pose_hysteresis_deg: float = 4.0
    head_pose_ema_alpha: float = 0.35
    head_distraction_sec: float = 2.0
    head_recovery_forward_sec: float = 0.5
    head_roll_triggers_distraction: bool = False

    # Alert & logging settings
    # Repeat intervals are measured START-TO-START (from start of one pattern to start of next).
    alert_cooldown_sec: float = 3.0
    alert_repeat_level1_sec: float = 3.0
    alert_repeat_level2_sec: float = 2.4
    alert_repeat_level3_sec: float = 2.65
    enable_audio: bool = True
    audio_sample_rate: int = 44100
    audio_fade_ms: int = 15
    audio_max_volume: float = 0.45
    # Level 1 (Nhắc nhở): 2 long tones (700ms + 200ms gap + 700ms = 1.60s) @ 880 Hz
    audio_l1_freq_hz: float = 880.0
    audio_l1_tone_ms: int = 700
    audio_l1_gap_ms: int = 200
    audio_l1_pulses: int = 2
    audio_l1_volume: float = 0.28
    # Level 2 (Cảnh báo nguy hiểm): alternating 900/1200 Hz, 8x250ms = 2.00s
    audio_l2_freq_low_hz: float = 900.0
    audio_l2_freq_high_hz: float = 1200.0
    audio_l2_segment_ms: int = 250
    audio_l2_segments: int = 8
    audio_l2_volume: float = 0.34
    # Level 3 (Cảnh báo khẩn cấp): continuous FM siren 850-1500 Hz, 4x600ms = 2.40s
    audio_l3_freq_low_hz: float = 850.0
    audio_l3_freq_high_hz: float = 1500.0
    audio_l3_cycle_ms: int = 600
    audio_l3_cycles: int = 4
    audio_l3_volume: float = 0.40
    csv_log_interval_sec: float = 0.25
    csv_flush_interval_sec: float = 2.0
    log_dir: str = "logs"

    # Real-time SVM & Eye ROI settings (DMS-ML-03; experimental defaults)
    detection_mode: str = "ear"  # "ear" | "svm" | "hybrid"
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

    # Hybrid EAR + Frozen SVM fusion settings (DMS-HYBRID-01; frozen Dev-selected H3a)
    hybrid_policy: str = "borderline_margin_aware"
    hybrid_deep_ear_ratio: float = 0.75
    hybrid_svm_open_veto_margin: float = 0.25
    hybrid_temporal_open_confirm_frames: int = 3
    hybrid_use_ear_blink: bool = True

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
        if not (0.01 <= self.blink_min_duration_sec < self.blink_max_duration_sec <= 1.5):
            raise ValueError(
                "blink_min_duration_sec/blink_max_duration_sec must satisfy "
                f"0.01 <= min < max <= 1.5, got ({self.blink_min_duration_sec}, {self.blink_max_duration_sec})"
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
        self._validate_audio_config()
        if self.detection_mode not in ("ear", "svm", "hybrid"):
            raise ValueError(
                f"detection_mode must be 'ear', 'svm', or 'hybrid', got {self.detection_mode!r}"
            )
        if self.hybrid_policy not in (
            "agreement_aware",
            "borderline_margin_aware",
            "temporal_consistency_aware",
        ):
            raise ValueError(f"Invalid hybrid_policy={self.hybrid_policy!r}")
        if not (0.30 <= float(self.hybrid_deep_ear_ratio) <= 1.0):
            raise ValueError(
                f"hybrid_deep_ear_ratio must be in [0.30, 1.0], got {self.hybrid_deep_ear_ratio}"
            )
        if not (0.0 <= float(self.hybrid_svm_open_veto_margin) <= 5.0):
            raise ValueError(
                "hybrid_svm_open_veto_margin must be in [0.0, 5.0], "
                f"got {self.hybrid_svm_open_veto_margin}"
            )
        if not (1 <= int(self.hybrid_temporal_open_confirm_frames) <= 30):
            raise ValueError(
                "hybrid_temporal_open_confirm_frames must be in [1, 30], "
                f"got {self.hybrid_temporal_open_confirm_frames}"
            )
        if not (1.0 <= self.roi_padding_scale <= 3.0):
            raise ValueError(f"roi_padding_scale must be in [1.0, 3.0], got {self.roi_padding_scale}")
        if self.roi_min_size_px < 8:
            raise ValueError(f"roi_min_size_px must be >= 8, got {self.roi_min_size_px}")
        if not (0.0 <= self.roi_max_oob_ratio <= 0.5):
            raise ValueError(f"roi_max_oob_ratio must be in [0.0, 0.5], got {self.roi_max_oob_ratio}")

    def _validate_audio_config(self) -> None:
        """Validate audio pattern parameters to prevent negative durations, invalid freqs, or clipping."""
        if not (8000 <= int(self.audio_sample_rate) <= 96000):
            raise ValueError(f"audio_sample_rate must be in [8000, 96000], got {self.audio_sample_rate}")
        if not (0 <= int(self.audio_fade_ms) <= 100):
            raise ValueError(f"audio_fade_ms must be in [0, 100], got {self.audio_fade_ms}")
        if not (0.05 <= float(self.audio_max_volume) <= 0.80):
            raise ValueError(f"audio_max_volume must be in [0.05, 0.80], got {self.audio_max_volume}")

        for name, vol in (
            ("audio_l1_volume", self.audio_l1_volume),
            ("audio_l2_volume", self.audio_l2_volume),
            ("audio_l3_volume", self.audio_l3_volume),
        ):
            if not (0.01 <= float(vol) <= float(self.audio_max_volume)):
                raise ValueError(f"{name} must be in [0.01, {self.audio_max_volume}], got {vol}")

        nyquist_safe = 0.45 * float(self.audio_sample_rate)
        for name, freq in (
            ("audio_l1_freq_hz", self.audio_l1_freq_hz),
            ("audio_l2_freq_low_hz", self.audio_l2_freq_low_hz),
            ("audio_l2_freq_high_hz", self.audio_l2_freq_high_hz),
            ("audio_l3_freq_low_hz", self.audio_l3_freq_low_hz),
            ("audio_l3_freq_high_hz", self.audio_l3_freq_high_hz),
        ):
            if not (100.0 <= float(freq) <= min(4000.0, nyquist_safe)):
                raise ValueError(f"{name} must be in [100, {min(4000.0, nyquist_safe):.0f}] Hz, got {freq}")

        if self.audio_l2_freq_high_hz <= self.audio_l2_freq_low_hz:
            raise ValueError("audio_l2_freq_high_hz must be > audio_l2_freq_low_hz")
        if self.audio_l3_freq_high_hz <= self.audio_l3_freq_low_hz:
            raise ValueError("audio_l3_freq_high_hz must be > audio_l3_freq_low_hz")

        if self.audio_l1_tone_ms <= 0 or self.audio_l1_gap_ms < 0 or self.audio_l1_pulses < 1:
            raise ValueError("Invalid L1 duration/pulse settings")
        if self.audio_l2_segment_ms <= 0 or self.audio_l2_segments < 2:
            raise ValueError("Invalid L2 segment settings")
        if self.audio_l3_cycle_ms <= 0 or self.audio_l3_cycles < 1:
            raise ValueError("Invalid L3 siren cycle settings")

        l1_dur = (self.audio_l1_tone_ms * self.audio_l1_pulses + self.audio_l1_gap_ms * (self.audio_l1_pulses - 1)) / 1000.0
        l2_dur = (self.audio_l2_segment_ms * self.audio_l2_segments) / 1000.0
        l3_dur = (self.audio_l3_cycle_ms * self.audio_l3_cycles) / 1000.0
        for lvl, rep, dur in (
            (1, self.alert_repeat_level1_sec, l1_dur),
            (2, self.alert_repeat_level2_sec, l2_dur),
            (3, self.alert_repeat_level3_sec, l3_dur),
        ):
            if rep <= 0.0:
                raise ValueError(f"alert_repeat_level{lvl}_sec must be > 0, got {rep}")
            if rep < dur:
                raise ValueError(
                    f"alert_repeat_level{lvl}_sec ({rep}s, start-to-start) must be >= "
                    f"pattern duration ({dur:.2f}s) to avoid self-overlap"
                )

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
