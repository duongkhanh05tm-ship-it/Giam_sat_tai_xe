"""Canonical per-frame driver monitoring inference engine shared by CLI and PySide6 desktop.

Origin: Extracted cleanly from src/pipeline.py for DMS-UI-01 (single canonical owner).

Guarantees:
- ONE MediaPipeFaceLandmarker inference per frame.
- ONE frozen RealTimeSVMEyeClassifier loaded once at initialization when needed.
- Preserves exact per-frame parity with Locked Evaluation:
    * Frozen Eye Calibration C1 receives the exact legacy head_pose tuple from
      face_metrics.head_pose_from_transform_matrix / head_pose_angles (unchanged!).
    * Frozen Hybrid H3a + DriverTemporalAnalyzer run identically for eye risk.
    * Canonical Head Pose Method A + HeadPoseCalibrator + HeadDistractionAnalyzer (P2)
      run independently for head orientation risk.
    * AlertArbitrator enforces Eye L3 > Eye L2 > Eye L1 > Head Distraction deterministically.
- Zero GUI dependency (no cv2.imshow, no PySide6 import).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
import time
from typing import Any

import numpy as np

from src.calibration import BaselineCalibrator, CalibrationProfile, CalibrationProgressInfo
from src.config import BaselineConfig
from src.eye_fusion import HybridEyeStateFusion, HybridFusionConfig
from src.eye_roi import DualEyeROIResult, EyeROIConfig, extract_dual_eye_rois
from src.face_landmarker import MediaPipeFaceLandmarker
from src.face_metrics import (
    LEFT_EYE_CONTOUR_IDX,
    LEFT_EYE_IDX,
    RIGHT_EYE_CONTOUR_IDX,
    RIGHT_EYE_IDX,
    eye_aspect_ratio,
    extract_eye_contour_pixels,
    head_pose_angles,
    head_pose_from_transform_matrix,
    mouth_aspect_ratio,
)
from src.head_pose import (
    AlertArbitrator,
    ArbitratedAlert,
    HeadDistractionAnalyzer,
    HeadPoseCalibrator,
    HeadPoseConfig,
    HeadPoseMeasurement,
    HeadPoseSnapshot,
    extract_head_pose_from_matrix,
)
from src.svm_eye_classifier import (
    DualEyeSVMOutput,
    RealTimeSVMEyeClassifier,
    SVMEyeClassifierConfig,
)
from src.temporal_detector import DriverStateSnapshot, DriverTemporalAnalyzer, FrameMetricsInput
from src.video_source import is_black_frame


def make_eye_calibrator(cfg: BaselineConfig) -> BaselineCalibrator:
    return BaselineCalibrator(
        duration_sec=cfg.calibration_duration_sec,
        min_samples=cfg.calibration_min_samples,
        multiplier=cfg.ear_calibration_multiplier,
        default_threshold=cfg.ear_threshold_default,
        max_duration_sec=cfg.calibration_max_duration_sec,
        stable_frames_required=cfg.calibration_stable_frames,
    )


def make_roi_config(cfg: BaselineConfig) -> EyeROIConfig:
    return EyeROIConfig(
        padding_scale=cfg.roi_padding_scale,
        enable_roll_alignment=cfg.roi_enable_roll_alignment,
        min_roi_size_px=cfg.roi_min_size_px,
        max_oob_ratio=cfg.roi_max_oob_ratio,
    )


def make_svm_config(cfg: BaselineConfig) -> SVMEyeClassifierConfig:
    return SVMEyeClassifierConfig(
        model_path=cfg.svm_model_path,
        metadata_path=cfg.svm_metadata_path,
        verify_sha256=cfg.svm_verify_sha256,
        batch_two_eyes=cfg.svm_batch_two_eyes,
        aggregation_policy=cfg.svm_aggregation_policy,
        single_eye_policy=cfg.svm_single_eye_policy,
        conflict_abs_margin=cfg.svm_conflict_abs_margin,
        extreme_asymmetry_gap=cfg.svm_extreme_asymmetry_gap,
    )


def make_hybrid_config(cfg: BaselineConfig) -> HybridFusionConfig:
    return HybridFusionConfig(
        policy=cfg.hybrid_policy,
        deep_ear_ratio=cfg.hybrid_deep_ear_ratio,
        svm_open_veto_margin=cfg.hybrid_svm_open_veto_margin,
        temporal_open_confirm_frames=cfg.hybrid_temporal_open_confirm_frames,
    )


def make_head_pose_config(cfg: BaselineConfig) -> HeadPoseConfig:
    return HeadPoseConfig(
        method=cfg.head_pose_method,
        enable_warning=cfg.enable_head_pose_warning,
        yaw_threshold_deg=cfg.head_yaw_threshold_deg,
        pitch_down_threshold_deg=cfg.head_pitch_down_threshold_deg,
        pitch_up_threshold_deg=cfg.head_pitch_up_threshold_deg,
        roll_threshold_deg=cfg.head_roll_threshold_deg,
        hysteresis_deg=cfg.head_pose_hysteresis_deg,
        ema_alpha=cfg.head_pose_ema_alpha,
        distraction_duration_sec=cfg.head_distraction_sec,
        recovery_forward_sec=cfg.head_recovery_forward_sec,
        roll_triggers_distraction=cfg.head_roll_triggers_distraction,
        tracking_lost_grace_sec=cfg.tracking_lost_grace_sec,
        max_dt_sec=cfg.max_dt_sec,
        cal_duration_sec=cfg.calibration_duration_sec,
        cal_max_duration_sec=cfg.calibration_max_duration_sec,
        cal_min_samples=cfg.calibration_min_samples,
        cal_stable_frames=cfg.calibration_stable_frames,
    )


@dataclass
class FrameProcessingOutput:
    """Complete per-frame output from the canonical MonitoringEngine."""

    snapshot: DriverStateSnapshot
    head_snapshot: HeadPoseSnapshot
    arbitrated_alert: ArbitratedAlert
    calibration_profile: CalibrationProfile | None
    calibration_info: CalibrationProgressInfo | None
    calibration_progress: float | None
    calibration_just_finished: bool
    dual_roi: DualEyeROIResult | None
    svm_output: DualEyeSVMOutput | None
    left_contour: np.ndarray | None
    right_contour: np.ndarray | None
    has_face: bool
    is_black_frame: bool
    stage_ms: dict[str, float]


class MonitoringEngine:
    """Single canonical per-frame inference engine shared by OpenCV CLI and PySide6 desktop."""

    def __init__(
        self,
        config: BaselineConfig | None = None,
        *,
        mode: str | None = None,
        compare_mode: bool = False,
        run_calibration: bool = False,
        svm_classifier: RealTimeSVMEyeClassifier | None = None,
    ) -> None:
        self.config = config if config is not None else BaselineConfig()
        self.config.validate()

        self.active_mode = (mode if mode is not None else self.config.detection_mode).strip().lower()
        if self.active_mode not in ("ear", "svm", "hybrid"):
            raise ValueError(
                f"Unsupported mode={self.active_mode!r}; expected 'ear', 'svm', or 'hybrid'."
            )
        self.compare_mode = bool(compare_mode)
        self.run_calibration = bool(run_calibration)

        self.roi_cfg = make_roi_config(self.config)
        self.svm_cfg = make_svm_config(self.config)
        self.hybrid_cfg = make_hybrid_config(self.config)
        self.head_pose_cfg = make_head_pose_config(self.config)

        need_svm = (self.active_mode in ("svm", "hybrid")) or self.compare_mode
        self.active_svm: RealTimeSVMEyeClassifier | None = None
        if need_svm:
            self.active_svm = (
                svm_classifier
                if svm_classifier is not None
                else RealTimeSVMEyeClassifier(svm_config=self.svm_cfg, roi_config=self.roi_cfg)
            )

        self.calibrator: BaselineCalibrator | None = (
            make_eye_calibrator(self.config) if self.run_calibration else None
        )
        self.calibration_profile: CalibrationProfile | None = None
        self.head_calibrator: HeadPoseCalibrator | None = (
            HeadPoseCalibrator(self.head_pose_cfg) if self.run_calibration else None
        )
        self.head_analyzer = HeadDistractionAnalyzer(self.head_pose_cfg)

        self.hybrid_fusion = (
            HybridEyeStateFusion(self.hybrid_cfg) if self.active_mode == "hybrid" else None
        )
        self.analyzer = DriverTemporalAnalyzer(
            self.config,
            hybrid_fusion=self.hybrid_fusion,
            hybrid_use_ear_blink=self.config.hybrid_use_ear_blink,
        )
        self.landmarker: MediaPipeFaceLandmarker | None = MediaPipeFaceLandmarker(self.config)

        # Session counters
        self.frames_processed: int = 0
        self.faces_detected: int = 0
        self.prolonged_events: int = 0
        self.warning_events: int = 0
        self.svm_frames_classified: int = 0
        self.svm_unknown_frames: int = 0
        self._prev_drowsiness_state: str = "NORMAL"
        self.last_snapshot: DriverStateSnapshot | None = None

    def build_session_extra_meta(self) -> dict[str, Any]:
        return {
            "active_mode": self.active_mode,
            "compare_mode": self.compare_mode,
            "svm_model_loaded": self.active_svm is not None,
            "model_id": self.active_svm.model_id if self.active_svm is not None else None,
            "model_sha256": self.active_svm.model_sha256 if self.active_svm is not None else None,
            "config_fingerprint": (
                self.active_svm.config_fingerprint if self.active_svm is not None else None
            ),
            "roi_config": self.roi_cfg.to_dict(),
            "svm_config": self.svm_cfg.to_dict() if self.active_svm is not None else None,
            "hybrid_config": self.hybrid_cfg.to_dict() if self.active_mode == "hybrid" else None,
            "head_pose_warning_enabled": self.head_pose_cfg.enable_warning,
        }

    def set_head_pose_warning_enabled(self, enabled: bool) -> None:
        """Toggle R05 opt-in head distraction warning live without altering eye modules."""
        flag = bool(enabled)
        self.config.enable_head_pose_warning = flag
        self.head_pose_cfg = replace(self.head_pose_cfg, enable_warning=flag)
        self.head_analyzer.config = self.head_pose_cfg

    def request_recalibration(self) -> None:
        """Restart both Eye C1 and independent Head Pose neutral calibration cleanly."""
        self.calibrator = make_eye_calibrator(self.config)
        self.head_calibrator = HeadPoseCalibrator(self.head_pose_cfg)
        self.calibration_profile = None
        self.analyzer.reset(clear_history=False)
        self.head_analyzer.reset(clear_history=False)

    def reset_counters(self) -> None:
        """Reset active temporal accumulators and historical counters."""
        self.analyzer.reset(clear_history=True)
        self.head_analyzer.reset(clear_history=True)
        self.prolonged_events = 0
        self.warning_events = 0
        self._prev_drowsiness_state = "NORMAL"

    def finalize_if_calibrating(self) -> CalibrationProfile | None:
        """Safely finalize calibration if stream ended before calibration completed."""
        if self.calibrator is not None and not self.calibrator.is_finished:
            self.calibration_profile = self.calibrator.finalize()
        if self.head_calibrator is not None and not self.head_calibrator.is_finished:
            hp_prof = self.head_calibrator.finalize(timed_out=True)
            self.head_analyzer.set_calibration(hp_prof)
        return self.calibration_profile

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        timestamp_sec: float,
        timestamp_ms: int,
        *,
        extract_contours: bool = False,
        extract_roi_when_ear: bool = False,
    ) -> FrameProcessingOutput:
        """Run one canonical inference step on a raw unflipped BGR frame."""
        if self.landmarker is None:
            raise RuntimeError("MonitoringEngine has been closed.")

        stage_ms: dict[str, float] = {}
        h, w = frame_bgr.shape[:2]
        black_frame = is_black_frame(
            frame_bgr,
            mean_thresh=self.config.black_frame_mean_thresh,
            std_thresh=self.config.black_frame_std_thresh,
        )

        # Single MediaPipe FaceLandmarker forward pass on raw unflipped frame
        t_mp0 = time.perf_counter()
        face_obs = self.landmarker.detect_video_frame(frame_bgr, timestamp_ms)
        stage_ms["mediapipe_ms"] = (time.perf_counter() - t_mp0) * 1000.0

        ear_l = ear_r = mar = None
        head_pose = None
        head_meas: HeadPoseMeasurement | None = None
        left_contour = right_contour = None
        dual_roi: DualEyeROIResult | None = None
        svm_out: DualEyeSVMOutput | None = None

        if face_obs.has_face and face_obs.landmarks is not None and not black_frame:
            self.faces_detected += 1
            lm = face_obs.landmarks
            ear_l = eye_aspect_ratio(lm, LEFT_EYE_IDX, w, h)
            ear_r = eye_aspect_ratio(lm, RIGHT_EYE_IDX, w, h)
            mar = mouth_aspect_ratio(lm, w, h)

            # PRESERVE EXACT legacy head_pose tuple for frozen Eye Calibration C1 parity!
            head_pose = head_pose_from_transform_matrix(face_obs.transform_matrix)
            if head_pose is None:
                head_pose = head_pose_angles(lm, w, h)

            # Canonical Method A driver-centric head pose for independent Head Distraction P2
            t_hp0 = time.perf_counter()
            head_meas = extract_head_pose_from_matrix(
                face_obs.transform_matrix,
                is_mirrored_input=False,
                max_valid_abs_angle_deg=self.head_pose_cfg.max_valid_abs_angle_deg,
                max_ortho_error=self.head_pose_cfg.max_ortho_error,
            )
            stage_ms["head_pose_ms"] = (time.perf_counter() - t_hp0) * 1000.0

            if extract_contours:
                left_contour = extract_eye_contour_pixels(lm, LEFT_EYE_CONTOUR_IDX, w, h)
                right_contour = extract_eye_contour_pixels(lm, RIGHT_EYE_CONTOUR_IDX, w, h)

            if self.active_svm is not None:
                dual_roi = extract_dual_eye_rois(frame_bgr, lm, config=self.roi_cfg)
                svm_out = self.active_svm.predict_from_rois(dual_roi)
                self.svm_frames_classified += 1
                if svm_out.aggregate_label == "UNKNOWN":
                    self.svm_unknown_frames += 1
                stage_ms["roi_extract_ms"] = svm_out.roi_extract_ms
                stage_ms["eye_preprocess_ms"] = svm_out.preprocess_ms
                stage_ms["hog_extract_ms"] = svm_out.hog_ms
                stage_ms["svm_predict_ms"] = svm_out.svm_ms
            elif extract_roi_when_ear:
                dual_roi = extract_dual_eye_rois(frame_bgr, lm, config=self.roi_cfg)

        # Eye Calibration C1 (identical sequence to src/pipeline.py)
        cal_progress: float | None = None
        cal_info: CalibrationProgressInfo | None = None
        cal_just_finished = False
        calibrating_now = self.calibrator is not None and not self.calibrator.is_finished
        if calibrating_now:
            assert self.calibrator is not None
            cal_info = self.calibrator.progress_info(timestamp_sec)
            cal_progress = cal_info.progress
            finished_profile = self.calibrator.add_sample(timestamp_sec, ear_l, ear_r, head_pose)
            if finished_profile is not None:
                self.calibration_profile = finished_profile
                self.analyzer.set_calibration(
                    finished_profile.ear_threshold,
                    (
                        finished_profile.neutral_pitch_deg,
                        finished_profile.neutral_yaw_deg,
                        finished_profile.neutral_roll_deg,
                    ),
                )
                self.analyzer.reset(clear_history=False)
                calibrating_now = False
                cal_info = None
                cal_progress = None
                cal_just_finished = True

        pitch = head_pose[0] if head_pose is not None else None
        yaw = head_pose[1] if head_pose is not None else None
        roll = head_pose[2] if head_pose is not None else None

        svm_left_label = svm_out.left.label if svm_out is not None else ""
        svm_right_label = svm_out.right.label if svm_out is not None else ""
        svm_left_margin = svm_out.left.decision_margin if svm_out is not None else None
        svm_right_margin = svm_out.right.decision_margin if svm_out is not None else None
        svm_agg_label = (
            svm_out.aggregate_label
            if svm_out is not None
            else ("UNKNOWN" if self.active_svm is not None else "")
        )
        svm_agg_margin = svm_out.aggregate_margin if svm_out is not None else None
        svm_agg_reason = (
            svm_out.aggregation_reason
            if svm_out is not None
            else ("NO_FACE" if self.active_svm is not None else "")
        )
        roi_q_l = svm_out.left.quality_status if svm_out is not None else ""
        roi_q_r = svm_out.right.quality_status if svm_out is not None else ""
        roi_r_l = svm_out.left.reason_code if svm_out is not None else ""
        roi_r_r = svm_out.right.reason_code if svm_out is not None else ""
        svm_infer_ms = svm_out.total_inference_ms if svm_out is not None else None

        # Independent Head Pose Calibration & Temporal Distraction P2
        t_hpt0 = time.perf_counter()
        head_cal_now = self.head_calibrator is not None and not self.head_calibrator.is_finished
        if head_cal_now:
            assert self.head_calibrator is not None
            hp_prof = self.head_calibrator.add_sample(timestamp_sec, head_meas)
            if hp_prof is not None:
                self.head_analyzer.set_calibration(hp_prof)
                head_cal_now = False
        head_snap = self.head_analyzer.update(
            timestamp_sec,
            head_meas,
            calibrating=head_cal_now,
            is_black_frame=black_frame,
        )
        stage_ms["head_pose_temporal_ms"] = (time.perf_counter() - t_hpt0) * 1000.0

        # Eye Temporal Detector + Deterministic Alert Arbitration
        t_temp0 = time.perf_counter()
        if calibrating_now:
            ear_avg = (
                0.5 * (ear_l + ear_r)
                if (ear_l is not None and ear_r is not None)
                else None
            )
            ear_eye_now = (
                "OPEN"
                if (ear_avg is not None and ear_avg >= self.analyzer.ear_threshold)
                else ("CLOSED" if ear_avg is not None else "UNKNOWN")
            )
            active_eye_now = ear_eye_now
            hyb_reason_now = ""
            hyb_zone_now = ""
            hyb_disagree_now = False
            if self.active_mode == "svm":
                active_eye_now = (
                    svm_agg_label if svm_agg_label in ("OPEN", "CLOSED", "UNKNOWN") else "UNKNOWN"
                )
            elif self.active_mode == "hybrid" and self.hybrid_fusion is not None:
                dec_now = self.hybrid_fusion.fuse_signals(
                    ear_eye_state=ear_eye_now,
                    ear_avg=ear_avg,
                    ear_threshold=self.analyzer.ear_threshold,
                    svm_agg_label=svm_agg_label,
                    svm_agg_margin=svm_agg_margin,
                )
                active_eye_now = dec_now.eye_state
                hyb_reason_now = dec_now.reason_code
                hyb_zone_now = dec_now.ear_zone
                hyb_disagree_now = dec_now.disagreement

            snapshot = DriverStateSnapshot(
                timestamp_sec=timestamp_sec,
                dt_sec=0.0,
                tracking_status=(
                    "TRACKING_OK"
                    if (face_obs.has_face and not black_frame)
                    else ("CAMERA_BLACK_FRAME" if black_frame else "TRACKING_LOST")
                ),
                eye_state=active_eye_now,
                drowsiness_state="NORMAL",
                head_state=head_snap.head_state,
                alert_level=0,
                ear_left=ear_l,
                ear_right=ear_r,
                ear_avg=ear_avg,
                ear_threshold=self.analyzer.ear_threshold,
                mar=mar,
                rel_pitch_deg=head_snap.rel_pitch_deg,
                rel_yaw_deg=head_snap.rel_yaw_deg,
                rel_roll_deg=head_snap.rel_roll_deg,
                observed_closed_sec=0.0,
                closure_evidence_sec=0.0,
                head_deviation_sec=head_snap.head_deviation_sec,
                tracking_lost_sec=0.0,
                blink_count=self.analyzer._blink_count,
                event="",
                stable_open_sec=0.0,
                episode_count=self.analyzer._episode_count,
                active_mode=self.active_mode,
                ear_eye_state=ear_eye_now,
                svm_left_label=svm_left_label,
                svm_right_label=svm_right_label,
                svm_left_margin=svm_left_margin,
                svm_right_margin=svm_right_margin,
                svm_agg_label=svm_agg_label,
                svm_agg_margin=svm_agg_margin,
                svm_agg_reason=svm_agg_reason,
                roi_quality_left=roi_q_l,
                roi_quality_right=roi_q_r,
                roi_reason_left=roi_r_l,
                roi_reason_right=roi_r_r,
                svm_infer_ms=svm_infer_ms,
                hybrid_reason=hyb_reason_now,
                hybrid_ear_zone=hyb_zone_now,
                hybrid_disagreement=hyb_disagree_now,
                ear_open_threshold=self.analyzer.ear_threshold + self.config.ear_hysteresis_margin,
            )
            arb = AlertArbitrator.arbitrate(eye_alert_level=0, head_alert_active=False)
        else:
            metrics_in = FrameMetricsInput(
                timestamp_sec=timestamp_sec,
                has_face=face_obs.has_face,
                ear_left=ear_l,
                ear_right=ear_r,
                mar=mar,
                pitch_deg=pitch,
                yaw_deg=yaw,
                roll_deg=roll,
                is_black_frame=black_frame,
                svm_decision_score=svm_agg_margin,
                svm_eye_label=(
                    1 if svm_agg_label == "CLOSED" else (0 if svm_agg_label == "OPEN" else None)
                ),
                active_mode=self.active_mode,
                external_eye_state=svm_agg_label if self.active_mode == "svm" else None,
                svm_left_label=svm_left_label,
                svm_right_label=svm_right_label,
                svm_left_margin=svm_left_margin,
                svm_right_margin=svm_right_margin,
                svm_agg_label=svm_agg_label,
                svm_agg_margin=svm_agg_margin,
                svm_agg_reason=svm_agg_reason,
                roi_quality_left=roi_q_l,
                roi_quality_right=roi_q_r,
                roi_reason_left=roi_r_l,
                roi_reason_right=roi_r_r,
                svm_infer_ms=svm_infer_ms,
            )
            snapshot = self.analyzer.update(metrics_in)

            if (
                snapshot.drowsiness_state == "PROLONGED_EYE_CLOSURE"
                and self._prev_drowsiness_state == "NORMAL"
            ):
                self.prolonged_events += 1
            if (
                snapshot.drowsiness_state == "DROWSINESS_WARNING"
                and self._prev_drowsiness_state != "DROWSINESS_WARNING"
            ):
                self.warning_events += 1
            self._prev_drowsiness_state = snapshot.drowsiness_state

            snapshot.head_state = head_snap.head_state
            snapshot.rel_pitch_deg = head_snap.rel_pitch_deg
            snapshot.rel_yaw_deg = head_snap.rel_yaw_deg
            snapshot.rel_roll_deg = head_snap.rel_roll_deg
            snapshot.head_deviation_sec = head_snap.head_deviation_sec

            arb = AlertArbitrator.arbitrate(
                eye_alert_level=snapshot.alert_level,
                head_alert_active=head_snap.distraction_active,
            )

        stage_ms["temporal_ms"] = (time.perf_counter() - t_temp0) * 1000.0
        self.frames_processed += 1
        self.last_snapshot = snapshot

        return FrameProcessingOutput(
            snapshot=snapshot,
            head_snapshot=head_snap,
            arbitrated_alert=arb,
            calibration_profile=self.calibration_profile,
            calibration_info=cal_info,
            calibration_progress=cal_progress,
            calibration_just_finished=cal_just_finished,
            dual_roi=dual_roi,
            svm_output=svm_out,
            left_contour=left_contour,
            right_contour=right_contour,
            has_face=bool(face_obs.has_face and not black_frame),
            is_black_frame=black_frame,
            stage_ms=stage_ms,
        )

    def close(self) -> None:
        if self.landmarker is not None:
            try:
                self.landmarker.close()
            finally:
                self.landmarker = None

    def __enter__(self) -> "MonitoringEngine":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()
