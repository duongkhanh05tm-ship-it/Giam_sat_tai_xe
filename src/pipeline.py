"""Real-time baseline monitoring pipeline orchestrator.

Origin: ADAPTED from A1 (murugavel03/AI-Driver-Drowsiness-Distraction-Monitor,
commit 0863f68d29bc67cc84259d56567799db9bcac574, monitor.py::run_monitor, MIT License).
Copyright (c) 2026 Murugavel J (MIT License) - preserved per THIRD_PARTY_NOTICES.md.

Key upgrades for DMS-BASE-01:
- Uses MediaPipe Tasks API (MediaPipeFaceLandmarker, RunningMode.VIDEO).
- Runs inference on unflipped BGR frame for consistent anatomical left/right landmarks
  and only mirrors display output when source is live webcam and mirror_webcam=True.
- Integrates median calibration (R04/R05), decoupled time-based detector (R01-R03),
  non-blocking AlertSystem, buffered SessionLogger, and try/finally resource cleanup.
- Supports headless & max_frames options for automated integration/smoke testing.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import logging
import time

import cv2
import numpy as np

from src.alert_system import AlertSystem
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
    HeadDistractionAnalyzer,
    HeadPoseCalibrator,
    HeadPoseConfig,
    HeadPoseMeasurement,
    HeadPoseSnapshot,
    extract_head_pose_from_matrix,
)
from src.hud import draw_eye_contours, draw_hud, fit_frame_to_window
from src.localization import WINDOW_TITLE_VI
from src.session_logger import SessionLogger, close_runtime_logger, setup_runtime_logger
from src.svm_eye_classifier import (
    DualEyeSVMOutput,
    RealTimeSVMEyeClassifier,
    SVMEyeClassifierConfig,
)
from src.temporal_detector import DriverStateSnapshot, DriverTemporalAnalyzer, FrameMetricsInput
from src.video_source import VideoSource, is_black_frame


WINDOW_NAME = WINDOW_TITLE_VI


@dataclass
class RunSummary:
    """Summary returned after pipeline completes and releases resources."""

    frames_processed: int
    faces_detected: int
    blink_count: int
    prolonged_closure_events: int
    drowsiness_warning_events: int
    avg_fps: float
    log_path: str | None
    calibration: CalibrationProfile | None
    audio_backend: str
    episode_count: int = 0
    active_mode: str = "ear"
    compare_mode: bool = False
    svm_model_loaded: bool = False
    svm_model_sha256: str = ""
    svm_frames_classified: int = 0
    svm_unknown_frames: int = 0
    head_distraction_episodes: int = 0


def _make_head_pose_config(cfg: BaselineConfig) -> HeadPoseConfig:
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


def _make_calibrator(cfg: BaselineConfig) -> BaselineCalibrator:
    return BaselineCalibrator(
        duration_sec=cfg.calibration_duration_sec,
        min_samples=cfg.calibration_min_samples,
        multiplier=cfg.ear_calibration_multiplier,
        default_threshold=cfg.ear_threshold_default,
        max_duration_sec=cfg.calibration_max_duration_sec,
        stable_frames_required=cfg.calibration_stable_frames,
    )


def _make_roi_config(cfg: BaselineConfig) -> EyeROIConfig:
    return EyeROIConfig(
        padding_scale=cfg.roi_padding_scale,
        enable_roll_alignment=cfg.roi_enable_roll_alignment,
        min_roi_size_px=cfg.roi_min_size_px,
        max_oob_ratio=cfg.roi_max_oob_ratio,
    )


def _make_svm_config(cfg: BaselineConfig) -> SVMEyeClassifierConfig:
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


def _make_hybrid_config(cfg: BaselineConfig) -> HybridFusionConfig:
    return HybridFusionConfig(
        policy=cfg.hybrid_policy,
        deep_ear_ratio=cfg.hybrid_deep_ear_ratio,
        svm_open_veto_margin=cfg.hybrid_svm_open_veto_margin,
        temporal_open_confirm_frames=cfg.hybrid_temporal_open_confirm_frames,
    )


def run_baseline_monitor(
    source: str | int = 0,
    config: BaselineConfig | None = None,
    run_calibration: bool = False,
    enable_log: bool = True,
    headless: bool = False,
    max_frames: int | None = None,
    show_contours: bool = True,
    mode: str | None = None,
    compare_mode: bool = False,
    debug_roi: bool = False,
    svm_classifier: RealTimeSVMEyeClassifier | None = None,
    stage_timings: dict[str, list[float]] | None = None,
) -> RunSummary:
    """Run the driver monitoring pipeline in EAR, SVM, or comparison mode."""
    cfg = config if config is not None else BaselineConfig()
    cfg.validate()

    active_mode = (mode if mode is not None else cfg.detection_mode).strip().lower()
    if active_mode not in ("ear", "svm", "hybrid"):
        raise ValueError(
            f"Unsupported mode={active_mode!r}; expected 'ear', 'svm', or 'hybrid'."
        )
    need_svm = (active_mode in ("svm", "hybrid")) or bool(compare_mode)

    app_logger = setup_runtime_logger(cfg.log_dir if enable_log else None)
    app_logger.info(
        "Starting driver monitor (mode=%s, compare=%s, debug_roi=%s, source=%s, headless=%s)",
        active_mode,
        compare_mode,
        debug_roi,
        source,
        headless,
    )

    roi_cfg = _make_roi_config(cfg)
    svm_cfg = _make_svm_config(cfg)
    active_svm: RealTimeSVMEyeClassifier | None = None
    if need_svm:
        # Load frozen SVM model ONCE at initialization (never per-frame, never in pure EAR mode)
        active_svm = (
            svm_classifier
            if svm_classifier is not None
            else RealTimeSVMEyeClassifier(svm_config=svm_cfg, roi_config=roi_cfg)
        )
        app_logger.info(
            "Loaded frozen SVM bundle once: model_id=%s sha256=%s",
            active_svm.model_id,
            active_svm.model_sha256[:16],
        )

    calibrator = _make_calibrator(cfg) if run_calibration else None
    head_pose_cfg = _make_head_pose_config(cfg)
    head_calibrator = HeadPoseCalibrator(head_pose_cfg) if run_calibration else None
    head_analyzer = HeadDistractionAnalyzer(head_pose_cfg)
    hybrid_cfg = _make_hybrid_config(cfg)
    hybrid_fusion = HybridEyeStateFusion(hybrid_cfg) if active_mode == "hybrid" else None
    analyzer = DriverTemporalAnalyzer(
        cfg,
        hybrid_fusion=hybrid_fusion,
        hybrid_use_ear_blink=cfg.hybrid_use_ear_blink,
    )
    # Single AlertSystem scheduler controlled strictly by active_mode
    alerter = AlertSystem(
        cooldown_sec=cfg.alert_cooldown_sec,
        enable_audio=(cfg.enable_audio and not headless),
        repeat_intervals={
            1: cfg.alert_repeat_level1_sec,
            2: cfg.alert_repeat_level2_sec,
            3: cfg.alert_repeat_level3_sec,
        },
        config=cfg,
    )

    video: VideoSource | None = None
    landmarker: MediaPipeFaceLandmarker | None = None
    session_logger: SessionLogger | None = None
    calibration_profile: CalibrationProfile | None = None

    frames_processed = 0
    faces_detected = 0
    prolonged_events = 0
    warning_events = 0
    svm_frames_classified = 0
    svm_unknown_frames = 0
    prev_drowsiness_state = "NORMAL"

    frame_times: deque[float] = deque(maxlen=30)
    fps = 0.0
    window_initialized = False
    is_fullscreen = False
    # Single bounded display letterbox canvas owned by this run (invalidated on window resize)
    letterbox_canvas: np.ndarray | None = None
    letterbox_geom: tuple[int, int, int, int] | None = None

    def _record_timing(stage_name: str, ms: float) -> None:
        if stage_timings is not None:
            stage_timings.setdefault(stage_name, []).append(float(ms))

    def _build_session_extra_meta() -> dict[str, object]:
        return {
            "active_mode": active_mode,
            "compare_mode": bool(compare_mode),
            "debug_roi": bool(debug_roi),
            "svm_model_loaded": active_svm is not None,
            "model_id": active_svm.model_id if active_svm is not None else None,
            "model_sha256": active_svm.model_sha256 if active_svm is not None else None,
            "config_fingerprint": active_svm.config_fingerprint if active_svm is not None else None,
            "roi_config": roi_cfg.to_dict(),
            "svm_config": svm_cfg.to_dict() if active_svm is not None else None,
            "hybrid_config": hybrid_cfg.to_dict() if active_mode == "hybrid" else None,
        }

    try:
        video = VideoSource(
            source=source,
            width=cfg.camera_width,
            height=cfg.camera_height,
        )
        source_type = "webcam" if video.is_live else "video"
        session_logger = (
            SessionLogger(
                log_dir=cfg.log_dir,
                log_interval_sec=cfg.csv_log_interval_sec,
                flush_interval_sec=cfg.csv_flush_interval_sec,
                source_type=source_type,
            )
            if enable_log
            else None
        )
        landmarker = MediaPipeFaceLandmarker(cfg)

        if session_logger is not None:
            session_logger.write_metadata(
                str(source), cfg.to_dict(), None, extra_meta=_build_session_extra_meta()
            )

        while True:
            if max_frames is not None and frames_processed >= max_frames:
                break

            t_frame_start = time.perf_counter()
            packet = video.read()
            t_after_read = time.perf_counter()
            if packet is None:
                app_logger.info("End of video stream or frame read failed.")
                break
            _record_timing("capture_ms", (t_after_read - t_frame_start) * 1000.0)

            now_perf = time.perf_counter()
            frame_times.append(now_perf)
            if len(frame_times) >= 2:
                span = frame_times[-1] - frame_times[0]
                fps = (len(frame_times) - 1) / span if span > 1e-6 else 0.0

            frame = packet.frame
            h, w = frame.shape[:2]
            black_frame = is_black_frame(
                frame,
                mean_thresh=cfg.black_frame_mean_thresh,
                std_thresh=cfg.black_frame_std_thresh,
            )

            # Always run MediaPipe and Eye ROI extraction on RAW unflipped frame
            t_mp0 = time.perf_counter()
            face_obs = landmarker.detect_video_frame(frame, packet.timestamp_ms)
            t_mp1 = time.perf_counter()
            _record_timing("mediapipe_ms", (t_mp1 - t_mp0) * 1000.0)

            ear_l = ear_r = mar = None
            head_pose = None
            head_meas: HeadPoseMeasurement | None = None
            left_contour = right_contour = None
            dual_roi: DualEyeROIResult | None = None
            svm_out: DualEyeSVMOutput | None = None

            if face_obs.has_face and face_obs.landmarks is not None and not black_frame:
                faces_detected += 1
                lm = face_obs.landmarks
                ear_l = eye_aspect_ratio(lm, LEFT_EYE_IDX, w, h)
                ear_r = eye_aspect_ratio(lm, RIGHT_EYE_IDX, w, h)
                mar = mouth_aspect_ratio(lm, w, h)

                head_pose = head_pose_from_transform_matrix(face_obs.transform_matrix)
                if head_pose is None:
                    head_pose = head_pose_angles(lm, w, h)

                t_hp0 = time.perf_counter()
                head_meas = extract_head_pose_from_matrix(
                    face_obs.transform_matrix,
                    is_mirrored_input=False,
                    max_valid_abs_angle_deg=head_pose_cfg.max_valid_abs_angle_deg,
                    max_ortho_error=head_pose_cfg.max_ortho_error,
                )
                _record_timing("head_pose_ms", (time.perf_counter() - t_hp0) * 1000.0)

                if show_contours and not headless:
                    left_contour = extract_eye_contour_pixels(lm, LEFT_EYE_CONTOUR_IDX, w, h)
                    right_contour = extract_eye_contour_pixels(lm, RIGHT_EYE_CONTOUR_IDX, w, h)

                if active_svm is not None:
                    dual_roi = extract_dual_eye_rois(frame, lm, config=roi_cfg)
                    svm_out = active_svm.predict_from_rois(dual_roi)
                    svm_frames_classified += 1
                    if svm_out.aggregate_label == "UNKNOWN":
                        svm_unknown_frames += 1
                    _record_timing("roi_extract_ms", svm_out.roi_extract_ms)
                    _record_timing("eye_preprocess_ms", svm_out.preprocess_ms)
                    _record_timing("hog_extract_ms", svm_out.hog_ms)
                    _record_timing("svm_predict_ms", svm_out.svm_ms)
                elif debug_roi and not headless:
                    dual_roi = extract_dual_eye_rois(frame, lm, config=roi_cfg)

            # Adaptive calibration phase (do NOT accumulate eye-closure duration while calibrating)
            cal_progress: float | None = None
            cal_info: CalibrationProgressInfo | None = None
            calibrating_now = calibrator is not None and not calibrator.is_finished
            if calibrating_now:
                cal_info = calibrator.progress_info(packet.timestamp_sec)
                cal_progress = cal_info.progress
                finished_profile = calibrator.add_sample(
                    packet.timestamp_sec, ear_l, ear_r, head_pose
                )
                if finished_profile is not None:
                    calibration_profile = finished_profile
                    analyzer.set_calibration(
                        finished_profile.ear_threshold,
                        (
                            finished_profile.neutral_pitch_deg,
                            finished_profile.neutral_yaw_deg,
                            finished_profile.neutral_roll_deg,
                        ),
                    )
                    analyzer.reset(clear_history=False)
                    calibrating_now = False
                    cal_info = None
                    cal_progress = None
                    app_logger.info("Calibration complete: %s", finished_profile.status_message)
                    if session_logger is not None:
                        session_logger.write_metadata(
                            str(source),
                            cfg.to_dict(),
                            calibration_profile,
                            extra_meta=_build_session_extra_meta(),
                        )

            pitch = head_pose[0] if head_pose is not None else None
            yaw = head_pose[1] if head_pose is not None else None
            roll = head_pose[2] if head_pose is not None else None

            svm_left_label = svm_out.left.label if svm_out is not None else ""
            svm_right_label = svm_out.right.label if svm_out is not None else ""
            svm_left_margin = svm_out.left.decision_margin if svm_out is not None else None
            svm_right_margin = svm_out.right.decision_margin if svm_out is not None else None
            svm_agg_label = svm_out.aggregate_label if svm_out is not None else ("UNKNOWN" if active_svm is not None else "")
            svm_agg_margin = svm_out.aggregate_margin if svm_out is not None else None
            svm_agg_reason = svm_out.aggregation_reason if svm_out is not None else ("NO_FACE" if active_svm is not None else "")
            roi_q_l = svm_out.left.quality_status if svm_out is not None else ""
            roi_q_r = svm_out.right.quality_status if svm_out is not None else ""
            roi_r_l = svm_out.left.reason_code if svm_out is not None else ""
            roi_r_r = svm_out.right.reason_code if svm_out is not None else ""
            svm_infer_ms = svm_out.total_inference_ms if svm_out is not None else None

            # Independent neutral head-pose calibration & temporal distraction update (never affects Eye C1/H3a)
            t_hp_t0 = time.perf_counter()
            head_cal_now = head_calibrator is not None and not head_calibrator.is_finished
            if head_cal_now:
                hp_prof = head_calibrator.add_sample(packet.timestamp_sec, head_meas)
                if hp_prof is not None:
                    head_analyzer.set_calibration(hp_prof)
                    head_cal_now = False
            head_snap: HeadPoseSnapshot = head_analyzer.update(
                packet.timestamp_sec,
                head_meas,
                calibrating=head_cal_now,
                is_black_frame=black_frame,
            )
            _record_timing("head_pose_temporal_ms", (time.perf_counter() - t_hp_t0) * 1000.0)

            t_temp0 = time.perf_counter()
            arb_source = "NONE"
            if calibrating_now:
                ear_avg = (
                    0.5 * (ear_l + ear_r)
                    if (ear_l is not None and ear_r is not None)
                    else None
                )
                ear_eye_now = (
                    "OPEN"
                    if (ear_avg is not None and ear_avg >= analyzer.ear_threshold)
                    else ("CLOSED" if ear_avg is not None else "UNKNOWN")
                )
                active_eye_now = ear_eye_now
                hyb_reason_now = ""
                hyb_zone_now = ""
                hyb_disagree_now = False
                if active_mode == "svm":
                    active_eye_now = (
                        svm_agg_label if svm_agg_label in ("OPEN", "CLOSED", "UNKNOWN") else "UNKNOWN"
                    )
                elif active_mode == "hybrid" and hybrid_fusion is not None:
                    dec_now = hybrid_fusion.fuse_signals(
                        ear_eye_state=ear_eye_now,
                        ear_avg=ear_avg,
                        ear_threshold=analyzer.ear_threshold,
                        svm_agg_label=svm_agg_label,
                        svm_agg_margin=svm_agg_margin,
                    )
                    active_eye_now = dec_now.eye_state
                    hyb_reason_now = dec_now.reason_code
                    hyb_zone_now = dec_now.ear_zone
                    hyb_disagree_now = dec_now.disagreement
                snapshot = DriverStateSnapshot(
                    timestamp_sec=packet.timestamp_sec,
                    dt_sec=0.0,
                    tracking_status=(
                        "TRACKING_OK"
                        if (face_obs.has_face and not black_frame)
                        else ("CAMERA_BLACK_FRAME" if black_frame else "TRACKING_LOST")
                    ),
                    eye_state=active_eye_now,
                    drowsiness_state="NORMAL",
                    head_state="EXPERIMENTAL_DISABLED" if not cfg.enable_head_pose_warning else "NORMAL",
                    alert_level=0,
                    ear_left=ear_l,
                    ear_right=ear_r,
                    ear_avg=ear_avg,
                    ear_threshold=analyzer.ear_threshold,
                    mar=mar,
                    rel_pitch_deg=pitch,
                    rel_yaw_deg=yaw,
                    rel_roll_deg=roll,
                    observed_closed_sec=0.0,
                    closure_evidence_sec=0.0,
                    head_deviation_sec=0.0,
                    tracking_lost_sec=0.0,
                    blink_count=analyzer._blink_count,
                    event="",
                    stable_open_sec=0.0,
                    episode_count=analyzer._episode_count,
                    active_mode=active_mode,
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
                    ear_open_threshold=analyzer.ear_threshold + cfg.ear_hysteresis_margin,
                )
                alerter.clear()
            else:
                metrics_in = FrameMetricsInput(
                    timestamp_sec=packet.timestamp_sec,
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
                    active_mode=active_mode,
                    external_eye_state=svm_agg_label if active_mode == "svm" else None,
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
                snapshot = analyzer.update(metrics_in)

                if (
                    snapshot.drowsiness_state == "PROLONGED_EYE_CLOSURE"
                    and prev_drowsiness_state == "NORMAL"
                ):
                    prolonged_events += 1
                if (
                    snapshot.drowsiness_state == "DROWSINESS_WARNING"
                    and prev_drowsiness_state != "DROWSINESS_WARNING"
                ):
                    warning_events += 1
                prev_drowsiness_state = snapshot.drowsiness_state

                snapshot.head_state = head_snap.head_state
                snapshot.rel_pitch_deg = head_snap.rel_pitch_deg
                snapshot.rel_yaw_deg = head_snap.rel_yaw_deg
                snapshot.rel_roll_deg = head_snap.rel_roll_deg
                snapshot.head_deviation_sec = head_snap.head_deviation_sec

                arb = AlertArbitrator.arbitrate(
                    eye_alert_level=snapshot.alert_level,
                    head_alert_active=head_snap.distraction_active,
                )
                arb_source = arb.active_source
                if arb.audio_level > 0:
                    alerter.trigger(arb.audio_level)
                else:
                    alerter.clear()
            t_temp1 = time.perf_counter()
            _record_timing("temporal_ms", (t_temp1 - t_temp0) * 1000.0)

            if session_logger is not None:
                session_logger.log_snapshot(
                    snapshot,
                    packet.timestamp_ms,
                    fps,
                    frame_index=frames_processed,
                    head_orientation=head_snap.head_orientation,
                    head_cal_status=head_snap.calibration_status,
                    alert_source=arb_source,
                    head_distraction_episodes=head_snap.distraction_episode_count,
                )

            frames_processed += 1

            t_hud0 = time.perf_counter()
            if not headless:
                if not window_initialized:
                    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
                    cv2.resizeWindow(WINDOW_NAME, w, h)
                    window_initialized = True

                # Copy raw frame so contours/HUD never mutate raw camera buffer
                display = frame.copy()
                if show_contours:
                    draw_eye_contours(display, left_contour, right_contour, snapshot.eye_state)
                if video.is_live and cfg.mirror_webcam:
                    display = cv2.flip(display, 1)

                draw_hud(
                    display,
                    snapshot,
                    fps=fps,
                    mar_threshold=cfg.mar_threshold_experimental,
                    calibration_progress=cal_progress,
                    calibrated=bool(calibration_profile and calibration_profile.calibrated),
                    calibration_status=(
                        (
                            "OK"
                            if calibration_profile.calibrated
                            else ("UNRELIABLE" if calibration_profile.unreliable else "INSUFFICIENT")
                        )
                        if calibration_profile is not None
                        else None
                    ),
                    calibration_info=cal_info,
                    compare_mode=compare_mode,
                    debug_roi=debug_roi,
                    dual_roi=dual_roi,
                    svm_output=svm_out,
                    head_pose_snapshot=head_snap,
                )

                rendered = display
                try:
                    _wx, _wy, win_w, win_h = cv2.getWindowImageRect(WINDOW_NAME)
                    if win_w > 0 and win_h > 0:
                        if win_w == w and win_h == h:
                            rendered = display
                        else:
                            geom = (w, h, int(win_w), int(win_h))
                            geom_changed = letterbox_geom != geom or letterbox_canvas is None
                            if geom_changed:
                                letterbox_canvas = np.empty((int(win_h), int(win_w), 3), dtype=display.dtype)
                                letterbox_geom = geom
                            rendered = fit_frame_to_window(
                                display,
                                win_w,
                                win_h,
                                out_canvas=letterbox_canvas,
                                init_borders=geom_changed,
                            )
                except Exception:
                    rendered = display

                cv2.imshow(WINDOW_NAME, rendered)
                t_hud1 = time.perf_counter()
                _record_timing("hud_ms", (t_hud1 - t_hud0) * 1000.0)
                _record_timing("end_to_end_ms", (t_hud1 - t_frame_start) * 1000.0)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q") or key == 27:
                    break
                if key == ord("r"):
                    analyzer.reset()
                    head_analyzer.reset()
                    alerter.clear()
                    app_logger.info("Runtime counters reset by user.")
                elif key in (ord("c"), ord("C")):
                    calibrator = _make_calibrator(cfg)
                    head_calibrator = HeadPoseCalibrator(head_pose_cfg)
                    calibration_profile = None
                    analyzer.reset(clear_history=False)
                    head_analyzer.reset(clear_history=False)
                    alerter.clear()
                    app_logger.info("Recalibration triggered by user ('c').")
                elif key in (ord("v"), ord("V")):
                    show_contours = not show_contours
                elif key in (ord("f"), ord("F")):
                    is_fullscreen = not is_fullscreen
                    try:
                        win_mode = cv2.WINDOW_FULLSCREEN if is_fullscreen else cv2.WINDOW_NORMAL
                        cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, win_mode)
                    except Exception as exc:
                        app_logger.warning("Fullscreen toggle not supported by backend: %s", exc)

                try:
                    if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                        break
                except Exception:
                    pass
            else:
                _record_timing("end_to_end_ms", (time.perf_counter() - t_frame_start) * 1000.0)

        # If calibration did not finish before short stream ended, finalize safely
        if calibrator is not None and not calibrator.is_finished:
            calibration_profile = calibrator.finalize()
            if session_logger is not None:
                session_logger.write_metadata(
                    str(source),
                    cfg.to_dict(),
                    calibration_profile,
                    extra_meta=_build_session_extra_meta(),
                )

        return RunSummary(
            frames_processed=frames_processed,
            faces_detected=faces_detected,
            blink_count=snapshot.blink_count if frames_processed > 0 else 0,
            prolonged_closure_events=prolonged_events,
            drowsiness_warning_events=warning_events,
            avg_fps=round(fps, 2),
            log_path=session_logger.get_path() if session_logger is not None else None,
            calibration=calibration_profile,
            audio_backend=alerter.backend_name,
            episode_count=snapshot.episode_count if frames_processed > 0 else 0,
            active_mode=active_mode,
            compare_mode=bool(compare_mode),
            svm_model_loaded=active_svm is not None,
            svm_model_sha256=active_svm.model_sha256 if active_svm is not None else "",
            svm_frames_classified=svm_frames_classified,
            svm_unknown_frames=svm_unknown_frames,
            head_distraction_episodes=head_analyzer._episode_count,
        )
    except Exception:
        app_logger.exception(
            "Unhandled runtime error in baseline monitor (frames=%d).", frames_processed
        )
        raise
    finally:
        alerter.close()
        if session_logger is not None:
            session_logger.close()
        if landmarker is not None:
            landmarker.close()
        if video is not None:
            video.release()
        if not headless:
            try:
                cv2.destroyAllWindows()
            except Exception as exc:
                logging.getLogger("giam_sat_tai_xe").warning("cv2.destroyAllWindows failed: %s", exc)
        app_logger.info("Baseline monitor shut down cleanly (frames=%d).", frames_processed)
        close_runtime_logger(app_logger)
