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

from src.alert_system import AlertSystem
from src.calibration import BaselineCalibrator, CalibrationProfile, CalibrationProgressInfo
from src.config import BaselineConfig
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
from src.hud import draw_eye_contours, draw_hud, fit_frame_to_window
from src.session_logger import SessionLogger, close_runtime_logger, setup_runtime_logger
from src.temporal_detector import DriverStateSnapshot, DriverTemporalAnalyzer, FrameMetricsInput
from src.video_source import VideoSource, is_black_frame


WINDOW_NAME = "Giam Sat Tai Xe - EAR Baseline"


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


def _make_calibrator(cfg: BaselineConfig) -> BaselineCalibrator:
    return BaselineCalibrator(
        duration_sec=cfg.calibration_duration_sec,
        min_samples=cfg.calibration_min_samples,
        multiplier=cfg.ear_calibration_multiplier,
        default_threshold=cfg.ear_threshold_default,
        max_duration_sec=cfg.calibration_max_duration_sec,
        stable_frames_required=cfg.calibration_stable_frames,
    )


def run_baseline_monitor(
    source: str | int = 0,
    config: BaselineConfig | None = None,
    run_calibration: bool = False,
    enable_log: bool = True,
    headless: bool = False,
    max_frames: int | None = None,
    show_contours: bool = True,
) -> RunSummary:
    """Run the EAR computer vision baseline on a webcam or video file."""
    cfg = config if config is not None else BaselineConfig()
    cfg.validate()

    app_logger = setup_runtime_logger(cfg.log_dir if enable_log else None)
    app_logger.info("Starting baseline monitor (source=%s, headless=%s)", source, headless)

    calibrator = _make_calibrator(cfg) if run_calibration else None
    analyzer = DriverTemporalAnalyzer(cfg)
    alerter = AlertSystem(
        cooldown_sec=cfg.alert_cooldown_sec,
        enable_audio=(cfg.enable_audio and not headless),
        repeat_intervals={
            1: cfg.alert_repeat_level1_sec,
            2: cfg.alert_repeat_level2_sec,
            3: cfg.alert_repeat_level3_sec,
        },
    )
    session_logger = (
        SessionLogger(
            log_dir=cfg.log_dir,
            log_interval_sec=cfg.csv_log_interval_sec,
            flush_interval_sec=cfg.csv_flush_interval_sec,
        )
        if enable_log
        else None
    )

    video: VideoSource | None = None
    landmarker: MediaPipeFaceLandmarker | None = None
    calibration_profile: CalibrationProfile | None = None

    frames_processed = 0
    faces_detected = 0
    prolonged_events = 0
    warning_events = 0
    prev_drowsiness_state = "NORMAL"

    frame_times: deque[float] = deque(maxlen=30)
    fps = 0.0
    window_initialized = False
    is_fullscreen = False

    try:
        video = VideoSource(
            source=source,
            width=cfg.camera_width,
            height=cfg.camera_height,
        )
        landmarker = MediaPipeFaceLandmarker(cfg)

        if session_logger is not None:
            session_logger.write_metadata(str(source), cfg.to_dict(), None)

        while True:
            if max_frames is not None and frames_processed >= max_frames:
                break

            packet = video.read()
            if packet is None:
                app_logger.info("End of video stream or frame read failed.")
                break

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

            # Always run MediaPipe on unflipped frame for consistent anatomical landmarks
            face_obs = landmarker.detect_video_frame(frame, packet.timestamp_ms)

            ear_l = ear_r = mar = None
            head_pose = None
            left_contour = right_contour = None

            if face_obs.has_face and face_obs.landmarks is not None:
                faces_detected += 1
                lm = face_obs.landmarks
                ear_l = eye_aspect_ratio(lm, LEFT_EYE_IDX, w, h)
                ear_r = eye_aspect_ratio(lm, RIGHT_EYE_IDX, w, h)
                mar = mouth_aspect_ratio(lm, w, h)

                head_pose = head_pose_from_transform_matrix(face_obs.transform_matrix)
                if head_pose is None:
                    head_pose = head_pose_angles(lm, w, h)

                if show_contours and not headless:
                    left_contour = extract_eye_contour_pixels(lm, LEFT_EYE_CONTOUR_IDX, w, h)
                    right_contour = extract_eye_contour_pixels(lm, RIGHT_EYE_CONTOUR_IDX, w, h)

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
                            str(source), cfg.to_dict(), calibration_profile
                        )

            pitch = head_pose[0] if head_pose is not None else None
            yaw = head_pose[1] if head_pose is not None else None
            roll = head_pose[2] if head_pose is not None else None

            if calibrating_now:
                ear_avg = (
                    0.5 * (ear_l + ear_r)
                    if (ear_l is not None and ear_r is not None)
                    else None
                )
                snapshot = DriverStateSnapshot(
                    timestamp_sec=packet.timestamp_sec,
                    dt_sec=0.0,
                    tracking_status=(
                        "TRACKING_OK"
                        if (face_obs.has_face and not black_frame)
                        else ("CAMERA_BLACK_FRAME" if black_frame else "TRACKING_LOST")
                    ),
                    eye_state="OPEN" if (ear_avg is not None and ear_avg >= analyzer.ear_threshold) else ("CLOSED" if ear_avg is not None else "UNKNOWN"),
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

                if snapshot.alert_level > 0:
                    alerter.trigger(snapshot.alert_level)
                else:
                    alerter.clear()

            if session_logger is not None:
                session_logger.log_snapshot(snapshot, packet.timestamp_ms, fps)

            frames_processed += 1

            if not headless:
                if not window_initialized:
                    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
                    cv2.resizeWindow(WINDOW_NAME, w, h)
                    window_initialized = True

                display = frame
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
                        ("OK" if calibration_profile.calibrated else "FAILED")
                        if calibration_profile is not None
                        else None
                    ),
                    calibration_info=cal_info,
                )

                rendered = display
                try:
                    _wx, _wy, win_w, win_h = cv2.getWindowImageRect(WINDOW_NAME)
                    if win_w > 0 and win_h > 0:
                        rendered = fit_frame_to_window(display, win_w, win_h)
                except Exception:
                    rendered = display

                cv2.imshow(WINDOW_NAME, rendered)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q") or key == 27:
                    break
                if key == ord("r"):
                    analyzer.reset()
                    alerter.clear()
                    app_logger.info("Runtime counters reset by user.")
                elif key in (ord("c"), ord("C")):
                    calibrator = _make_calibrator(cfg)
                    calibration_profile = None
                    analyzer.reset(clear_history=False)
                    alerter.clear()
                    app_logger.info("Recalibration triggered by user ('c').")
                elif key in (ord("v"), ord("V")):
                    show_contours = not show_contours
                elif key in (ord("f"), ord("F")):
                    is_fullscreen = not is_fullscreen
                    try:
                        mode = cv2.WINDOW_FULLSCREEN if is_fullscreen else cv2.WINDOW_NORMAL
                        cv2.setWindowProperty(WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, mode)
                    except Exception as exc:
                        app_logger.warning("Fullscreen toggle not supported by backend: %s", exc)

                try:
                    if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                        break
                except Exception:
                    pass

        # If calibration did not finish before short stream ended, finalize safely
        if calibrator is not None and not calibrator.is_finished:
            calibration_profile = calibrator.finalize()
            if session_logger is not None:
                session_logger.write_metadata(str(source), cfg.to_dict(), calibration_profile)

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
