"""Real-time baseline monitoring pipeline orchestrator (OpenCV CLI & headless).

Origin: ADAPTED from A1 (murugavel03/AI-Driver-Drowsiness-Distraction-Monitor,
commit 0863f68d29bc67cc84259d56567799db9bcac574, monitor.py::run_monitor, MIT License).
Copyright (c) 2026 Murugavel J (MIT License) - preserved per THIRD_PARTY_NOTICES.md.

Upgrades for DMS-UI-01:
- Delegates all per-frame MediaPipe, Eye ROI, Frozen SVM, Eye C1 Calibration, Hybrid H3a,
  Eye Temporal, Head Pose Method A + P2 Distraction, and Alert Arbitration logic to the
  single canonical `MonitoringEngine` (`src/monitoring_engine.py`) shared with PySide6.
- Zero duplicated inference code; preserves exact OpenCV CLI behavior and all exports.
"""

from __future__ import annotations

from collections import deque
from contextlib import ExitStack
from dataclasses import dataclass
import logging
import time

import cv2
import numpy as np

from src.alert_system import AlertSystem
from src.calibration import CalibrationProfile
from src.config import BaselineConfig
from src.hud import draw_eye_contours, draw_hud, fit_frame_to_window
from src.localization import WINDOW_TITLE_VI
from src.monitoring_engine import (
    MonitoringEngine,
    make_eye_calibrator as _make_calibrator,
    make_head_pose_config as _make_head_pose_config,
    make_hybrid_config as _make_hybrid_config,
    make_roi_config as _make_roi_config,
    make_svm_config as _make_svm_config,
)
from src.session_logger import SessionLogger, close_runtime_logger, setup_runtime_logger
from src.svm_eye_classifier import RealTimeSVMEyeClassifier
from src.video_source import VideoSource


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
    """Run the driver monitoring pipeline in EAR, SVM, Hybrid, or comparison mode."""
    cfg = config if config is not None else BaselineConfig()
    cfg.validate()

    active_mode = (mode if mode is not None else cfg.detection_mode).strip().lower()
    if active_mode not in ("ear", "svm", "hybrid"):
        raise ValueError(
            f"Unsupported mode={active_mode!r}; expected 'ear', 'svm', or 'hybrid'."
        )

    app_logger = setup_runtime_logger(cfg.log_dir if enable_log else None)
    app_logger.info(
        "Starting driver monitor (mode=%s, compare=%s, debug_roi=%s, source=%s, headless=%s)",
        active_mode,
        compare_mode,
        debug_roi,
        source,
        headless,
    )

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
    engine: MonitoringEngine | None = None
    session_logger: SessionLogger | None = None

    frame_times: deque[float] = deque(maxlen=30)
    fps = 0.0
    window_initialized = False
    is_fullscreen = False
    letterbox_canvas: np.ndarray | None = None
    letterbox_geom: tuple[int, int, int, int] | None = None

    def _record_timing(stage_name: str, ms: float) -> None:
        if stage_timings is not None:
            stage_timings.setdefault(stage_name, []).append(float(ms))

    try:
        engine = MonitoringEngine(
            config=cfg,
            mode=active_mode,
            compare_mode=compare_mode,
            run_calibration=run_calibration,
            svm_classifier=svm_classifier,
        )
        if engine.active_svm is not None:
            app_logger.info(
                "Loaded frozen SVM bundle once: model_id=%s sha256=%s",
                engine.active_svm.model_id,
                engine.active_svm.model_sha256[:16],
            )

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

        extra_meta = engine.build_session_extra_meta()
        extra_meta["debug_roi"] = bool(debug_roi)
        if session_logger is not None:
            session_logger.write_metadata(str(source), cfg.to_dict(), None, extra_meta=extra_meta)

        while True:
            if max_frames is not None and engine.frames_processed >= max_frames:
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

            res = engine.process_frame(
                frame,
                timestamp_sec=packet.timestamp_sec,
                timestamp_ms=packet.timestamp_ms,
                extract_contours=(show_contours and not headless),
                extract_roi_when_ear=(debug_roi and not headless),
            )
            for k, v in res.stage_ms.items():
                _record_timing(k, v)

            if res.calibration_just_finished and res.calibration_profile is not None:
                app_logger.info("Calibration complete: %s", res.calibration_profile.status_message)
                if session_logger is not None:
                    session_logger.write_metadata(
                        str(source),
                        cfg.to_dict(),
                        res.calibration_profile,
                        extra_meta=extra_meta,
                    )

            if res.arbitrated_alert.audio_level > 0:
                alerter.trigger(res.arbitrated_alert.audio_level)
            else:
                alerter.clear()

            if session_logger is not None:
                session_logger.log_snapshot(
                    res.snapshot,
                    packet.timestamp_ms,
                    fps,
                    frame_index=engine.frames_processed,
                    head_orientation=res.head_snapshot.head_orientation,
                    head_cal_status=res.head_snapshot.calibration_status,
                    alert_source=res.arbitrated_alert.active_source,
                    head_distraction_episodes=res.head_snapshot.distraction_episode_count,
                )

            t_hud0 = time.perf_counter()
            if not headless:
                if not window_initialized:
                    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
                    cv2.resizeWindow(WINDOW_NAME, w, h)
                    window_initialized = True

                display = frame.copy()
                if show_contours:
                    draw_eye_contours(display, res.left_contour, res.right_contour, res.snapshot.eye_state)
                if video.is_live and cfg.mirror_webcam:
                    display = cv2.flip(display, 1)

                cal_prof = res.calibration_profile
                draw_hud(
                    display,
                    res.snapshot,
                    fps=fps,
                    mar_threshold=cfg.mar_threshold_experimental,
                    calibration_progress=res.calibration_progress,
                    calibrated=bool(cal_prof and cal_prof.calibrated),
                    calibration_status=(
                        (
                            "OK"
                            if cal_prof.calibrated
                            else ("UNRELIABLE" if cal_prof.unreliable else "INSUFFICIENT")
                        )
                        if cal_prof is not None
                        else None
                    ),
                    calibration_info=res.calibration_info,
                    compare_mode=compare_mode,
                    debug_roi=debug_roi,
                    dual_roi=res.dual_roi,
                    svm_output=res.svm_output,
                    head_pose_snapshot=res.head_snapshot,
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
                                letterbox_canvas = np.empty(
                                    (int(win_h), int(win_w), 3), dtype=display.dtype
                                )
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
                    engine.reset_counters()
                    alerter.clear()
                    app_logger.info("Runtime counters reset by user.")
                elif key in (ord("c"), ord("C")):
                    engine.request_recalibration()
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

        cal_prof_final = engine.finalize_if_calibrating()
        if session_logger is not None and cal_prof_final is not None:
            session_logger.write_metadata(
                str(source), cfg.to_dict(), cal_prof_final, extra_meta=extra_meta
            )

        last_snap = engine.last_snapshot
        return RunSummary(
            frames_processed=engine.frames_processed,
            faces_detected=engine.faces_detected,
            blink_count=last_snap.blink_count if last_snap is not None else 0,
            prolonged_closure_events=engine.prolonged_events,
            drowsiness_warning_events=engine.warning_events,
            avg_fps=round(fps, 2),
            log_path=session_logger.get_path() if session_logger is not None else None,
            calibration=cal_prof_final,
            audio_backend=alerter.backend_name,
            episode_count=last_snap.episode_count if last_snap is not None else 0,
            active_mode=active_mode,
            compare_mode=bool(compare_mode),
            svm_model_loaded=engine.active_svm is not None,
            svm_model_sha256=engine.active_svm.model_sha256 if engine.active_svm is not None else "",
            svm_frames_classified=engine.svm_frames_classified,
            svm_unknown_frames=engine.svm_unknown_frames,
            head_distraction_episodes=engine.head_analyzer._episode_count,
        )
    except Exception:
        app_logger.exception(
            "Unhandled runtime error in baseline monitor (frames=%d).",
            engine.frames_processed if engine is not None else 0,
        )
        raise
    finally:
        # Drain every resource even if a CSV flush or backend shutdown raises.
        with ExitStack() as cleanup:
            cleanup.callback(close_runtime_logger, app_logger)
            if video is not None:
                cleanup.callback(video.release)
            if engine is not None:
                cleanup.callback(engine.close)
            if session_logger is not None:
                cleanup.callback(session_logger.close)
            cleanup.callback(alerter.close)
            if not headless:
                try:
                    cv2.destroyAllWindows()
                except cv2.error as exc:
                    app_logger.warning("cv2.destroyAllWindows failed: %s", exc)
            app_logger.info(
                "Closing baseline monitor (frames=%d).",
                engine.frames_processed if engine is not None else 0,
            )
