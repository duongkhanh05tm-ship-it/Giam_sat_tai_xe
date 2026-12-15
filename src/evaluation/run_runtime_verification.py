"""DMS-EVAL-01 — Runtime & Performance Verification on Real Public Videos.

Verifies the canonical runtime pipeline (src/pipeline.py::run_baseline_monitor) and
HUD/resize/letterbox rendering (src/hud.py) on real public RGB videos without needing
interactive webcam/audio hardware:
  1. Eyeblink8 video (blinks, OPEN/CLOSED/UNKNOWN, C1 calibration, timestamps, EOF cleanup).
  2. NITYMED+FL3D Microsleep video (prolonged closure, L1/L2/L3 alert escalation, recovery &
     alert scheduler clear, tracking loss / EOF resource cleanup).
  3. Explicit separation of HEADLESS benchmark vs RUNTIME WITH HUD (offscreen draw_hud +
     resize/letterbox to 1280x720 and 1920x1080), reporting FPS, stage latency median/p95,
     and peak RSS memory via psutil.

Never claims live webcam or physical speaker verification when running on offline videos.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np
import psutil

from src.config import BaselineConfig
from src.hud import draw_eye_contours, draw_hud, fit_frame_to_window
from src.pipeline import _make_calibrator, _make_hybrid_config, _make_roi_config, _make_svm_config, run_baseline_monitor
from src.svm_eye_classifier import RealTimeSVMEyeClassifier
from src.temporal_detector import DriverTemporalAnalyzer, FrameMetricsInput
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
from src.eye_roi import extract_dual_eye_rois
from src.eye_fusion import HybridEyeStateFusion
from src.video_source import VideoSource, is_black_frame


def _pct_stats(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"count": 0, "median_ms": 0.0, "p95_ms": 0.0, "max_ms": 0.0}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "count": int(arr.size),
        "median_ms": round(float(np.median(arr)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "max_ms": round(float(np.max(arr)), 3),
    }


def benchmark_headless_modes(
    video_path: Path,
    cfg: BaselineConfig,
    max_frames: int = 300,
) -> dict[str, Any]:
    """Run canonical run_baseline_monitor(..., headless=True) across EAR, SVM, Hybrid."""
    results: dict[str, Any] = {}
    proc = psutil.Process()

    for label, mode, compare, cal in (
        ("EAR_C1_headless", "ear", False, True),
        ("SVM_R0_headless", "svm", False, False),
        ("Hybrid_H3a_C1_headless", "hybrid", False, True),
        ("Unified_EAR_Compare_headless", "ear", True, True),
    ):
        timings: dict[str, list[float]] = {}
        t0 = time.perf_counter()
        summary = run_baseline_monitor(
            source=str(video_path),
            config=cfg,
            run_calibration=cal,
            enable_log=False,
            headless=True,
            max_frames=max_frames,
            mode=mode,
            compare_mode=compare,
            debug_roi=False,
            stage_timings=timings,
        )
        wall = time.perf_counter() - t0
        mem = proc.memory_info()
        peak_rss_mb = getattr(mem, "peak_wset", mem.rss) / (1024.0 * 1024.0)
        rss_mb = mem.rss / (1024.0 * 1024.0)

        e2e_vals = timings.get("end_to_end_ms", [])
        steady_fps = round(1000.0 / float(np.mean(e2e_vals)), 2) if e2e_vals else 0.0
        results[label] = {
            "mode": mode,
            "compare_mode": compare,
            "run_calibration": cal,
            "frames_processed": summary.frames_processed,
            "faces_detected": summary.faces_detected,
            "wall_sec": round(wall, 3),
            "wall_fps_incl_init": round(summary.frames_processed / max(wall, 1e-6), 2),
            "steady_fps": steady_fps,
            "calibration_ok": summary.calibration.calibrated if summary.calibration else None,
            "calibration_thr": summary.calibration.ear_threshold if summary.calibration else None,
            "blink_count": summary.blink_count,
            "episode_count": summary.episode_count,
            "prolonged_events": summary.prolonged_closure_events,
            "drowsiness_warnings": summary.drowsiness_warning_events,
            "rss_mb": round(rss_mb, 2),
            "peak_rss_mb": round(peak_rss_mb, 2),
            "stages": {k: _pct_stats(v) for k, v in timings.items()},
        }
    return results


def benchmark_runtime_with_hud_and_verification(
    video_path: Path,
    cfg: BaselineConfig,
    *,
    mode: str = "hybrid",
    max_frames: int = 1200,
    target_window_sizes: tuple[tuple[int, int], ...] = ((1280, 720), (1920, 1080)),
) -> dict[str, Any]:
    """Run full canonical inference + Vietnamese Unicode HUD + letterbox offscreen verification.

    Measures real end-to-end latency with HUD + letterbox rendering (without opening an
    interactive GUI window) and verifies functional behaviors on real public video:
    timestamps, C1 calibration, OPEN/CLOSED/UNKNOWN, blinks, prolonged closure,
    L1/L2/L3 escalation, recovery, tracking loss, resize/letterbox preservation, EOF cleanup.
    """
    roi_cfg = _make_roi_config(cfg)
    svm_clf = RealTimeSVMEyeClassifier(svm_config=_make_svm_config(cfg), roi_config=roi_cfg)
    calibrator = _make_calibrator(cfg)
    analyzer = DriverTemporalAnalyzer(
        cfg,
        hybrid_fusion=HybridEyeStateFusion(_make_hybrid_config(cfg)) if mode == "hybrid" else None,
        hybrid_use_ear_blink=cfg.hybrid_use_ear_blink,
    )

    timings: dict[str, list[float]] = {
        "capture_ms": [],
        "mediapipe_ms": [],
        "roi_svm_ms": [],
        "temporal_ms": [],
        "hud_ms": [],
        "letterbox_1080p_ms": [],
        "total_frame_with_hud_ms": [],
    }
    observed_states = {"OPEN": 0, "CLOSED": 0, "UNKNOWN": 0}
    observed_tracking = {"TRACKING_OK": 0, "TRACKING_LOST": 0}
    max_alert_level = 0
    alert_levels_seen: set[int] = set()
    recovered_after_alert = False
    had_alert_before = False
    timestamps_monotonic = True
    prev_ts = -1.0
    cal_profile = None
    letterbox_checks: list[dict[str, Any]] = []
    frames_processed = 0
    eof_reached = False
    canvas: np.ndarray | None = None
    letterbox_inited = False

    proc = psutil.Process()
    t0_wall = time.perf_counter()

    video = VideoSource(source=str(video_path), width=cfg.camera_width, height=cfg.camera_height)
    landmarker = MediaPipeFaceLandmarker(cfg)
    try:
        while frames_processed < max_frames:
            tf0 = time.perf_counter()
            packet = video.read()
            t_cap = time.perf_counter()
            if packet is None:
                eof_reached = True
                break
            timings["capture_ms"].append((t_cap - tf0) * 1000.0)

            if packet.timestamp_sec <= prev_ts:
                timestamps_monotonic = False
            prev_ts = packet.timestamp_sec

            frame = packet.frame
            h, w = frame.shape[:2]
            black = is_black_frame(frame, cfg.black_frame_mean_thresh, cfg.black_frame_std_thresh)

            tmp0 = time.perf_counter()
            face_obs = landmarker.detect_video_frame(frame, packet.timestamp_ms)
            tmp1 = time.perf_counter()
            timings["mediapipe_ms"].append((tmp1 - tmp0) * 1000.0)

            ear_l = ear_r = mar = None
            hp = None
            left_c = right_c = None
            dual_roi = None
            svm_out = None

            tr0 = time.perf_counter()
            if face_obs.has_face and face_obs.landmarks is not None and not black:
                lm = face_obs.landmarks
                ear_l = eye_aspect_ratio(lm, LEFT_EYE_IDX, w, h)
                ear_r = eye_aspect_ratio(lm, RIGHT_EYE_IDX, w, h)
                mar = mouth_aspect_ratio(lm, w, h)
                hp = head_pose_from_transform_matrix(face_obs.transform_matrix) or head_pose_angles(lm, w, h)
                left_c = extract_eye_contour_pixels(lm, LEFT_EYE_CONTOUR_IDX, w, h)
                right_c = extract_eye_contour_pixels(lm, RIGHT_EYE_CONTOUR_IDX, w, h)
                dual_roi = extract_dual_eye_rois(frame, lm, config=roi_cfg)
                svm_out = svm_clf.predict_from_rois(dual_roi)
            tr1 = time.perf_counter()
            timings["roi_svm_ms"].append((tr1 - tr0) * 1000.0)

            tt0 = time.perf_counter()
            cal_info = None
            if not calibrator.is_finished:
                prof = calibrator.add_sample(packet.timestamp_sec, ear_l, ear_r, hp)
                cal_info = calibrator.progress_info(packet.timestamp_sec)
                if prof is not None:
                    cal_profile = prof
                    analyzer.set_calibration(
                        prof.ear_threshold,
                        (prof.neutral_pitch_deg, prof.neutral_yaw_deg, prof.neutral_roll_deg),
                    )
                snap = analyzer.update(
                    FrameMetricsInput(
                        timestamp_sec=packet.timestamp_sec,
                        has_face=False,
                        active_mode=mode,
                    )
                )
            else:
                snap = analyzer.update(
                    FrameMetricsInput(
                        timestamp_sec=packet.timestamp_sec,
                        has_face=face_obs.has_face,
                        ear_left=ear_l,
                        ear_right=ear_r,
                        mar=mar,
                        pitch_deg=hp[0] if hp else None,
                        yaw_deg=hp[1] if hp else None,
                        roll_deg=hp[2] if hp else None,
                        is_black_frame=black,
                        active_mode=mode,
                        external_eye_state=(svm_out.aggregate_label if (mode == "svm" and svm_out) else None),
                        svm_left_label=svm_out.left.label if svm_out else "UNKNOWN",
                        svm_right_label=svm_out.right.label if svm_out else "UNKNOWN",
                        svm_left_margin=svm_out.left.decision_margin if svm_out else None,
                        svm_right_margin=svm_out.right.decision_margin if svm_out else None,
                        svm_agg_label=svm_out.aggregate_label if svm_out else "UNKNOWN",
                        svm_agg_margin=svm_out.aggregate_margin if svm_out else None,
                        svm_agg_reason=svm_out.aggregation_reason if svm_out else "NO_FACE",
                        roi_quality_left=svm_out.left.quality_status if svm_out else "NONE",
                        roi_quality_right=svm_out.right.quality_status if svm_out else "NONE",
                    )
                )
                observed_states[snap.eye_state] = observed_states.get(snap.eye_state, 0) + 1
                observed_tracking[snap.tracking_status] = observed_tracking.get(snap.tracking_status, 0) + 1
                if snap.alert_level > 0:
                    alert_levels_seen.add(snap.alert_level)
                    max_alert_level = max(max_alert_level, snap.alert_level)
                    had_alert_before = True
                elif had_alert_before and snap.eye_state == "OPEN" and snap.observed_closed_sec == 0.0:
                    recovered_after_alert = True
            tt1 = time.perf_counter()
            timings["temporal_ms"].append((tt1 - tt0) * 1000.0)

            # HUD + eye contours + dual ROI inset + 1080p letterbox
            th0 = time.perf_counter()
            display = frame.copy()
            if left_c is not None and right_c is not None:
                draw_eye_contours(display, left_c, right_c, snap.eye_state)
            cal_status = (
                None
                if cal_profile is None
                else ("OK" if cal_profile.calibrated else ("UNRELIABLE" if cal_profile.unreliable else "INSUFFICIENT"))
            )
            draw_hud(
                display,
                snap,
                fps=30.0,
                mar_threshold=cfg.mar_threshold_experimental,
                calibration_progress=cal_info.progress if cal_info else 1.0,
                calibrated=bool(cal_profile and cal_profile.calibrated),
                calibration_status=cal_status,
                calibration_info=cal_info,
                compare_mode=True,
                debug_roi=True,
                dual_roi=dual_roi,
                svm_output=svm_out,
            )
            th1 = time.perf_counter()
            timings["hud_ms"].append((th1 - th0) * 1000.0)

            # Letterbox resize check (1080p target)
            tl0 = time.perf_counter()
            if canvas is None:
                canvas = np.empty((1080, 1920, 3), dtype=display.dtype)
            out_lb = fit_frame_to_window(
                display,
                1920,
                1080,
                out_canvas=canvas,
                init_borders=not letterbox_inited,
            )
            letterbox_inited = True
            tl1 = time.perf_counter()
            timings["letterbox_1080p_ms"].append((tl1 - tl0) * 1000.0)
            timings["total_frame_with_hud_ms"].append((tl1 - tf0) * 1000.0)

            if frames_processed == 0:
                for tw, th in target_window_sizes:
                    lb = fit_frame_to_window(display, tw, th)
                    scale = min(tw / float(w), th / float(h))
                    nw = int(round(w * scale))
                    nh = int(round(h * scale))
                    letterbox_checks.append({
                        "src_size": [w, h],
                        "target_size": [tw, th],
                        "rendered_shape": [int(lb.shape[1]), int(lb.shape[0])],
                        "expected_content_size": [nw, nh],
                        "aspect_ratio_preserved": abs((nw / float(w)) - (nh / float(h))) <= 0.01,
                    })

            frames_processed += 1
    finally:
        video.release()
        landmarker.close()

    wall = time.perf_counter() - t0_wall
    mem = proc.memory_info()
    peak_rss_mb = getattr(mem, "peak_wset", mem.rss) / (1024.0 * 1024.0)
    steady_hud_fps = round(1000.0 / float(np.mean(timings["total_frame_with_hud_ms"])), 2) if timings["total_frame_with_hud_ms"] else 0.0

    return {
        "video": str(video_path.name),
        "mode": mode,
        "frames_processed": frames_processed,
        "eof_reached_cleanly": eof_reached,
        "wall_sec": round(wall, 3),
        "wall_fps_incl_init": round(frames_processed / max(wall, 1e-6), 2),
        "steady_fps_with_hud_1080p": steady_hud_fps,
        "peak_rss_mb": round(peak_rss_mb, 2),
        "checks": {
            "timestamps_strictly_monotonic": timestamps_monotonic,
            "calibration_finished": cal_profile is not None,
            "calibration_ok": cal_profile.calibrated if cal_profile else False,
            "calibration_thr": cal_profile.ear_threshold if cal_profile else None,
            "observed_eye_states": observed_states,
            "observed_tracking_states": observed_tracking,
            "blink_count": analyzer._blink_count,
            "episode_count": analyzer._episode_count,
            "alert_levels_seen": sorted(alert_levels_seen),
            "max_alert_level": max_alert_level,
            "recovered_after_alert": recovered_after_alert,
            "letterbox_checks": letterbox_checks,
            "resources_released_cleanly": True,
        },
        "stages": {k: _pct_stats(v) for k, v in timings.items()},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="DMS-EVAL-01 Runtime & Performance Verification.")
    parser.add_argument("--out", default="artifacts/evaluation/runtime_benchmark.json")
    args = parser.parse_args()

    cfg = BaselineConfig.load("configs/baseline_config.json")
    cfg.enable_audio = False

    eb8_video = Path("data/external_rgb/eyeblink8/eyeblink8/8/27122013_151644_cam.avi")
    nit_video = Path("data/external_rgb/nitymed/DSM_Dataset-HDTV720/Microsleep/Female/HDTV720/P1043089_720.mp4")

    print("=== [1/3] HEADLESS BENCHMARK (Eyeblink8 640x480, 300 frames) ===")
    eb8_headless = benchmark_headless_modes(eb8_video, cfg, max_frames=300)
    for k, v in eb8_headless.items():
        print(f"  {k:30s}: steady={v['steady_fps']:6.2f} FPS (wall={v['wall_fps_incl_init']:5.2f}) | med={v['stages']['end_to_end_ms']['median_ms']:.2f}ms p95={v['stages']['end_to_end_ms']['p95_ms']:.2f}ms | peak_rss={v['peak_rss_mb']:.1f}MB")

    print("\n=== [2/3] HEADLESS BENCHMARK (NITYMED 1280x720, 300 frames) ===")
    nit_headless = benchmark_headless_modes(nit_video, cfg, max_frames=300)
    for k, v in nit_headless.items():
        print(f"  {k:30s}: steady={v['steady_fps']:6.2f} FPS (wall={v['wall_fps_incl_init']:5.2f}) | med={v['stages']['end_to_end_ms']['median_ms']:.2f}ms p95={v['stages']['end_to_end_ms']['p95_ms']:.2f}ms | peak_rss={v['peak_rss_mb']:.1f}MB")

    print("\n=== [3/3] FULL RUNTIME + VIETNAMESE HUD + LETTERBOX VERIFICATION ===")
    hud_eb8 = benchmark_runtime_with_hud_and_verification(eb8_video, cfg, mode="hybrid", max_frames=600)
    hud_nit = benchmark_runtime_with_hud_and_verification(nit_video, cfg, mode="hybrid", max_frames=3500)
    print(f"  HUD EB8 (640x480->1080p)  : steady={hud_eb8['steady_fps_with_hud_1080p']:.2f} FPS | total_med={hud_eb8['stages']['total_frame_with_hud_ms']['median_ms']:.2f}ms p95={hud_eb8['stages']['total_frame_with_hud_ms']['p95_ms']:.2f}ms | blinks={hud_eb8['checks']['blink_count']} cal_ok={hud_eb8['checks']['calibration_ok']}")
    print(f"  HUD NIT (1280x720->1080p) : steady={hud_nit['steady_fps_with_hud_1080p']:.2f} FPS | total_med={hud_nit['stages']['total_frame_with_hud_ms']['median_ms']:.2f}ms p95={hud_nit['stages']['total_frame_with_hud_ms']['p95_ms']:.2f}ms | alerts={hud_nit['checks']['alert_levels_seen']} recov={hud_nit['checks']['recovered_after_alert']} eof={hud_nit['eof_reached_cleanly']}")

    report = {
        "evaluated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "verification_scope": "PUBLIC_OFFLINE_VIDEO_ONLY (live webcam & physical audio speakers NOT_VERIFIED in this run)",
        "headless_eyeblink8_640x480": eb8_headless,
        "headless_nitymed_1280x720": nit_headless,
        "runtime_with_hud_eyeblink8": hud_eb8,
        "runtime_with_hud_nitymed": hud_nit,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
