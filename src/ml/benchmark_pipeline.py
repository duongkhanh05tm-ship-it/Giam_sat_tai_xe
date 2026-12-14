"""End-to-end pipeline performance benchmark comparing EAR, SVM, and Comparison modes (DMS-ML-03).

Measures (Section 12):
- capture_ms, mediapipe_ms, roi_extract_ms, eye_preprocess_ms, hog_extract_ms,
  svm_predict_ms, temporal_ms, hud_ms (offscreen rendering), end_to_end_ms, FPS, Peak RSS.
- Compares:
    1) mode='ear' (baseline; SVM model NOT loaded)
    2) mode='svm' (frozen HOG + LinearSVC)
    3) mode='ear', compare_mode=True (EAR + shadow SVM on same frame)
- Also verifies numerical parity and latency between batched 2-eye SVM vs sequential 1-eye SVM.
- Strictly distinguishes:
    * video_public_face_benchmark (skimage.data.astronaut() synthetic video with real face detections)
    * headless_webcam_benchmark   (live webcam 0; explicitly reports actual faces_detected count)
    * manual_seated_webcam_face   (explicitly marked NOT RUN unless executed interactively by Owner)
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import sys
import tempfile
import time
from typing import Any

import cv2
import numpy as np
import psutil
from skimage import data as skdata

from src.alert_system import AlertSystem
from src.config import BaselineConfig
from src.eye_roi import EyeROIConfig, extract_dual_eye_rois
from src.face_landmarker import MediaPipeFaceLandmarker
from src.hud import draw_eye_contours, draw_hud
from src.pipeline import run_baseline_monitor
from src.svm_eye_classifier import RealTimeSVMEyeClassifier, SVMEyeClassifierConfig
from src.unicode_text import UnicodeTextRenderer


def _rss_mb() -> float:
    return round(psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0), 2)


def _peak_rss_mb() -> float:
    """Return true OS-tracked peak RSS (peak_wset on Windows; fallback to current rss)."""
    mi = psutil.Process(os.getpid()).memory_info()
    peak_bytes = getattr(mi, "peak_wset", mi.rss)
    return round(peak_bytes / (1024.0 * 1024.0), 2)


def _stats_ms(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"count": 0, "mean_ms": None, "median_ms": None, "p95_ms": None}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(arr.size),
        "mean_ms": round(float(np.mean(arr)), 4),
        "median_ms": round(float(np.median(arr)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
    }


def _create_public_face_video(path: Path, num_frames: int = 60, fps: float = 30.0) -> Path:
    """Create a temporary video from public-domain skimage.data.astronaut() for real-face benchmarking."""
    face_bgr = cv2.cvtColor(skdata.astronaut(), cv2.COLOR_RGB2BGR)
    h, w = face_bgr.shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to create benchmark video at {path}")
    try:
        for i in range(num_frames):
            # Subtle 1px horizontal jitter to avoid trivial identical frames
            shift = (i % 3) - 1
            mat = np.float32([[1, 0, shift], [0, 1, 0]])
            shifted = cv2.warpAffine(face_bgr, mat, (w, h), borderMode=cv2.BORDER_REPLICATE)
            writer.write(shifted)
    finally:
        writer.release()
    return path


def _measure_offscreen_hud_ms(
    face_bgr: np.ndarray,
    mode: str,
    compare_mode: bool,
    debug_roi: bool,
    num_iters: int = 50,
) -> dict[str, Any]:
    """Measure pure offscreen HUD rendering cost (no cv2.imshow GUI waitKey overhead)."""
    from src.temporal_detector import DriverStateSnapshot

    snap = DriverStateSnapshot(
        timestamp_sec=1.5,
        dt_sec=0.033,
        tracking_status="TRACKING_OK",
        eye_state="OPEN",
        drowsiness_state="NORMAL",
        head_state="EXPERIMENTAL_DISABLED",
        alert_level=0,
        ear_left=0.30,
        ear_right=0.29,
        ear_avg=0.295,
        ear_threshold=0.23,
        mar=0.18,
        rel_pitch_deg=1.0,
        rel_yaw_deg=-2.0,
        rel_roll_deg=0.5,
        observed_closed_sec=0.0,
        closure_evidence_sec=0.0,
        head_deviation_sec=0.0,
        tracking_lost_sec=0.0,
        blink_count=2,
        active_mode=mode,
        ear_eye_state="OPEN",
        svm_left_label="OPEN" if (mode == "svm" or compare_mode) else "",
        svm_right_label="OPEN" if (mode == "svm" or compare_mode) else "",
        svm_left_margin=-0.62 if (mode == "svm" or compare_mode) else None,
        svm_right_margin=-0.58 if (mode == "svm" or compare_mode) else None,
        svm_agg_label="OPEN" if (mode == "svm" or compare_mode) else "",
        svm_agg_margin=-0.60 if (mode == "svm" or compare_mode) else None,
        roi_quality_left="OK",
        roi_quality_right="OK",
    )

    dual_roi = None
    if debug_roi:
        cfg = BaselineConfig()
        with MediaPipeFaceLandmarker(cfg) as lm:
            obs = lm.detect_video_frame(face_bgr, 100)
            if obs.has_face and obs.landmarks is not None:
                dual_roi = extract_dual_eye_rois(face_bgr, obs.landmarks, EyeROIConfig())

    times_ms: list[float] = []
    for _ in range(num_iters):
        canvas = face_bgr.copy()
        t0 = time.perf_counter()
        draw_eye_contours(canvas, None, None, snap.eye_state)
        draw_hud(
            canvas,
            snap,
            fps=30.0,
            mar_threshold=0.65,
            compare_mode=compare_mode,
            debug_roi=debug_roi,
            dual_roi=dual_roi,
        )
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    return _stats_ms(times_ms)


def _measure_unicode_text_ms(face_bgr: np.ndarray, num_iters: int = 100) -> dict[str, Any]:
    """Measure steady-state cached Unicode Vietnamese text draw latency."""
    tr = UnicodeTextRenderer()
    canvas = face_bgr.copy()
    samples = [
        "L3: Cảnh báo khẩn cấp",
        "Đang theo dõi • Chế độ nhận diện: EAR (So sánh +SVM)",
        "Thời gian nhắm mắt",
        "Kết quả SVM: Mắt mở",
    ]
    # Warm cache once
    for s in samples:
        tr.draw_text(canvas, s, 10, 10, size=13, bold=True)
    times_ms: list[float] = []
    for i in range(num_iters):
        t0 = time.perf_counter()
        tr.draw_text(canvas, samples[i % len(samples)], 10, 10, size=13, bold=True)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    stats = _stats_ms(times_ms)
    stats["has_truetype_unicode_font"] = tr.has_truetype_unicode_font
    stats["cache_hits"] = tr.cache_hits
    stats["cache_misses"] = tr.cache_misses
    tr.clear_cache()
    return stats


def _measure_audio_control_latency_ms(num_iters: int = 40) -> dict[str, Any]:
    """Measure non-blocking trigger() and clear() call latency plus backend stop request latency."""

    class _NoopSD:
        def query_devices(self):
            return [{"name": "BenchmarkMockAudio"}]

        def play(self, wave, samplerate=44100, blocking=False):
            return None

        def stop(self):
            return None

    t_val = [0.0]
    trig_ms: list[float] = []
    clear_ms: list[float] = []
    stop_ms: list[float] = []

    orig_sd = sys.modules.get("sounddevice")
    sys.modules["sounddevice"] = _NoopSD()  # type: ignore[assignment]
    try:
        alerter = AlertSystem(enable_audio=True, config=BaselineConfig(), clock=lambda: t_val[0])
        try:
            for i in range(num_iters):
                t_val[0] = float(i) * 5.0
                t0 = time.perf_counter()
                alerter.trigger((i % 3) + 1)
                trig_ms.append((time.perf_counter() - t0) * 1000.0)
                alerter.flush_pending_audio(timeout_sec=0.2)

                c0 = time.perf_counter()
                alerter.clear()
                clear_ms.append((time.perf_counter() - c0) * 1000.0)
                stop_ms.append(alerter.last_backend_stop_ms)
            workers = alerter.workers_created
            cache_entries = len(alerter._tones)
        finally:
            alerter.close()
    finally:
        if orig_sd is not None:
            sys.modules["sounddevice"] = orig_sd
        else:
            sys.modules.pop("sounddevice", None)

    return {
        "evidence_status": "MEASURED (mocked sounddevice backend for call-path latency)",
        "trigger_call_ms": _stats_ms(trig_ms),
        "clear_call_ms": _stats_ms(clear_ms),
        "backend_stop_request_ms": _stats_ms(stop_ms),
        "workers_created": workers,
        "cached_waveforms": cache_entries,
        "actual_audible_stop_latency": "NOT_VERIFIED (requires acoustic microphone/loopback capture on physical speakers)",
    }


def _benchmark_batch_vs_single_parity(face_bgr: np.ndarray, iters: int = 100) -> dict[str, Any]:
    """Verify exact numerical parity and latency of batched 2-eye vs sequential 1-eye SVM."""
    cfg = BaselineConfig()
    with MediaPipeFaceLandmarker(cfg) as lm:
        obs = lm.detect_video_frame(face_bgr, 100)
        if not obs.has_face or obs.landmarks is None:
            return {"status": "NO_FACE_DETECTED"}
        dual_roi = extract_dual_eye_rois(face_bgr, obs.landmarks, EyeROIConfig())

    clf_batch = RealTimeSVMEyeClassifier(SVMEyeClassifierConfig(batch_two_eyes=True))
    clf_seq = RealTimeSVMEyeClassifier(SVMEyeClassifierConfig(batch_two_eyes=False))

    # Warm-up & parity check
    out_b = clf_batch.predict_from_rois(dual_roi)
    out_s = clf_seq.predict_from_rois(dual_roi)
    left_diff = abs((out_b.left.decision_margin or 0.0) - (out_s.left.decision_margin or 0.0))
    right_diff = abs((out_b.right.decision_margin or 0.0) - (out_s.right.decision_margin or 0.0))
    parity_exact = (
        out_b.left.label == out_s.left.label
        and out_b.right.label == out_s.right.label
        and out_b.aggregate_label == out_s.aggregate_label
        and left_diff < 1e-10
        and right_diff < 1e-10
    )

    batch_svm_ms: list[float] = []
    seq_svm_ms: list[float] = []
    batch_total_ms: list[float] = []
    seq_total_ms: list[float] = []
    for _ in range(iters):
        ob = clf_batch.predict_from_rois(dual_roi)
        os_ = clf_seq.predict_from_rois(dual_roi)
        batch_svm_ms.append(ob.svm_ms)
        seq_svm_ms.append(os_.svm_ms)
        batch_total_ms.append(ob.total_inference_ms)
        seq_total_ms.append(os_.total_inference_ms)

    return {
        "parity_exact": parity_exact,
        "max_margin_abs_diff": max(left_diff, right_diff),
        "sample_prediction": {
            "left_label": out_b.left.label,
            "left_margin": round(out_b.left.decision_margin, 6) if out_b.left.decision_margin is not None else None,
            "right_label": out_b.right.label,
            "right_margin": round(out_b.right.decision_margin, 6) if out_b.right.decision_margin is not None else None,
            "aggregate_label": out_b.aggregate_label,
            "aggregation_reason": out_b.aggregation_reason,
        },
        "batched_two_eye_svm_only": _stats_ms(batch_svm_ms),
        "sequential_two_eye_svm_only": _stats_ms(seq_svm_ms),
        "batched_two_eye_total_infer": _stats_ms(batch_total_ms),
        "sequential_two_eye_total_infer": _stats_ms(seq_total_ms),
    }


def _run_mode_benchmark(
    source: str | int,
    mode: str,
    compare_mode: bool,
    max_frames: int,
    hud_stats: dict[str, Any],
) -> dict[str, Any]:
    cfg = BaselineConfig(enable_audio=False)
    timings: dict[str, list[float]] = {}
    rss_before = _rss_mb()
    t0 = time.perf_counter()
    summary = run_baseline_monitor(
        source=source,
        config=cfg,
        run_calibration=False,
        enable_log=False,
        headless=True,
        max_frames=max_frames,
        mode=mode,
        compare_mode=compare_mode,
        stage_timings=timings,
    )
    elapsed_sec = time.perf_counter() - t0
    rss_after = _rss_mb()

    # Drop first 3 warm-up frames from latency percentiles when enough frames exist
    def _drop_warm(vals: list[float]) -> list[float]:
        return vals[3:] if len(vals) > 8 else vals

    e2e_vals = _drop_warm(timings.get("end_to_end_ms", []))
    e2e_stats = _stats_ms(e2e_vals)
    # Effective throughput based on wall time of steady-state frames
    eff_fps = round(summary.frames_processed / max(elapsed_sec, 1e-6), 2)

    return {
        "mode": mode,
        "compare_mode": compare_mode,
        "frames_processed": summary.frames_processed,
        "faces_detected": summary.faces_detected,
        "svm_model_loaded": summary.svm_model_loaded,
        "svm_frames_classified": summary.svm_frames_classified,
        "svm_unknown_frames": summary.svm_unknown_frames,
        "wall_elapsed_sec": round(elapsed_sec, 3),
        "effective_fps_headless": eff_fps,
        "reported_avg_fps": summary.avg_fps,
        "rss_before_mb": rss_before,
        "rss_after_mb": rss_after,
        "stages": {
            "capture": _stats_ms(_drop_warm(timings.get("capture_ms", []))),
            "mediapipe": _stats_ms(_drop_warm(timings.get("mediapipe_ms", []))),
            "roi_extract": _stats_ms(_drop_warm(timings.get("roi_extract_ms", []))),
            "eye_preprocess": _stats_ms(_drop_warm(timings.get("eye_preprocess_ms", []))),
            "hog_extract": _stats_ms(_drop_warm(timings.get("hog_extract_ms", []))),
            "svm_predict": _stats_ms(_drop_warm(timings.get("svm_predict_ms", []))),
            "temporal": _stats_ms(_drop_warm(timings.get("temporal_ms", []))),
            "hud_offscreen_measured_separately": hud_stats,
            "end_to_end_headless": e2e_stats,
        },
    }


def run_all_benchmarks(
    output_path: str | Path = "artifacts/ml/runtime_benchmark.json",
    video_frames: int = 60,
    webcam_frames: int = 20,
    run_webcam: bool = True,
) -> dict[str, Any]:
    face_bgr = cv2.cvtColor(skdata.astronaut(), cv2.COLOR_RGB2BGR)
    hud_ear = _measure_offscreen_hud_ms(face_bgr, "ear", False, False)
    hud_svm = _measure_offscreen_hud_ms(face_bgr, "svm", False, False)
    hud_cmp = _measure_offscreen_hud_ms(face_bgr, "ear", True, True)
    unicode_stats = _measure_unicode_text_ms(face_bgr, num_iters=100)
    audio_stats = _measure_audio_control_latency_ms(num_iters=40)

    batch_parity = _benchmark_batch_vs_single_parity(face_bgr, iters=100)

    video_results: dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as tmp:
        vid_path = _create_public_face_video(Path(tmp) / "astronaut_face.avi", num_frames=video_frames)
        video_results["ear_baseline"] = _run_mode_benchmark(str(vid_path), "ear", False, video_frames, hud_ear)
        video_results["svm_mode"] = _run_mode_benchmark(str(vid_path), "svm", False, video_frames, hud_svm)
        video_results["compare_ear_plus_svm"] = _run_mode_benchmark(str(vid_path), "ear", True, video_frames, hud_cmp)

    webcam_results: dict[str, Any] = {"status": "SKIPPED"}
    if run_webcam:
        try:
            wb_ear = _run_mode_benchmark(0, "ear", False, webcam_frames, hud_ear)
            wb_svm = _run_mode_benchmark(0, "svm", False, webcam_frames, hud_svm)
            wb_cmp = _run_mode_benchmark(0, "ear", True, webcam_frames, hud_cmp)
            any_face = (wb_ear["faces_detected"] + wb_svm["faces_detected"] + wb_cmp["faces_detected"]) > 0
            webcam_results = {
                "status": "WEBCAM_WITH_FACE" if any_face else "WEBCAM_NO_FACE_DETECTED",
                "classification_note": (
                    "Face detected on live webcam."
                    if any_face
                    else "Live webcam opened cleanly, but 0 faces were detected during automated headless run; "
                    "MUST NOT be reported as a real-face webcam benchmark."
                ),
                "ear_baseline": wb_ear,
                "svm_mode": wb_svm,
                "compare_ear_plus_svm": wb_cmp,
            }
        except Exception as exc:
            webcam_results = {"status": "UNAVAILABLE", "error": str(exc)}

    report: dict[str, Any] = {
        "benchmarked_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "environment": {
            "os": platform.platform(),
            "cpu": platform.processor(),
            "physical_cores": psutil.cpu_count(logical=False),
            "logical_cores": psutil.cpu_count(logical=True),
            "python": platform.python_version(),
            "rss_mb_end": _rss_mb(),
            "peak_rss_mb_os_peak_wset": _peak_rss_mb(),
        },
        "unicode_text_rendering": unicode_stats,
        "audio_control_latency": audio_stats,
        "batch_two_eye_parity_and_speed": batch_parity,
        "video_public_face_benchmark": {
            "source_description": "Temporary 512x512 AVI generated from public-domain skimage.data.astronaut() (real face detected every frame)",
            "results": video_results,
        },
        "headless_live_webcam_benchmark": webcam_results,
        "manual_webcam_with_real_face": {
            "status": "NOT RUN",
            "note": "Requires Owner seated safely at desk in front of webcam with GUI window active.",
        },
    }

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark EAR vs SVM vs Comparison pipeline latency.")
    parser.add_argument("--out", default="artifacts/ml/runtime_benchmark.json")
    parser.add_argument("--video-frames", type=int, default=60)
    parser.add_argument("--webcam-frames", type=int, default=20)
    parser.add_argument("--skip-webcam", action="store_true")
    args = parser.parse_args()

    try:
        rep = run_all_benchmarks(
            output_path=args.out,
            video_frames=args.video_frames,
            webcam_frames=args.webcam_frames,
            run_webcam=not args.skip_webcam,
        )
        vr = rep["video_public_face_benchmark"]["results"]
        for k, v in vr.items():
            e2e = v["stages"]["end_to_end_headless"]
            print(
                f"[video:{k:20s}] faces={v['faces_detected']}/{v['frames_processed']} | "
                f"e2e med={e2e['median_ms']}ms p95={e2e['p95_ms']}ms | "
                f"FPS={v['effective_fps_headless']} | RSS={v['rss_after_mb']}MB"
            )
        print(f"Batch 2-eye parity exact: {rep['batch_two_eye_parity_and_speed'].get('parity_exact')}")
        print(f"Webcam status: {rep['headless_live_webcam_benchmark'].get('status')}")
        return 0
    except Exception as exc:
        print(f"[ERROR] Benchmark failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
