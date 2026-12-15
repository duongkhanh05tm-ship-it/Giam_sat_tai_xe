"""Measure desktop stages and post-cleanup resources separately from FPS tests.

Use --isolated for three additional fresh processes. Timings are inclusive,
so nested operations (for example SVM in process_frame) must not be added.
No webcam, personal session or network access.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import ExitStack
from functools import wraps
import gc
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter, sleep
from unittest.mock import patch

import numpy as np
import psutil
from PySide6.QtCore import QEvent
from PySide6.QtWidgets import QApplication

from src.config import BaselineConfig, DEFAULT_CONFIG_PATH
from src.evaluation.run_ui_benchmark import OUT_DIR, VID_720P
from src.face_landmarker import MediaPipeFaceLandmarker
from src.monitoring_engine import MonitoringEngine
from src.svm_eye_classifier import RealTimeSVMEyeClassifier
from src.ui import worker
from src.ui.main_window import MainWindow
from src.ui.preferences import UIPreferences
from src.ui.views_monitoring import LiveMonitoringView
from src.ui.widgets import VideoCanvasWidget
from src.video_source import VideoSource


class Timings:
    """Scoped instrumentation for one session. No timers in the production path."""

    def __init__(self):
        self.samples = defaultdict(list)
        self.first = {}

    def observe(self, stack, owner, name, stage):
        original = getattr(owner, name)

        @wraps(original)
        def measure(*args, **kwargs):
            key = stage
            if stage == "qimage" and args[0].shape[0] < 240:
                key = "roi_qimage"
            started = perf_counter()
            self.first.setdefault(key, started)
            result = original(*args, **kwargs)
            self.samples[key].append((perf_counter() - started) * 1000)
            return result

        stack.enter_context(patch.object(owner, name, measure))

    def install(self, stack):
        # In UI-01 the contour is drawn on the BGR copy, in UI-02 on the Qt canvas.
        if hasattr(worker, "draw_eye_contours"):
            self.observe(stack, worker, "draw_eye_contours", "overlay_draw")
        else:
            self.observe(stack, VideoCanvasWidget, "paint_contours", "overlay_draw")
        for cls, method, stage in (
            (MonitoringEngine, "__init__", "engine_init"),
            (MediaPipeFaceLandmarker, "__init__", "landmarker_init"),
            (RealTimeSVMEyeClassifier, "__init__", "svm_init"),
            (worker.AlertSystem, "__init__", "audio_init"),
            (VideoSource, "__init__", "video_open"),
            (VideoSource, "read", "video_read"),
            (MonitoringEngine, "process_frame", "engine_frame"),
            (MediaPipeFaceLandmarker, "detect_video_frame", "mediapipe"),
            (RealTimeSVMEyeClassifier, "predict_from_rois", "svm_with_hog"),
            (worker, "bgr_to_owned_qimage", "qimage"),
            (LiveMonitoringView, "render_packet", "ui_packet"),
            (worker.SessionHistoryLoader, "run", "history_load"),
            (worker.AlertSystem, "close", "audio_close"),
            (MonitoringEngine, "close", "engine_close"),
            (VideoSource, "release", "release"),
        ):
            self.observe(stack, cls, method, stage)


def drain(app, window, results):
    deadline = perf_counter() + 60
    while perf_counter() < deadline:
        app.processEvents()
        app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        if (results and not window.findChildren(worker.MonitoringWorker)
                and not window.findChildren(worker.SessionHistoryLoader)):
            return
        sleep(.002)
    raise TimeoutError("Session or history loader did not finish")


def measure_session(app, window, frames, technical, paint_samples):
    live = window.live_view
    live.set_technical_mode(technical)
    paint_samples.clear()
    results = []
    timer = Timings()

    def finished(summary):
        results.append(summary)
        timer.first["finished"] = perf_counter()

    with ExitStack() as stack:
        timer.install(stack)
        live.session_completed.connect(finished)
        stack.callback(live.session_completed.disconnect, finished)
        start = perf_counter()
        live.start_monitoring(source_override=str(VID_720P), max_frames=frames)
        drain(app, window, results)
        if not timer.samples["history_load"]:
            window.history_view.reload_async()
            drain(app, window, results)
    if len(results) != 1 or results[0].ended_reason != "EOF" or results[0].frames_processed != frames:
        raise RuntimeError(results)
    times = timer.samples
    if not paint_samples:
        raise AssertionError(
            f"No video canvas paint samples. Active={window.isActiveWindow()}, "
            f"visible={live.canvas.isVisible()}, minimized={window.isMinimized()}, "
            f"exposed={window.windowHandle().isExposed()}, packets={len(times['ui_packet'])}")
    times["canvas_paint_scale"] = list(paint_samples)
    if len(times["mediapipe"]) != frames or len(window.history_view.records) != 1:
        raise AssertionError("Incomplete inference or history load")
    times["first_packet"] = [(timer.first["ui_packet"] - start) * 1000]
    times["until_engine"] = [(timer.first["engine_init"] - start) * 1000]
    times["cleanup_to_ui"] = [(timer.first["finished"] - timer.first["audio_close"]) * 1000]
    del results, finished
    gc.collect()
    sleep(.15)
    app.processEvents()
    app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    if window.findChildren(worker.MonitoringWorker) or window.findChildren(worker.SessionHistoryLoader):
        raise RuntimeError("Unexpected worker after cleanup")
    return times


def profile(quick):
    Path("logs").mkdir(exist_ok=True)
    app = QApplication(["profile_desktop"])
    app.setQuitOnLastWindowClosed(False)
    process = psutil.Process()
    cfg = BaselineConfig.load(DEFAULT_CONFIG_PATH)
    prefs = UIPreferences(enable_audio=False, enable_logging=False, enable_head_distraction_warning=True)
    cycles = []
    stages = {}
    paint_samples = []
    paint = VideoCanvasWidget.paintEvent

    def paint_frame(widget, event):
        started = perf_counter()
        paint(widget, event)
        if widget._image is not None:
            paint_samples.append((perf_counter() - started) * 1000)

    # Install before constructing the widget. PySide caches virtual overrides.
    with (TemporaryDirectory(dir="logs") as folder,
          patch.object(VideoCanvasWidget, "paintEvent", paint_frame)):
        cfg.log_dir = folder
        # Fixed 1,200-row loader workload isolated from the user's logs.
        Path(folder, "session_profile.csv").write_text(
            "elapsed_sec,ear_avg,tracking_status,source_type\n"
            + "".join(f"{i / 4},0.3,TRACKING_OK,video\n" for i in range(1200)), encoding="utf8")
        window = MainWindow(config=cfg, prefs=prefs)
        window.resize(1366, 768)
        window.show()
        app.processEvents()
        try:
            for i in range(1 if quick else 22):
                if window.isMinimized():
                    window.showNormal()
                    app.processEvents()
                frames = 12 if quick or i >= 2 else 180
                times = measure_session(app, window, frames, i % 2 == 1, paint_samples)
                if not quick:
                    print(f"Cycle {i + 1}: {len(paint_samples)} canvas paints, "
                          f"{len(times['ui_packet'])} packets, {frames} inferred", flush=True)
                if i < 2 and not quick:
                    stages["technical" if i else "basic"] = {
                        name: [len(data), *(round(float(x), 4) for x in np.percentile(data, (50, 95)))]
                        for name, data in times.items() if data
                    }
                keys = ("first_packet", "until_engine", "engine_init", "landmarker_init", "svm_init",
                        "audio_init", "video_open",
                        "video_read", "engine_frame", "cleanup_to_ui", "history_load")
                cycles.append([i + 1, frames, *(round(times[k][0], 3) for k in keys),
                               process.num_handles(), process.num_threads(), round(process.memory_info().rss / 2**20, 2)])
        finally:
            if not window.close():
                raise RuntimeError("Could not close profile window")
    return dict(platform=app.platformName(), video=VID_720P.name, stage_columns=["n", "p50_ms", "p95_ms"],
                cycle_columns=["cycle", "frames", *keys, "handles", "threads", "rss_mib"], cycles=cycles,
                stages=stages)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", choices=("before", "after", "local"), default="local")
    parser.add_argument("--isolated", action="store_true")
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child:
        print(json.dumps(profile(True)["cycles"][0]))
        return
    cold = []
    if args.isolated:
        for _ in range(3):
            raw = subprocess.check_output(
                [sys.executable, "-m", "src.evaluation.profile_desktop", "--child"], timeout=100)
            cold.append(json.loads(raw))
    report = profile(False)
    report["independent_startups"] = cold
    output = OUT_DIR / "ui_02" / f"{args.label}_profile_{report['platform']}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(output)


if __name__ == "__main__":
    main()
