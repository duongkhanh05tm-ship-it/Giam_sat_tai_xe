"""One explicit, local camera startup measurement. Saves timings only, no media."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
import os
from time import perf_counter, sleep
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
from PySide6.QtWidgets import QApplication

from src.config import BaselineConfig, DEFAULT_CONFIG_PATH
from src.evaluation.profile_desktop import Timings
from src.monitoring_engine import MonitoringEngine
from src.ui.main_window import MainWindow
from src.ui.preferences import UIPreferences
from src.ui.widgets import VideoCanvasWidget
from src.video_source import VideoSource, is_black_frame


def measure(index: int, backend: str) -> dict:
    app = QApplication(["camera_startup"])
    config = BaselineConfig.load(DEFAULT_CONFIG_PATH)
    prefs = UIPreferences(default_camera_index=index, enable_audio=False, enable_logging=False)
    values = {"camera": index, "requested": backend, "qt": app.platformName(), "open_calls": 0}
    values["msmf_hw_transforms"] = os.environ.get("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS")
    timer = Timings()
    capture, read = cv2.VideoCapture, VideoSource.read
    paint = VideoCanvasWidget.paintEvent
    process = MonitoringEngine.process_frame

    def ms():
        return round((perf_counter() - start) * 1000, 2)

    def open_once(target, *args):
        values["open_calls"] += 1
        if values["open_calls"] != 1:
            raise RuntimeError("Unexpected second camera open")
        if backend != "default":
            args = (getattr(cv2, "CAP_" + backend),)
        values["open_start_ms"] = ms()
        device = capture(target, *args)
        values["capture_constructor_ms"] = round(ms() - values["open_start_ms"], 2)
        if device.isOpened():
            values["backend"] = device.getBackendName()
        return device

    def read_frame(source):
        packet = read(source)
        if packet is None:
            values.setdefault("first_failed_read_ms", ms())
            values["failed_reads"] = values.get("failed_reads", 0) + 1
        else:
            if "first_read_done_ms" not in values:
                values["resolution"] = list(reversed(packet.frame.shape[:2]))
            values.setdefault("first_read_done_ms", ms())
            if "first_nonblack_read_ms" not in values and not is_black_frame(packet.frame):
                values["first_nonblack_read_ms"] = ms()
        return packet

    def paint_frame(canvas, event):
        paint(canvas, event)
        if canvas._image is not None:
            values.setdefault("first_paint_ms", ms())
            if "first_inference_start_ms" not in values:
                values["preview_paints"] = values.get("preview_paints", 0) + 1

    def infer(engine, *args, **kwargs):
        values.setdefault("first_inference_start_ms", ms())
        result = process(engine, *args, **kwargs)
        values.setdefault("first_inference_done_ms", ms())
        if result.calibration_just_finished:
            values["calibration_ms"] = round(ms() - values["first_inference_start_ms"], 2)
            values["calibration_ok"] = result.calibration_profile.calibrated
        return result

    with ExitStack() as stack:
        for obj, key, fn in ((cv2, "VideoCapture", open_once), (VideoSource, "read", read_frame),
                             (VideoCanvasWidget, "paintEvent", paint_frame),
                             (MonitoringEngine, "process_frame", infer)):
            stack.enter_context(patch.object(obj, key, fn))
        timer.install(stack)
        win = MainWindow(config, prefs)
        # A timing run has no session history to load.
        win.history_view.reload_async = lambda: None
        results = []
        live = win.live_view
        live.session_completed.connect(results.append)
        win.show()
        app.processEvents()
        start = perf_counter()
        live.start_btn.click()
        try:
            while not results and "calibration_ms" not in values and ms() < 45000:
                app.processEvents()
                sleep(.002)
        finally:
            if not live.stop_monitoring(wait_ms=15000):
                raise TimeoutError("Camera did not stop")
            app.processEvents()
            win.close()
        for name in ("engine_init", "landmarker_init", "svm_init", "video_open", "video_read"):
            if timer.samples[name]:
                values[name + "_ms"] = round(timer.samples[name][0], 2)
        if "engine_init" in timer.first:
            values["engine_start_ms"] = round((timer.first["engine_init"] - start) * 1000, 2)
        if results:
            values["ended_reason"] = results[0].ended_reason
            if results[0].error_message:
                values["error"] = results[0].error_message
    return values


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, required=True)
    parser.add_argument("--backend", choices=["default", "DSHOW", "MSMF"], default="default")
    args = parser.parse_args()
    print(json.dumps(measure(args.camera, args.backend)))
