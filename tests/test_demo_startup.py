"""Desktop camera startup with a fake capture. No physical device access."""
import os
import threading
import time
import unittest
from unittest.mock import MagicMock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
from PySide6.QtWidgets import QApplication

from src.config import BaselineConfig
from src.ui.main_window import MainWindow
from src.ui.preferences import UIPreferences
from src.video_source import VideoSource
from tests.test_dms_ui_01 import _make_dummy_packet


class CameraStartup(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.logger = self.enterContext(patch("src.ui.worker.SessionLogger"))
        self.win = MainWindow(BaselineConfig(enable_audio=False), UIPreferences(enable_audio=False))
        self.win.history_view.reload_async = lambda: None
        self.win.show()
        self.live = self.win.live_view
        self.results = []
        self.live.session_completed.connect(self.results.append)
        self.capture = MagicMock()
        self.capture.get.return_value = 30
        self.capture.read.side_effect = self.read
        self.frames = 0
        self.model = MagicMock(frames_processed=0, faces_detected=0, last_snapshot=None,
                               calibration_profile=None)
        self.model.head_analyzer._episode_count = 0
        self.model.finalize_if_calibrating.return_value = None
        self.entered, self.resume = threading.Event(), threading.Event()
        self.addCleanup(self.win.close)
        self.addCleanup(self.cleanup_worker)

    def cleanup_worker(self):
        self.resume.set()
        self.live.stop_monitoring(wait_ms=4000)
        self.app.processEvents()

    def read(self):
        time.sleep(.01)
        self.frames += 1
        return True, np.full((60, 80, 3), self.frames % 255, dtype=np.uint8)

    def load(self, **kwargs):
        self.entered.set()
        if not self.resume.wait(4):
            raise TimeoutError("Test load barrier")
        return self.model

    def pump(self, condition):
        deadline = time.monotonic() + 2
        while not condition() and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(.005)
        self.assertTrue(condition())

    def test_preview_moves_before_model_ready_and_stop_releases_camera(self):
        def intermittent():
            if self.frames == 1:
                self.frames += 1
                return False, None
            return self.read()

        self.capture.read.side_effect = intermittent
        with (patch("cv2.VideoCapture", return_value=self.capture) as opening,
              patch("src.ui.worker.MonitoringEngine", side_effect=self.load) as load,
              patch("src.ui.worker.AlertSystem") as alerts):
            self.live.start_btn.click()
            self.assertEqual(self.live.session_status[0], "OPENING")
            self.pump(lambda: self.entered.is_set() and self.live.canvas._image is not None)
            self.assertEqual(self.live.session_status[0], "INITIALIZING")
            self.assertIn("Chưa giám sát", self.live.canvas.accessibleName())
            first = self.live.canvas._image.cacheKey()
            self.pump(lambda: self.live.canvas._image.cacheKey() != first)
            self.assertEqual(self.live._frame_slot.frames_pushed, 0)
            self.live.start_btn.click()
            self.pump(lambda: self.capture.release.called)
            self.assertFalse(self.results)
            self.resume.set()
            self.pump(lambda: bool(self.results))
            self.assertEqual(self.results[0].ended_reason, "STOPPED")
            self.assertEqual(self.results[0].frames_processed, 0)
            self.assertIsNone(self.live.canvas._image)
            self.assertTrue(self.live.start_btn.isEnabled())
            opening.assert_called_once_with(0)
            load.assert_called_once()
            self.capture.release.assert_called_once()
            self.model.close.assert_called_once()
            self.model.process_frame.assert_not_called()
            self.logger.assert_not_called()
            alerts.assert_not_called()

    def test_failed_first_read_never_loads_models_or_starts_logging(self):
        self.capture.read.side_effect = None
        self.capture.read.return_value = False, None
        with (patch("cv2.VideoCapture", return_value=self.capture) as opening,
              patch("src.ui.worker.MonitoringEngine", return_value=self.model) as load):
            self.live.start_btn.click()
            self.pump(lambda: bool(self.results))
            self.assertEqual(self.results[0].ended_reason, "ERROR")
            self.assertIsNone(self.live.canvas._image)
            opening.assert_called_once()
            self.capture.release.assert_called_once()
            load.assert_not_called()
            self.logger.assert_not_called()

    def test_warmup_then_calibration_reuses_single_source_and_engine(self):
        def unready_once():
            if self.frames == 0:
                self.frames += 1
                return False, None
            return self.read()

        def process(frame, **kwargs):
            self.model.frames_processed += 1
            result = _make_dummy_packet()
            result.calibration_just_finished = False
            result.calibration_info.phase = "COLLECTING"
            result.left_contour = None
            return result

        self.capture.read.side_effect = unready_once
        self.model.process_frame.side_effect = process
        states = []
        self.live.session_status_changed.connect(lambda code, _: states.append(code))
        with (patch("cv2.VideoCapture", return_value=self.capture) as opening,
              patch("src.ui.worker.MonitoringEngine", return_value=self.model) as load):
            self.live.start_monitoring(max_frames=2)
            self.pump(lambda: bool(self.results))
            self.assertEqual(states[:3], ["OPENING", "INITIALIZING", "CALIBRATING"])
            self.assertEqual(self.results[0].ended_reason, "EOF", self.results[0].error_message)
            self.assertEqual(self.results[0].frames_processed, 2)
            self.assertEqual(self.model.process_frame.call_count, 2)
            self.assertEqual(self.logger.return_value.log_snapshot.call_count, 2)
            self.assertEqual(self.live._frame_slot.frames_pushed, 2)
            self.assertGreaterEqual(self.capture.read.call_count, 4)
            opening.assert_called_once()
            load.assert_called_once()
            self.assertTrue(load.call_args.kwargs["run_calibration"])
            self.capture.release.assert_called_once()

    def test_preview_time_is_excluded_and_matching_resolution_is_preserved(self):
        props = {cv2.CAP_PROP_FRAME_WIDTH: 640, cv2.CAP_PROP_FRAME_HEIGHT: 480, cv2.CAP_PROP_FPS: 30}
        self.capture.get.side_effect = props.get
        clock = iter((0., .5, 10., 10.03, 10.07))
        with patch("cv2.VideoCapture", return_value=self.capture):
            with VideoSource(0, clock=clock.__next__) as source:
                self.assertEqual(source.read().timestamp_ms, 500)
                source.finish_camera_preview()
                first, second = source.read(), source.read()
                self.assertEqual((first.frame_index, first.timestamp_ms, second.timestamp_ms), (0, 30, 70))
        self.capture.set.assert_called_once_with(cv2.CAP_PROP_BUFFERSIZE, 1)

    def test_model_failure_removes_preview_and_closes_source(self):
        with (patch("cv2.VideoCapture", return_value=self.capture),
              patch("src.ui.worker.MonitoringEngine", side_effect=RuntimeError("model error"))):
            self.live.start_btn.click()
            self.pump(lambda: bool(self.results))
            self.assertEqual(self.results[0].ended_reason, "ERROR")
            self.assertIn("model error", self.results[0].error_message)
            self.assertIsNone(self.live.canvas._image)
            self.capture.release.assert_called_once()
