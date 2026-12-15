"""Desktop integration checks with no physical devices or Locked samples."""
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import MagicMock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
from PySide6.QtCore import QCoreApplication, QEvent, Qt
from PySide6.QtWidgets import QApplication

from src.alert_system import AlertSystem, HEAD_DISTRACTION_AUDIO_KEY
from src.config import BaselineConfig
from src.evaluation.run_handover_parity import compare, DEV, ROOT
from src.pipeline import run_baseline_monitor
from src.session_logger import SessionLogger
from src.ui.main_window import MainWindow
from src.ui.views_monitoring import _format_alert_banners
from src.ui.preferences import UIPreferences
from src.ui.worker import MonitoringWorker, SessionHistoryLoader, parse_session_csv_record
from src.video_source import VideoSource
from tests.test_dms_ui_01 import _make_dummy_packet


class HandoverQA(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.cfg = BaselineConfig(log_dir=tmp.name, enable_audio=False)
        self.prefs = UIPreferences(enable_audio=False, enable_logging=False)

    def window(self):
        win = MainWindow(self.cfg, self.prefs)
        self.addCleanup(self.app.processEvents)
        self.addCleanup(win.close)
        return win

    def video(self, frames=10, fps=25):
        path = self.folder / "kiểm thử số 1.avi"
        out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (160, 120))
        self.assertTrue(out.isOpened())
        for _ in range(frames):
            out.write(np.zeros((120, 160, 3), np.uint8))
        out.release()
        return path

    def pump(self, ready, timeout=40):
        deadline = time.monotonic() + timeout
        while not ready() and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(0.005)
        self.assertTrue(ready())

    def test_btn_start_unicode_pause_eof_and_worker_disposal(self):
        win = self.window()
        view = win.video_view
        view.set_video_path(self.video(25))
        view.pace_audio_chk.setChecked(True)
        results = []
        view.session_completed.connect(results.append)
        view.start_btn.click()
        worker = view._worker
        self.assertIsNone(worker._max_frames)
        self.pump(lambda: worker.frame_slot.frames_pushed >= 3 or results, timeout=40)
        self.assertFalse(results, results)
        view.pause_btn.click()
        time.sleep(.15)
        paused = worker.frame_slot.frames_pushed
        time.sleep(.15)
        self.assertEqual(paused, worker.frame_slot.frames_pushed)
        view.pause_btn.click()
        win.switch_screen("settings")
        self.pump(lambda: bool(results))
        self.assertEqual((results[0].ended_reason, results[0].frames_processed), ("EOF", 25))
        self.assertEqual(results[0].duration_sec, .96)
        self.app.processEvents()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        self.assertFalse(view.findChildren(MonitoringWorker))

    def test_old_finish_cannot_clear_new_session(self):
        win = self.window()
        v = win.video_view
        v.set_video_path(self.video(20))
        v.start_analysis(max_frames=1)
        self.assertTrue(v._worker.wait(15000))
        v.pace_audio_chk.setChecked(True)
        v.start_analysis()
        current = v._worker
        try:
            self.app.processEvents()
            self.assertIs(v._worker, current)
        finally:
            current.request_stop()
            current.wait(15000)
            self.app.processEvents()

    def test_stuck_live_prevents_second_session_and_window_destruction(self):
        win = self.window()
        win.video_view.set_video_path(self.video())
        old = MagicMock()
        old.isRunning.return_value = True
        old.wait.return_value = False
        win.live_view._worker = old
        try:
            with patch("src.ui.views_monitoring.MonitoringWorker") as create:
                win.video_view.start_analysis()
                create.assert_not_called()
            self.assertFalse(win.close())
        finally:
            win.live_view._worker = None
            win.video_view._worker = None

    def test_live_camera_index_controls_recalibrate_and_black_frames(self):
        win = self.window()
        v = win.live_view
        v.cam_combo.setCurrentIndex(2)
        cap = MagicMock()
        cap.get.return_value = 30
        black = np.zeros((120, 160, 3), np.uint8)

        def read():
            time.sleep(.02)
            return True, black

        cap.read.side_effect = read
        packets = []
        results = []
        v.session_completed.connect(results.append)
        with patch("cv2.VideoCapture", return_value=cap) as open_cam, patch.object(v, "render_packet", packets.append):
            v.start_btn.click()
            self.pump(lambda: len(packets) >= 2)
            v.tech_chk.click()
            v.overlay_chk.click()
            v.head_warn_chk.click()
            v.recal_btn.click()
            self.pump(lambda: len(packets) >= 6)
            v.start_btn.click()
            self.pump(lambda: bool(results))
        open_cam.assert_called_once_with(2)
        cap.release.assert_called_once()
        self.assertEqual(results[0].ended_reason, "STOPPED")
        self.assertEqual(packets[-1].snapshot.tracking_status, "CAMERA_BLACK_FRAME")
        self.assertEqual(packets[-1].snapshot.closure_evidence_sec, 0)

    def test_nonfinite_fps_and_frame_count(self):
        path = self.video()
        cap = MagicMock()
        cap.get.return_value = float("nan")
        cap.read.side_effect = [(True, np.zeros((120, 160, 3), np.uint8))] * 3 + [(False, None)]
        with patch("cv2.VideoCapture", return_value=cap):
            w = MonitoringWorker(source=str(path), config=self.cfg, enable_log=False)
            result = []
            w.session_finished.connect(result.append)
            w.run()
        self.assertEqual(result[0].ended_reason, "EOF", result[0].error_message)
        self.assertEqual(w.frame_slot.pop().snapshot.timestamp_sec, .067)
        cap.release.assert_called_once()

    def test_empty_or_disconnected_capture_is_error(self):
        for source in (0, str(self.video())):
            with self.subTest(source=source), patch("cv2.VideoCapture") as factory:
                factory.return_value.read.return_value = (False, None)
                w = MonitoringWorker(source=source, config=self.cfg, enable_log=False)
                result = []
                w.session_finished.connect(result.append)
                w.run()
                self.assertEqual(result[0].ended_reason, "ERROR")
                factory.return_value.release.assert_called_once()

    def test_invalid_preferences_never_enable_head_warning(self):
        path = self.folder / "prefs.json"
        for value in ({"enable_head_distraction_warning": "false"}, {"default_camera_index": True},
                      {"audio_volume_scale": "0.5"}, {"technical_mode": 1}, []):
            path.write_text(json.dumps(value))
            self.assertEqual(UIPreferences.load(path), UIPreferences())

    def test_history_long_nonfinite_old_csv_export(self):
        p = self.folder / "session_cũ.csv"
        p.write_text("elapsed_sec,ear_avg,alert_level,episode_count\n" +
                     "".join(f"{i},NaN,2,1\n" for i in range(1199)), encoding="utf8")
        rec = parse_session_csv_record(p)
        self.assertLessEqual(len(rec.ts_series), 600)
        self.assertEqual(rec.ts_series[-1], 1198)
        self.assertEqual((rec.l2_rows, rec.eye_episodes), (1199, 1))
        self.assertTrue(all(x is None for x in rec.ear_series))
        win = self.window()
        win.history_view.set_records([rec])
        destination = self.folder / "kết quả.txt"
        with patch("src.ui.views_analytics.QFileDialog.getSaveFileName", return_value=(str(destination), "")):
            win.history_view.export_btn.click()
        self.assertIn("1199", destination.read_text(encoding="utf8"))
        self.assertEqual(len(win.stats_view.figure.axes), 3)

    def test_cancel_history_and_parse_incomplete_metadata(self):
        p = self.folder / "session_live.csv"
        p.write_text("elapsed_sec,blink_count\n0,inf\n2,5\n")
        p.with_suffix(".meta.json").write_text("[]")
        self.assertEqual(parse_session_csv_record(p).blink_count, 5)
        loader = SessionHistoryLoader(self.folder)
        with patch.object(loader, "isInterruptionRequested", return_value=True), patch("src.ui.worker.parse_session_csv_record") as parse:
            loader.run()
            parse.assert_not_called()

    def test_cleanup_errors_are_reported(self):
        path = self.video(1)
        w = MonitoringWorker(source=str(path), config=self.cfg, enable_log=False)
        results = []
        w.session_finished.connect(results.append)
        release = VideoSource.release

        def failed_release(source):
            release(source)
            raise OSError("release failed")

        with patch.object(VideoSource, "release", failed_release):
            w.run()
        self.assertEqual(results[0].ended_reason, "ERROR")
        self.assertIn("release failed", results[0].error_message)

    def test_audio_eye_to_head_during_cooldown(self):
        backend = MagicMock()
        backend.query_devices.return_value = [{}]
        with patch.dict(sys.modules, sounddevice=backend):
            a = AlertSystem(clock=lambda: 1.)
            self.addCleanup(a.close)
            for level in (HEAD_DISTRACTION_AUDIO_KEY, 1, 2, 3, HEAD_DISTRACTION_AUDIO_KEY):
                self.assertTrue(a.trigger(level))
                a.flush_pending_audio()
            self.assertEqual(backend.play.call_count, 5)
            self.assertGreaterEqual(backend.stop.call_count, 4)
            a.clear()
            self.assertEqual(a.current_level, 0)

    def test_preview_exclusive_with_session(self):
        win = self.window()
        settings = win.settings_view
        settings.audio_chk.setChecked(True)
        with patch("src.ui.views_settings.AlertSystem") as factory:
            win.live_view._worker = MagicMock()
            try:
                settings._preview_sound(1)
                time.sleep(.05)
                factory.assert_not_called()
            finally:
                win.live_view._worker = None

    def test_preview_replacement_and_close(self):
        win = self.window()
        settings = win.settings_view
        settings.audio_chk.setChecked(True)
        backend = MagicMock()
        backend.query_devices.return_value = [{}]
        with patch.dict(sys.modules, sounddevice=backend):
            settings._preview_sound(HEAD_DISTRACTION_AUDIO_KEY)
            old = settings._preview
            old.flush_pending_audio()
            self.assertTrue(old.worker_alive)
            self.assertEqual(len(backend.play.call_args.args[0]), round(.6 * old.sample_rate))
            settings._preview_sound(3)
            self.assertFalse(old.worker_alive)
            current = settings._preview
            current.flush_pending_audio()
            win.close()
            self.assertFalse(current.worker_alive)
            self.assertFalse(settings._preview_timer.isActive())

    def test_live_audio_can_be_enabled_and_disabled_mid_session(self):
        w = MonitoringWorker(source=0, config=self.cfg, enable_log=False, max_frames=4)
        cap = MagicMock()
        cap.get.return_value = 25
        cap.read.return_value = True, np.zeros((120, 160, 3), np.uint8)
        backend = MagicMock()
        backend.query_devices.return_value = [{}]
        packet = _make_dummy_packet(alert_level=2)
        packet.calibration_just_finished = False
        packet.left_contour = None
        levels = []

        def step(engine, *args, **kwargs):
            engine.frames_processed += 1
            if not levels:
                w.set_audio_enabled(True)
            if len(levels) == 2:
                w.set_audio_enabled(False)
            time.sleep(.04)
            levels.append(backend.play.call_count)
            return packet

        with (patch.dict(sys.modules, sounddevice=backend), patch("cv2.VideoCapture", return_value=cap),
              patch("src.monitoring_engine.MonitoringEngine.process_frame", new=step)):
            w.run()
        self.assertEqual(levels, [0, 0, 1, 1])
        self.assertGreaterEqual(backend.stop.call_count, 1)

    def test_unavailable_audio_and_winsound_fallback(self):
        backend = MagicMock()
        backend.query_devices.return_value = []
        fallback = MagicMock()
        with patch.dict(sys.modules, sounddevice=backend, winsound=fallback):
            a = AlertSystem()
            try:
                self.assertEqual(a.backend_name, "winsound")
                a.trigger(HEAD_DISTRACTION_AUDIO_KEY)
                a.flush_pending_audio()
                self.assertTrue(fallback.Beep.called)
                self.assertLessEqual(max(c.args[1] for c in fallback.Beep.call_args_list), 150)
            finally:
                a.close()
        with patch.dict(sys.modules, sounddevice=None, winsound=None):
            a = AlertSystem()
            try:
                self.assertEqual(a.backend_name, "visual_only")
                self.assertFalse(a.worker_alive)
            finally:
                a.close()

    def test_broken_input_and_close_active(self):
        win = self.window()
        v = win.video_view
        bad = self.folder / "broken.avi"
        bad.write_bytes(b"invalid video")
        results = []
        v.session_completed.connect(results.append)
        v.set_video_path(bad)
        v.start_btn.click()
        self.pump(lambda: bool(results))
        self.assertEqual(results[0].ended_reason, "ERROR")
        v.set_video_path(self.video(60))
        v.pace_audio_chk.setChecked(True)
        v.start_btn.click()
        self.pump(lambda: v._frame_slot.frames_pushed >= 2)
        self.assertTrue(win.close())
        self.assertFalse(v.is_running)

    def test_new_video_clears_previous_telemetry(self):
        v = self.window().video_view
        v.render_packet(_make_dummy_packet(alert_level=3))
        v.summary_lbl.setText("old session")
        v.set_video_path(self.video())
        self.assertEqual(v.m_eye_ep.value_lbl.text(), "0")
        self.assertNotIn("old session", v.summary_lbl.text())
        self.assertFalse(v.canvas._bottom_banner_text)

    def test_empty_chart_and_missing_data_gaps(self):
        p = self.folder / "session_short.csv"
        p.write_text("elapsed_sec,ear_avg\n0,0.3\n1,NaN\n2,0.2\n")
        view = self.window().stats_view
        view.set_records([parse_session_csv_record(p)])
        levels, ear, _ = view.figure.axes
        self.assertEqual(levels.get_ylim()[0], 0)
        self.assertEqual(len(ear.lines[0].get_xdata()), 3)

    def test_session_collision_cannot_truncate_previous_csv(self):
        with patch("src.session_logger.datetime") as clock:
            clock.now.return_value.strftime.return_value = "20261215_120000_000000"
            with SessionLogger(self.folder) as first:
                first.log_snapshot(_make_dummy_packet().snapshot, 0, 30)
            data = first.filepath.read_bytes()
            with SessionLogger(self.folder) as second:
                self.assertNotEqual(first.filepath, second.filepath)
            self.assertEqual(first.filepath.read_bytes(), data)

    def test_banner_contrast(self):
        def luminance(color):
            rgb = [int(color[i:i+2], 16) / 255 for i in (1, 3, 5)]
            linear = [c / 12.92 if c <= .04045 else ((c + .055) / 1.055) ** 2.4 for c in rgb]
            return sum(c * w for c, w in zip(linear, (.2126, .7152, .0722)))

        for level in (1, 2, 3):
            *_, bg, fg, _ = _format_alert_banners(_make_dummy_packet(alert_level=level))
            a, b = sorted((luminance(bg), luminance(fg)))
            self.assertGreaterEqual((b + .05) / (a + .05), 4.5)

    def test_cli_release_after_logger_close_failure(self):
        with (patch("src.pipeline.SessionLogger") as logger, patch("src.pipeline.VideoSource") as source,
              patch("src.pipeline.MonitoringEngine") as engine):
            source.return_value.read.return_value = None
            logger.return_value.close.side_effect = OSError("flush error")
            with self.assertRaisesRegex(OSError, "flush error"):
                run_baseline_monitor("unused", config=self.cfg, mode="hybrid", headless=True)
            source.return_value.release.assert_called_once()
            engine.return_value.close.assert_called_once()

    def test_audio_new_episode_after_clear(self):
        a = AlertSystem(enable_audio=False, clock=lambda: 1.0)
        self.addCleanup(a.close)
        self.assertTrue(a.trigger(HEAD_DISTRACTION_AUDIO_KEY))
        a.clear()
        self.assertTrue(a.trigger(2))

    def test_log_timestamp_is_fixed_across_calibration(self):
        with SessionLogger(self.folder) as log:
            log.write_metadata("dev", {}, None)
            before = json.loads(log.metadata_path.read_text())
            log.write_metadata("dev", {}, _make_dummy_packet().calibration_profile)
            self.assertEqual(before["created_at"], json.loads(log.metadata_path.read_text())["created_at"])

    def test_dev_adapter_parity_paced(self):
        path = ROOT / DEV[0].rel_video_path
        if not path.exists():
            self.skipTest("Optional public Dev video unavailable")
        rows, mismatches = compare(path, lambda: None, max_frames=120, paced=True)
        self.assertEqual((len(rows), mismatches), (120, 0))
        self.assertTrue(rows[-1][3].calibrated)
