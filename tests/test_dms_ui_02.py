"""Desktop refinement regression tests. All inputs are local synthetic fixtures."""
from __future__ import annotations

from dataclasses import replace
import gc
import os
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import MagicMock, patch
import weakref

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6.QtCore import QEvent, QRect, QSize, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from src.config import BaselineConfig
from src.ui.main_window import MainWindow
from src.ui.preferences import UIPreferences
from src.ui.theme import TOKENS
from src.ui.widgets import StatusBadge, VideoCanvasWidget, bgr_to_owned_qimage
from src.ui.worker import MonitoringWorker, parse_session_csv_record
from tests.test_dms_ui_01 import _make_dummy_packet


class DesktopRefinement(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)
        self.cfg = BaselineConfig(log_dir=folder.name, enable_audio=False)
        self.prefs = UIPreferences(enable_audio=False, enable_logging=False)

    def window(self):
        win = MainWindow(self.cfg, self.prefs)
        self.addCleanup(self.app.processEvents)
        self.addCleanup(win.close)
        return win

    def record(self, name="day", source="video"):
        csv = self.path / f"session_{name}.csv"
        csv.write_text(
            "timestamp,source_type,elapsed_sec,ear_avg,rel_yaw_deg,rel_pitch_deg,alert_level,episode_count\n"
            f"2026-12-15T08:42:09,{source},0,0.31,2,4,0,0\n"
            f"2026-12-15T08:42:10,{source},1,,3,,1,1\n"
            f"2026-12-15T08:42:11,{source},2,0.11,-8,2,2,1\n",
            encoding="utf8")
        return parse_session_csv_record(csv)

    def test_settings_round_trip_preserves_video_mode(self):
        self.prefs.video_analysis_audio = True
        win = self.window()
        self.assertEqual(win.settings_view.collect_preferences(), self.prefs)
        self.assertTrue(win.video_view.pace_audio_chk.isChecked())
        self.assertFalse(win.settings_view.head_chk.isChecked())

    def test_same_data_keeps_selected_session_and_figure(self):
        stats = self.window().stats_view
        first, second = self.record(), self.record("other", "webcam")
        stats.set_records([first, second])
        stats.session_combo.setCurrentIndex(1)
        with patch.object(stats.figure, "clear", wraps=stats.figure.clear) as clear:
            stats.set_records([replace(first), replace(second)])
            clear.assert_not_called()
        self.assertEqual(stats.session_combo.currentIndex(), 1)
        stats.set_records([first, replace(second, ear_series=[.21, None, .25])])
        self.assertEqual(stats.session_combo.currentIndex(), 1)
        self.assertAlmostEqual(stats.figure.axes[1].lines[0].get_ydata()[0], .21)

    def test_no_warning_message_and_distinct_line_styles(self):
        stats = self.window().stats_view
        stats.set_records([replace(self.record(), eye_episodes=0, l1_rows=0, l2_rows=0)])
        levels, ear, angles = stats.figure.axes
        self.assertTrue(any("cảnh báo" in t.get_text() for t in levels.texts))
        self.assertTrue(np.isnan(ear.lines[0].get_path().vertices[1, 1]))
        self.assertNotEqual(angles.lines[0].get_linestyle(), angles.lines[1].get_linestyle())

    def test_downsampling_does_not_draw_through_a_short_missing_interval(self):
        csv = self.path / "session_gaps.csv"
        csv.write_text("elapsed_sec,ear_avg,rel_yaw_deg,rel_pitch_deg,alert_level\n" +
                       "".join(f"{i},{'' if i == 15 else .3},4,{'' if i == 1995 else 1},2\n"
                               for i in range(2000)), encoding="utf8")
        rec = parse_session_csv_record(csv)
        self.assertLessEqual(len(rec.ts_series), 600)
        self.assertEqual((rec.ts_series[0], rec.ts_series[-1], rec.l2_rows), (0, 1999, 2000))
        self.assertIn(None, rec.ear_series)
        self.assertIn(None, rec.pitch_series)
        self.assertNotIn(None, rec.yaw_series)
        self.assertEqual(rec.pitch_series[-1], 1)

    def test_fullscreen_other_page_keeps_active_alert_visible(self):
        win = self.window()
        win.show()
        win.live_view._worker = MagicMock()
        win.live_view._worker.isRunning.return_value = True
        try:
            win.live_view._announce("L3", "Cảnh báo mắt cấp 3")
            win.switch_screen("settings")
            win.toggle_preview_fullscreen()
            self.app.processEvents()
            self.assertTrue(win.session_pill.isVisible())
            self.assertIn("cấp 3", win.session_pill.text())
        finally:
            win.live_view._worker = None

    def test_history_local_time_and_export_source_match_selection(self):
        history = self.window().history_view
        history.set_records([self.record(), self.record("other", "webcam")])
        self.assertIn("15/12/2026", history.table.item(0, 0).text())
        history.table.selectRow(1)
        output = self.path / "xuất.txt"
        with patch("src.ui.views_analytics.QFileDialog.getSaveFileName", return_value=(str(output), "")):
            history.export_btn.click()
        summary = output.read_text(encoding="utf8")
        self.assertIn("session_other", summary)
        self.assertIn("Camera", summary)
        self.assertNotIn("session_day", summary)
        history.set_records([])
        self.assertFalse(history.export_btn.isEnabled())

    def test_repeated_packets_do_not_restyle_unchanged_status(self):
        win = self.window()
        live = win.live_view
        pkt = _make_dummy_packet()
        live.render_packet(pkt)
        with patch.object(live.eye_alert_badge, "setStyleSheet") as style:
            live.render_packet(pkt)
            style.assert_not_called()
        live.render_packet(_make_dummy_packet(eye_state="CLOSED", alert_level=3))
        self.assertIn("CẤP 3", live.eye_alert_badge.text())
        live.render_packet(_make_dummy_packet(tracking_status="TRACKING_LOST", eye_state="UNKNOWN"))
        self.assertIn("Mất dấu", live.eye_alert_badge.text())

    def test_fullscreen_returns_to_maximized(self):
        win = self.window()
        win.showMaximized()
        self.app.processEvents()
        QTest.keyClick(win, Qt.Key.Key_F11)
        self.app.processEvents()
        self.assertTrue(win.isFullScreen())
        self.assertFalse(win.sidebar.isVisible())
        QTest.keyClick(win, Qt.Key.Key_Escape)
        self.app.processEvents()
        self.assertTrue(win.isMaximized())
        self.assertTrue(win.sidebar.isVisible())

    def test_accepted_close_releases_window_and_signal_connections(self):
        refs = []
        for _ in range(3):
            win = MainWindow(self.cfg, self.prefs)
            win.show()
            self.app.processEvents()
            refs.append(weakref.ref(win))
            self.assertTrue(win.close())
            del win
            self.app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
            self.app.processEvents()
            gc.collect()
        self.assertTrue(all(ref() is None for ref in refs))

    def test_odd_strided_image_keeps_bgr_colors_and_owns_storage(self):
        data = np.zeros((25, 57, 3), dtype=np.uint8)
        data[:, :] = [31, 66, 213]
        img = bgr_to_owned_qimage(data[:, ::2])
        data[:] = 0
        self.assertEqual(img.pixelColor(28, 24).getRgb(), (213, 66, 31, 255))
        self.assertTrue(bgr_to_owned_qimage(data[:0]).isNull())

    def test_eye_rim_tracks_alerts_immediately_and_ignores_normal_blinks(self):
        win = self.window()
        win.show()
        live = win.live_view
        live.tech_chk.click()
        self.app.processEvents()
        self.assertEqual(TOKENS.tracking, "#65B8A6")
        self.assertTrue(.65 <= live.canvas.OVERLAY_OPACITY <= .8)
        with patch("src.ui.views_monitoring.monotonic", return_value=1.0):
            for state, level, expected in (
                ("OPEN", 0, TOKENS.tracking), ("CLOSED", 0, TOKENS.tracking),
                ("OPEN", 0, TOKENS.tracking), ("CLOSED", 1, TOKENS.warn_l1),
                ("CLOSED", 2, TOKENS.warn_l2), ("CLOSED", 3, TOKENS.danger_l3),
            ):
                pkt = _make_dummy_packet(eye_state=state, alert_level=level, head_alert_active=level == 2)
                live.render_packet(pkt)
                self.assertEqual(live.canvas._state_color, expected)
                for image, _ in live.roi_widget._slots:
                    self.assertEqual(image.property("rim"), expected)
                if level:
                    self.assertIn(f"CẤP {level}", live.canvas._bottom_banner_text)
                    self.assertIn(str(level), win.session_pill.text())
                if level == 2:
                    self.assertIn("Lệch đầu", live.canvas._bottom_banner_text)
            live.render_packet(_make_dummy_packet(head_alert_active=True))
            self.assertIn("hướng đầu", live.canvas._bottom_banner_text)
            self.assertEqual(live.canvas._state_color, TOKENS.warn_l1)

    def test_lost_tracking_and_mode_switch_clear_previous_eye_images(self):
        win = self.window()
        win.show()
        live = win.live_view
        live.tech_chk.click()
        self.app.processEvents()
        live.render_packet(_make_dummy_packet())
        left, _ = live.roi_widget._slots[0]
        self.assertFalse(left.pixmap().isNull())
        live.basic_btn.click()
        self.assertTrue(left.pixmap().isNull())
        live.tech_chk.click()
        self.app.processEvents()
        live.render_packet(_make_dummy_packet())
        live.render_packet(_make_dummy_packet(tracking_status="TRACKING_LOST", eye_state="UNKNOWN"))
        self.assertTrue(left.pixmap().isNull())
        self.assertIn("Mất dấu", live.canvas._bottom_banner_text)
        self.assertNotIn("Mở mắt", live.canvas._top_banner_text)

    def test_overlay_flip_and_switch_leave_source_pixels_untouched(self):
        canvas = VideoCanvasWidget("Camera")
        self.addCleanup(canvas.close)
        canvas.resize(402, 242)
        frame = bgr_to_owned_qimage(np.zeros((120, 200, 3), dtype=np.uint8))
        before = frame.copy()
        points = (((20, 40), (40, 45), (35, 50)),)
        canvas.set_banners(border_color=TOKENS.tracking)
        for flip in (False, True):
            canvas.set_frame(frame, points, mirrored=flip)
            canvas.set_overlay(True)
            pix = canvas.grab().toImage()
            dpr = pix.devicePixelRatio()
            bounds = QRect(round((305 if flip else 30) * dpr), round(65 * dpr),
                           round(65 * dpr), round(55 * dpr))
            canvas.set_overlay(False)
            clean = canvas.grab().toImage()
            self.assertNotEqual(pix.copy(bounds), clean.copy(bounds))
            self.assertEqual(frame, before)
            self.assertEqual(canvas._contours, points)
        self.assertEqual(canvas.fit_frame(QRect(0, 0, 800, 600), QSize(1280, 720)),
                         QRect(0, 75, 800, 450))

    def test_header_follows_page_after_video_finishes(self):
        win = self.window()
        win.show()
        win.switch_screen("video")
        win.video_view._announce("DONE", "Đã phân tích xong")
        self.assertIn("xong", win.session_pill.text())
        win.switch_screen("settings")
        self.assertFalse(win.session_pill.isVisible())
        win.switch_screen("live")
        self.assertNotIn("xong", win.session_pill.text())
        win.switch_screen("video")
        self.assertIn("xong", win.session_pill.text())

    def test_elide_unicode_filename_after_resizing_and_status_change(self):
        name = "Hành trình ban đêm thử nghiệm sử dụng dấu tiếng Việt " * 3 + "số 01.avi"
        src = self.path / name
        src.touch()
        win = self.window()
        win.show()
        win.switch_screen("video")
        video = win.video_view
        video.set_video_path(src)
        for width, height in ((1024, 640), (1366, 768), (1920, 1080), (1024, 640)):
            win.resize(width, height)
            video.state_badge.set_badge("Đang xử lý", "accent")
            for _ in range(3):
                self.app.processEvents()
            title = video.file_lbl
            self.assertLessEqual(title.fontMetrics().horizontalAdvance(title.text()), title.width())
            self.assertTrue(title.text().endswith(".avi"))
            self.assertEqual(title.accessibleName(), name)
            self.assertEqual(title.toolTip(), str(src))

    def test_advanced_information_scrolls_into_view_and_keeps_focusable_actions(self):
        win = self.window()
        win.resize(1024, 640)
        win.show()
        win.switch_screen("settings")
        self.app.processEvents()
        settings = win.settings_view
        self.assertFalse(settings.spec_card.isVisible())
        settings.advanced_btn.click()
        for _ in range(4):
            self.app.processEvents()
        self.assertTrue(settings.spec_card.isVisible())
        self.assertGreater(settings.scroll.verticalScrollBar().value(), 0)
        self.assertTrue(settings.save_btn.isVisible())
        settings.advanced_btn.click()
        self.assertFalse(settings.spec_card.isVisible())

    def test_desktop_control_and_badge_contrast(self):
        def luminance(color):
            rgb = [int(color[i:i + 2], 16) / 255 for i in (1, 3, 5)]
            linear = [c / 12.92 if c <= .04045 else ((c + .055) / 1.055) ** 2.4 for c in rgb]
            return sum(c * w for c, w in zip(linear, (.2126, .7152, .0722)))

        pairs = [(bg, fg) for bg in (TOKENS.canvas_bg, TOKENS.surface_bg, TOKENS.elevated_bg, TOKENS.card_bg)
                 for fg in (TOKENS.text_primary, TOKENS.text_secondary, TOKENS.text_muted)]
        pairs += [(TOKENS.accent, TOKENS.text_dark), (TOKENS.danger_banner, "#FFFFFF")]
        for bg, fg in [*pairs, *StatusBadge.STYLES.values()]:
            a, b = sorted((luminance(bg), luminance(fg)))
            self.assertGreaterEqual((b + .05) / (a + .05), 4.5, (bg, fg))

    def test_cancel_during_initialization_skips_devices_and_logging(self):
        # A slow FaceLandmarker constructor can finish long after the Stop click.
        summaries = []
        engine = MagicMock(frames_processed=0, faces_detected=0, last_snapshot=None,
                           calibration_profile=None)
        worker = MonitoringWorker(source=0, config=self.cfg, enable_log=True)
        worker.session_finished.connect(summaries.append)

        def opening(**kwargs):
            worker.request_stop()
            return engine

        with (patch("src.ui.worker.MonitoringEngine", side_effect=opening),
              patch("src.ui.worker.VideoSource") as source, patch("src.ui.worker.AlertSystem") as audio,
              patch("src.ui.worker.SessionLogger") as logger):
            worker.run()
        source.assert_not_called()
        audio.assert_not_called()
        logger.assert_not_called()
        engine.close.assert_called_once()
        self.assertEqual(summaries[0].ended_reason, "STOPPED")
        self.assertEqual(summaries[0].frames_processed, 0)

    def test_overlay_toggle_also_operates_on_video_view(self):
        video = self.window().video_view
        video.overlay_chk.click()
        self.assertFalse(video.canvas._overlay)
        video.overlay_chk.click()
        self.assertTrue(video.canvas._overlay)
        video.apply_preferences(replace(self.prefs, show_overlay=False))
        self.assertFalse(video.overlay_chk.isChecked())
        self.assertFalse(video.canvas._overlay)

    def test_stop_before_first_video_frame_restores_idle_prompt(self):
        win = self.window()
        video = win.video_view
        win.switch_screen("video")
        source = self.path / "tạm.avi"
        source.touch()
        video.set_video_path(source)
        entered, release = threading.Event(), threading.Event()

        def load(**kwargs):
            entered.set()
            release.wait(3)
            return MagicMock(frames_processed=0, faces_detected=0, last_snapshot=None,
                             calibration_profile=None)

        with patch("src.ui.worker.MonitoringEngine", side_effect=load):
            video.start_btn.click()
            worker = video._worker
            try:
                self.assertTrue(entered.wait(2))
                video.stop_btn.click()
                self.assertEqual(video.session_status[0], "STOPPING")
            finally:
                release.set()
                self.assertTrue(worker.wait(3000))
        self.app.processEvents()
        self.assertIn("Đã dừng", video.canvas.accessibleName())
        self.assertTrue(video.start_btn.isEnabled())
        self.assertNotIn("ngưỡng", video.summary_lbl.text())

    def test_hidden_chart_changes_are_painted_once_when_shown(self):
        win = self.window()
        win.show()
        stats = win.stats_view
        stats.set_records([self.record()])
        self.assertTrue(stats._draw_pending)
        with patch.object(win.history_view, "reload_async"):
            win.switch_screen("stats")
            self.app.processEvents()
            self.assertFalse(stats._draw_pending)
            win.switch_screen("settings")
            stats.set_records([self.record()])
            self.assertFalse(stats._draw_pending)
            stats.set_records([replace(self.record(), l1_rows=5)])
            self.assertTrue(stats._draw_pending)
            win.switch_screen("stats")
            self.app.processEvents()
            self.assertFalse(stats._draw_pending)
            self.assertEqual(stats.figure.axes[0].patches[0].get_width(), 5)

    def test_keyboard_and_responsive_monitoring_layout(self):
        win = self.window()
        win.show()
        win.activateWindow()
        for width, height in ((1024, 640), (1366, 768), (1920, 1080)):
            win.resize(width, height)
            for key, title, _ in win.NAV_ITEMS:
                win.switch_screen(key)
                self.app.processEvents()
                self.assertEqual(win.header_title.text(), title)
                page = win.stack.currentWidget()
                self.assertLessEqual(page.minimumSizeHint().width(), page.width())
                self.assertEqual(win._nav_buttons[key].accessibleName(), title)
                self.assertEqual(bool(win._nav_buttons[key].text()), width >= 1200)
        win.switch_screen("live")
        win.live_view.cam_combo.setFocus()
        self.app.processEvents()
        QTest.keyClick(win.live_view.cam_combo, Qt.Key.Key_Tab)
        self.assertFalse(win.live_view.recal_btn.isEnabled())
        self.assertTrue(win.live_view.start_btn.hasFocus())
        QTest.keyClick(win, Qt.Key.Key_2, Qt.KeyboardModifier.ControlModifier)
        QTest.qWait(170)
        self.assertIs(win.stack.currentWidget(), win.video_view)
        self.assertFalse(win.video_view.start_btn.isEnabled())

    def test_monitor_threads_unregister_from_python_after_wait(self):
        # MediaPipe's serial dispatcher calls threading.current_thread() on its caller.
        called_on = []

        def probe(worker):
            called_on.append(threading.current_thread())

        with patch.object(MonitoringWorker, "run", probe):
            for _ in range(4):
                worker = MonitoringWorker(source="unused", config=self.cfg, enable_log=False)
                worker.start()
                self.assertTrue(worker.wait(5000))
        self.assertEqual(len(called_on), 4)
        self.assertNotIn(threading.main_thread(), called_on)
        self.assertTrue(set(called_on).isdisjoint(threading.enumerate()))


if __name__ == "__main__":
    unittest.main()
