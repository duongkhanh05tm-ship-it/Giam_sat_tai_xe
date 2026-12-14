"""Unit and integration tests for MediaPipe Tasks API, Video I/O, logging, and CLI exit.

Covers mandatory checks #1, #2, #3, #4, #5, #6, #7, #14, #15, #16.
"""

from __future__ import annotations

import csv
import importlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import cv2
import numpy as np
from skimage import data as skdata

import main as app_main
from src.alert_system import AlertSystem
from src.analyze_session import analyze_session
from src.calibration import BaselineCalibrator
from src.config import BaselineConfig
from src.face_landmarker import MediaPipeFaceLandmarker
from src.hud import draw_hud
from src.pipeline import run_baseline_monitor
from src.session_logger import SessionLogger
from src.temporal_detector import DriverStateSnapshot, DriverTemporalAnalyzer, FrameMetricsInput
from src.video_source import VideoSource


MODEL_FILE = Path("models/face_landmarker.task")


def _create_synthetic_video(path: Path, num_frames: int = 12, fps: float = 15.0) -> Path:
    """Create a small valid BGR video file in a temp directory for integration tests."""
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (320, 240))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to create synthetic test video at {path}")
    try:
        for i in range(num_frames):
            frame = np.full((240, 320, 3), fill_value=(20 + i * 5) % 255, dtype=np.uint8)
            cv2.circle(frame, (160, 120), 40, (200, 200, 200), -1)
            writer.write(frame)
    finally:
        writer.release()
    return path


class TestLandmarkerAndIO(unittest.TestCase):
    """Tests #1-#7 and #14-#16."""

    def test_01_import_application_modules(self) -> None:
        modules = [
            "main",
            "src.config",
            "src.face_metrics",
            "src.face_landmarker",
            "src.calibration",
            "src.temporal_detector",
            "src.alert_system",
            "src.session_logger",
            "src.video_source",
            "src.hud",
            "src.pipeline",
            "src.analyze_session",
            "src.model_downloader",
        ]
        for mod_name in modules:
            mod = importlib.import_module(mod_name)
            self.assertIsNotNone(mod)

    def test_02_face_landmarker_initialization_and_missing_model_error(self) -> None:
        missing_cfg = BaselineConfig(model_path="models/nonexistent_model_xyz.task")
        with self.assertRaises(FileNotFoundError):
            MediaPipeFaceLandmarker(missing_cfg)

        self.assertTrue(MODEL_FILE.is_file(), f"Required model missing: {MODEL_FILE}")
        cfg = BaselineConfig(model_path=str(MODEL_FILE))
        lm = MediaPipeFaceLandmarker(cfg)
        try:
            self.assertFalse(lm.is_closed)
        finally:
            lm.close()
        self.assertTrue(lm.is_closed)

    def test_03_and_07_inference_valid_frame_and_no_face(self) -> None:
        cfg = BaselineConfig(model_path=str(MODEL_FILE))
        analyzer = DriverTemporalAnalyzer(cfg)

        with MediaPipeFaceLandmarker(cfg) as lm:
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            obs1 = lm.detect_video_frame(frame, timestamp_ms=100)
            obs2 = lm.detect_video_frame(frame, timestamp_ms=200)

            self.assertFalse(obs1.has_face)
            self.assertFalse(obs2.has_face)
            self.assertEqual(obs1.timestamp_ms, 100)
            self.assertEqual(obs2.timestamp_ms, 200)

            # Non-increasing timestamp_ms must raise ValueError
            with self.assertRaises(ValueError):
                lm.detect_video_frame(frame, timestamp_ms=200)

        snap = analyzer.update(FrameMetricsInput(timestamp_sec=0.1, has_face=obs1.has_face))
        self.assertEqual(snap.tracking_status, "TRACKING_LOST")
        self.assertEqual(snap.eye_state, "UNKNOWN")
        self.assertEqual(snap.alert_level, 0)

    def test_04_webcam_initialization_unit(self) -> None:
        # Successful webcam open with monotonic timestamps
        mock_cap = mock.MagicMock()
        mock_cap.isOpened.return_value = True
        mock_cap.get.return_value = 30.0
        mock_cap.read.return_value = (True, np.zeros((480, 640, 3), dtype=np.uint8))

        times = iter([100.0, 100.05, 100.10])
        with mock.patch("cv2.VideoCapture", return_value=mock_cap):
            vs = VideoSource(source=0, width=640, height=480, clock=lambda: next(times))
            self.assertTrue(vs.is_live)
            p1 = vs.read()
            p2 = vs.read()
            self.assertIsNotNone(p1)
            self.assertIsNotNone(p2)
            self.assertGreater(p2.timestamp_ms, p1.timestamp_ms)
            vs.release()
            mock_cap.release.assert_called_once()

        # Failed webcam open raises RuntimeError and releases capture
        mock_fail = mock.MagicMock()
        mock_fail.isOpened.return_value = False
        with mock.patch("cv2.VideoCapture", return_value=mock_fail):
            with self.assertRaises(RuntimeError):
                VideoSource(source=0)
            mock_fail.release.assert_called_once()

    def test_05_video_file_input_integration(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            vid_path = _create_synthetic_video(Path(tmp) / "sample.avi", num_frames=10, fps=20.0)
            with VideoSource(source=str(vid_path)) as vs:
                self.assertFalse(vs.is_live)
                packets = []
                while True:
                    pkt = vs.read()
                    if pkt is None:
                        break
                    packets.append(pkt)

            self.assertEqual(len(packets), 10)
            for prev_p, cur_p in zip(packets, packets[1:]):
                self.assertGreater(cur_p.timestamp_ms, prev_p.timestamp_ms)
            self.assertTrue(vs.is_released)

    def test_06_and_14_camera_read_failure_and_resource_release(self) -> None:
        mock_cap = mock.MagicMock()
        mock_cap.isOpened.return_value = True
        mock_cap.get.return_value = 30.0
        mock_cap.read.return_value = (False, None)

        cfg = BaselineConfig(model_path=str(MODEL_FILE), enable_audio=False)
        with tempfile.TemporaryDirectory() as tmp:
            cfg.log_dir = tmp
            with mock.patch("cv2.VideoCapture", return_value=mock_cap):
                summary = run_baseline_monitor(
                    source=0,
                    config=cfg,
                    enable_log=True,
                    headless=True,
                )

            self.assertEqual(summary.frames_processed, 0)
            mock_cap.release.assert_called_once()

        # Verify FaceLandmarker close is called on context exit even after exception
        with self.assertRaises(RuntimeError):
            with MediaPipeFaceLandmarker(cfg) as lm:
                self.assertFalse(lm.is_closed)
                raise RuntimeError("simulated mid-loop error")
        self.assertTrue(lm.is_closed)

    def test_15_session_logging_throttled_and_closed(self) -> None:
        wall = [0.0]
        with tempfile.TemporaryDirectory() as tmp:
            with SessionLogger(
                log_dir=tmp,
                log_interval_sec=0.5,
                flush_interval_sec=2.0,
                clock=lambda: wall[0],
            ) as logger:
                # Feed 20 steady frames over 1.9 seconds (0.1s apart)
                for i in range(20):
                    t = i * 0.1
                    wall[0] = t
                    snap = DriverStateSnapshot(
                        timestamp_sec=t,
                        dt_sec=0.1,
                        tracking_status="TRACKING_OK",
                        eye_state="OPEN",
                        drowsiness_state="NORMAL",
                        head_state="EXPERIMENTAL_DISABLED",
                        alert_level=0,
                        ear_left=0.31,
                        ear_right=0.30,
                        ear_avg=0.305,
                        ear_threshold=0.23,
                        mar=0.18,
                        rel_pitch_deg=0.0,
                        rel_yaw_deg=0.0,
                        rel_roll_deg=0.0,
                        observed_closed_sec=0.0,
                        closure_evidence_sec=0.0,
                        head_deviation_sec=0.0,
                        tracking_lost_sec=0.0,
                        blink_count=0,
                        event="",
                    )
                    logger.log_snapshot(snap, source_ts_ms=int(t * 1000), fps=30.0)

                logger.write_metadata("unit_test", {"ear_threshold_default": 0.23})

            # Must be closed and flushed cleanly; must NOT log/flush all 20 frames (A1 bug fixed)
            self.assertTrue(logger.is_closed)
            self.assertLess(logger.rows_written, 20)
            self.assertGreaterEqual(logger.rows_written, 4)
            self.assertLess(logger.flush_count, 5)

            with Path(logger.get_path()).open("r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), logger.rows_written)
            self.assertIn("tracking_status", rows[0])
            self.assertIn("closure_evidence_sec", rows[0])

            meta = json.loads(logger.metadata_path.read_text(encoding="utf-8"))
            self.assertEqual(meta["source"], "unit_test")

            # Verify post-session analyzer works on our new CSV schema
            plot_path = analyze_session(logger.get_path(), out_dir=tmp)
            self.assertIsNotNone(plot_path)
            self.assertTrue(plot_path.is_file())

    def test_16_app_startup_and_clean_exit_integration(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            vid_path = _create_synthetic_video(Path(tmp) / "cli_smoke.avi", num_frames=8, fps=15.0)
            cfg_path = Path(tmp) / "test_cfg.json"
            cfg = BaselineConfig(model_path=str(MODEL_FILE), log_dir=tmp, enable_audio=False)
            cfg_path.write_text(json.dumps(cfg.to_dict()), encoding="utf-8")

            rc = app_main.main(
                [
                    "--source",
                    str(vid_path),
                    "--config",
                    str(cfg_path),
                    "--headless",
                    "--no-audio",
                    "--max-frames",
                    "6",
                ]
            )
            self.assertEqual(rc, 0)
            csv_files = list(Path(tmp).glob("session_*.csv"))
            self.assertEqual(len(csv_files), 1)

    def test_17_real_face_inference_calibration_and_tracking_recovery_integration(self) -> None:
        """Integration test with real FaceLandmarker on public-domain face (skimage.data.astronaut)."""
        face_bgr = cv2.cvtColor(skdata.astronaut(), cv2.COLOR_RGB2BGR)
        blank_bgr = np.zeros_like(face_bgr)

        with tempfile.TemporaryDirectory() as tmp:
            vid_path = Path(tmp) / "real_face_sequence.avi"
            fourcc = cv2.VideoWriter_fourcc(*"MJPG")
            writer = cv2.VideoWriter(str(vid_path), fourcc, 10.0, (512, 512))
            self.assertTrue(writer.isOpened())
            try:
                # 15 frames with real face (1.5s calibration) -> 5 blank frames (TRACKING_LOST) -> 5 face frames (recovery)
                for _ in range(15):
                    writer.write(face_bgr)
                for _ in range(5):
                    writer.write(blank_bgr)
                for _ in range(5):
                    writer.write(face_bgr)
            finally:
                writer.release()

            cfg = BaselineConfig(
                model_path=str(MODEL_FILE),
                log_dir=tmp,
                enable_audio=False,
                calibration_duration_sec=1.0,
                calibration_min_samples=8,
                csv_log_interval_sec=0.0,
            )
            summary = run_baseline_monitor(
                source=str(vid_path),
                config=cfg,
                run_calibration=True,
                enable_log=True,
                headless=True,
            )

            self.assertEqual(summary.frames_processed, 25)
            self.assertGreaterEqual(summary.faces_detected, 18)
            self.assertIsNotNone(summary.calibration)
            self.assertTrue(summary.calibration.calibrated)
            self.assertGreater(summary.calibration.ear_base_avg, 0.25)
            self.assertGreater(summary.calibration.ear_threshold, 0.18)

            with Path(summary.log_path).open("r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            tracking_seq = [r["tracking_status"] for r in rows]
            self.assertIn("TRACKING_OK", tracking_seq)
            self.assertIn("TRACKING_LOST", tracking_seq)
            # Confirm recovery: TRACKING_OK appears again after TRACKING_LOST
            first_lost = tracking_seq.index("TRACKING_LOST")
            self.assertIn("TRACKING_OK", tracking_seq[first_lost + 1 :])

    def test_18_full_eye_closure_warning_to_audio_and_hud_path(self) -> None:
        """End-to-end data path: Calibration -> Blink -> Prolonged Closure -> Warning -> Audio + HUD."""
        cfg = BaselineConfig(
            ear_threshold_default=0.23,
            prolonged_closure_sec=1.2,
            drowsiness_warning_sec=2.0,
            calibration_duration_sec=1.0,
            calibration_min_samples=8,
        )
        cal = BaselineCalibrator(duration_sec=1.0, min_samples=8, multiplier=0.75)
        profile = None
        for i in range(20):
            res = cal.add_sample(i * 0.1, 0.28, 0.28, head_pose=(5.0, 4.0, -2.0))
            if res is not None:
                profile = res
                break
        self.assertIsNotNone(profile)
        self.assertTrue(profile.calibrated)

        analyzer = DriverTemporalAnalyzer(cfg, ear_threshold=profile.ear_threshold)
        fake_now = [0.0]
        fake_sd = mock.MagicMock()
        fake_sd.query_devices.return_value = [{"name": "Mock Speaker"}]

        canvas = np.zeros((480, 640, 3), dtype=np.uint8)
        with mock.patch.dict("sys.modules", {"sounddevice": fake_sd}):
            alerter = AlertSystem(cooldown_sec=2.0, enable_audio=True, clock=lambda: fake_now[0])
            t = 0.0
            level1_fired = False
            level2_fired = False
            for step in range(40):
                t = step * 0.1
                fake_now[0] = t
                # 0.0-0.4s open, 0.5-0.7s short blink, 0.8-1.1s open, 1.2-3.9s prolonged eye closure
                if 0.5 <= t <= 0.7:
                    ear = 0.05
                elif t >= 1.2:
                    ear = 0.03
                else:
                    ear = 0.28

                snap = analyzer.update(
                    FrameMetricsInput(timestamp_sec=t, has_face=True, ear_left=ear, ear_right=ear)
                )
                if snap.alert_level > 0:
                    fired = alerter.trigger(snap.alert_level)
                    if fired and snap.alert_level == 1:
                        level1_fired = True
                    if fired and snap.alert_level == 2:
                        level2_fired = True
                else:
                    alerter.clear()

                draw_hud(
                    canvas,
                    snap,
                    fps=30.0,
                    mar_threshold=cfg.mar_threshold_experimental,
                    calibrated=profile.calibrated,
                    calibration_status="OK",
                )

            self.assertTrue(level1_fired)
            self.assertTrue(level2_fired)
            alerter.flush_pending_audio()
            self.assertGreaterEqual(fake_sd.play.call_count, 2)
            # Also verify FAILED calibration HUD renders cleanly without exceptions
            draw_hud(
                canvas,
                snap,
                fps=30.0,
                mar_threshold=cfg.mar_threshold_experimental,
                calibrated=False,
                calibration_status="FAILED",
            )
            alerter.close()

    def test_19_resizable_window_and_fullscreen_toggle_preserve_aspect_ratio(self) -> None:
        """Verify cv2.namedWindow uses WINDOW_NORMAL, letterboxes resized HUD, and supports 'f' toggle."""
        face_bgr = cv2.cvtColor(skdata.astronaut(), cv2.COLOR_RGB2BGR)
        mock_cap = mock.MagicMock()
        mock_cap.isOpened.return_value = True
        mock_cap.get.return_value = 30.0
        mock_cap.read.side_effect = [
            (True, face_bgr.copy()),
            (True, face_bgr.copy()),
            (False, None),
        ]

        cfg = BaselineConfig(model_path=str(MODEL_FILE), enable_audio=False)
        shown_frames: list[np.ndarray] = []

        with (
            mock.patch("cv2.VideoCapture", return_value=mock_cap),
            mock.patch("cv2.namedWindow") as mock_named,
            mock.patch("cv2.resizeWindow") as mock_resize,
            mock.patch("cv2.getWindowImageRect", return_value=(0, 0, 1280, 720)),
            mock.patch("cv2.imshow", side_effect=lambda _name, img: shown_frames.append(img)),
            mock.patch("cv2.waitKey", side_effect=[ord("f"), ord("q")]),
            mock.patch("cv2.setWindowProperty") as mock_set_prop,
            mock.patch("cv2.getWindowProperty", return_value=1.0),
            mock.patch("cv2.destroyAllWindows"),
        ):
            summary = run_baseline_monitor(
                source=0,
                config=cfg,
                enable_log=False,
                headless=False,
                max_frames=2,
            )

        self.assertEqual(summary.frames_processed, 2)
        self.assertGreaterEqual(summary.faces_detected, 1)
        mock_named.assert_called_once()
        _win_name, flags = mock_named.call_args.args
        self.assertEqual(flags, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
        mock_resize.assert_called_once_with(_win_name, 512, 512)
        # Displayed frame is letterboxed to resized window (720x1280) without stretching 512x512 face
        self.assertEqual(len(shown_frames), 2)
        self.assertEqual(shown_frames[0].shape, (720, 1280, 3))
        # Pressing 'f' toggles fullscreen via WND_PROP_FULLSCREEN
        mock_set_prop.assert_called_once_with(
            _win_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN
        )

    def test_20_recalibration_hotkey_c_resets_temporal_state_cleanly(self) -> None:
        """Verify pressing 'c' starts a fresh calibration without crashing and resets temporal state."""
        face_bgr = cv2.cvtColor(skdata.astronaut(), cv2.COLOR_RGB2BGR)
        mock_cap = mock.MagicMock()
        mock_cap.isOpened.return_value = True
        mock_cap.get.return_value = 30.0
        mock_cap.read.side_effect = [
            (True, face_bgr.copy()),
            (True, face_bgr.copy()),
            (True, face_bgr.copy()),
            (False, None),
        ]

        cfg = BaselineConfig(
            model_path=str(MODEL_FILE),
            enable_audio=False,
            calibration_duration_sec=1.0,
            calibration_min_samples=2,
            calibration_stable_frames=1,
        )

        with (
            mock.patch("cv2.VideoCapture", return_value=mock_cap),
            mock.patch("cv2.namedWindow"),
            mock.patch("cv2.resizeWindow"),
            mock.patch("cv2.getWindowImageRect", return_value=(0, 0, 512, 512)),
            mock.patch("cv2.imshow"),
            mock.patch("cv2.waitKey", side_effect=[ord("c"), 0, ord("q")]),
            mock.patch("cv2.getWindowProperty", return_value=1.0),
            mock.patch("cv2.destroyAllWindows"),
        ):
            summary = run_baseline_monitor(
                source=0,
                config=cfg,
                run_calibration=False,
                enable_log=False,
                headless=False,
                max_frames=3,
            )

        self.assertEqual(summary.frames_processed, 3)
        self.assertIsNotNone(summary.calibration)
        self.assertGreaterEqual(summary.calibration.sample_count, 1)


if __name__ == "__main__":
    unittest.main()
