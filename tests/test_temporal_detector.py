"""Unit tests for time-based DriverTemporalAnalyzer and AlertSystem.

Covers mandatory checks #10, #11, #12, #13, plus R01/R02/R03/R05 and non-blocking alert tests.
"""

from __future__ import annotations

import math
import time
import unittest
from unittest import mock

import numpy as np

from src.alert_system import AlertSystem
from src.config import BaselineConfig
from src.temporal_detector import DriverTemporalAnalyzer, FrameMetricsInput


class TestTemporalDetector(unittest.TestCase):
    """Tests #10, #11, #12, #13 and R01-R05 invariants."""

    def _make_config(self) -> BaselineConfig:
        return BaselineConfig(
            ear_threshold_default=0.23,
            ear_hysteresis_margin=0.02,
            prolonged_closure_sec=1.2,
            drowsiness_warning_sec=2.0,
            evidence_decay_open_rate=2.0,
            evidence_decay_lost_rate=1.0,
            tracking_lost_grace_sec=0.3,
            max_dt_sec=0.25,
            enable_head_pose_warning=False,
        )

    def test_10_short_blink_does_not_trigger_prolonged_alert(self) -> None:
        cfg = self._make_config()
        # Verify at both 30 FPS and 10 FPS to confirm FPS-independence
        for fps in (30.0, 10.0):
            analyzer = DriverTemporalAnalyzer(cfg)
            dt = 1.0 / fps
            t = 0.0
            last_snap = None
            for _ in range(int(3.0 * fps)):
                # Natural 0.25s blink between t=1.0s and t=1.25s
                ear = 0.12 if (1.0 <= t <= 1.25) else 0.31
                last_snap = analyzer.update(
                    FrameMetricsInput(timestamp_sec=t, has_face=True, ear_left=ear, ear_right=ear)
                )
                self.assertEqual(last_snap.drowsiness_state, "NORMAL")
                self.assertEqual(last_snap.alert_level, 0)
                t += dt

            self.assertIsNotNone(last_snap)
            self.assertEqual(last_snap.blink_count, 1)

    def test_11_prolonged_closure_triggers_configured_warnings(self) -> None:
        cfg = self._make_config()
        for fps in (30.0, 10.0):
            analyzer = DriverTemporalAnalyzer(cfg)
            dt = 1.0 / fps
            states_seen: list[str] = []

            # 0.5s open, then 2.4s closed
            t = 0.0
            for _ in range(int(2.9 * fps)):
                ear = 0.32 if t < 0.5 else 0.11
                snap = analyzer.update(
                    FrameMetricsInput(timestamp_sec=t, has_face=True, ear_left=ear, ear_right=ear)
                )
                states_seen.append(snap.drowsiness_state)
                t += dt

            self.assertIn("PROLONGED_EYE_CLOSURE", states_seen)
            self.assertIn("DROWSINESS_WARNING", states_seen)
            self.assertEqual(states_seen[-1], "DROWSINESS_WARNING")

    def test_12_tracking_gap_not_added_to_eye_closure_time(self) -> None:
        cfg = self._make_config()
        analyzer = DriverTemporalAnalyzer(cfg)

        # Open briefly, then closed for 0.8s (below 1.2s prolonged threshold)
        t = 0.0
        for _ in range(5):
            analyzer.update(FrameMetricsInput(timestamp_sec=t, has_face=True, ear_left=0.31, ear_right=0.31))
            t += 0.1
        for _ in range(8):
            snap_closed = analyzer.update(
                FrameMetricsInput(timestamp_sec=t, has_face=True, ear_left=0.12, ear_right=0.12)
            )
            t += 0.1

        evidence_before_gap = snap_closed.closure_evidence_sec
        self.assertGreater(evidence_before_gap, 0.7)
        self.assertLess(evidence_before_gap, cfg.prolonged_closure_sec)

        # Tracking lost for 2.0 seconds: MUST NOT add time to closure or trigger warning
        for _ in range(20):
            snap_lost = analyzer.update(FrameMetricsInput(timestamp_sec=t, has_face=False))
            self.assertEqual(snap_lost.tracking_status, "TRACKING_LOST")
            self.assertEqual(snap_lost.eye_state, "UNKNOWN")
            self.assertEqual(snap_lost.observed_closed_sec, 0.0)
            self.assertLessEqual(snap_lost.closure_evidence_sec, evidence_before_gap + 1e-9)
            self.assertEqual(snap_lost.drowsiness_state, "NORMAL")
            self.assertEqual(snap_lost.alert_level, 0)
            t += 0.1

        # After 2.0s tracking lost (> 0.3s grace), evidence must have decayed back to 0.0
        self.assertEqual(snap_lost.closure_evidence_sec, 0.0)

    def test_13_invalid_timestamps_and_large_dt_clamping(self) -> None:
        cfg = self._make_config()
        analyzer = DriverTemporalAnalyzer(cfg)

        with self.assertRaises(ValueError):
            analyzer.update(FrameMetricsInput(timestamp_sec=-0.1, has_face=True, ear_left=0.3, ear_right=0.3))
        with self.assertRaises(ValueError):
            analyzer.update(FrameMetricsInput(timestamp_sec=math.nan, has_face=True, ear_left=0.3, ear_right=0.3))

        # Normal start at t=1.0s
        analyzer.update(FrameMetricsInput(timestamp_sec=1.0, has_face=True, ear_left=0.12, ear_right=0.12))

        # Decreasing timestamp must raise ValueError
        with self.assertRaises(ValueError):
            analyzer.update(FrameMetricsInput(timestamp_sec=0.9, has_face=True, ear_left=0.12, ear_right=0.12))

        # Large jump (e.g. 5.0s OS freeze) must be clamped to max_dt_sec (0.25s) so it does not trigger fake warning
        snap = analyzer.update(FrameMetricsInput(timestamp_sec=6.0, has_face=True, ear_left=0.12, ear_right=0.12))
        self.assertAlmostEqual(snap.dt_sec, cfg.max_dt_sec, places=6)
        self.assertAlmostEqual(snap.observed_closed_sec, cfg.max_dt_sec, places=6)
        self.assertEqual(snap.drowsiness_state, "NORMAL")

    def test_head_pose_single_frame_never_alerts_and_respects_r01_r05(self) -> None:
        # Disabled by default -> EXPERIMENTAL_DISABLED
        cfg_default = self._make_config()
        analyzer_default = DriverTemporalAnalyzer(cfg_default)
        snap = analyzer_default.update(
            FrameMetricsInput(
                timestamp_sec=0.0,
                has_face=True,
                ear_left=0.32,
                ear_right=0.32,
                pitch_deg=0.0,
                yaw_deg=45.0,
                roll_deg=0.0,
            )
        )
        self.assertEqual(snap.head_state, "EXPERIMENTAL_DISABLED")
        self.assertEqual(snap.alert_level, 0)

        # Even when experimental head-pose warning is enabled, 1 frame turn must NOT alert
        cfg_exp = self._make_config()
        cfg_exp.enable_head_pose_warning = True
        analyzer_exp = DriverTemporalAnalyzer(cfg_exp, neutral_head_pose=(5.0, 10.0, 0.0))
        analyzer_exp.update(
            FrameMetricsInput(timestamp_sec=0.0, has_face=True, ear_left=0.32, ear_right=0.32, pitch_deg=5.0, yaw_deg=10.0, roll_deg=0.0)
        )
        snap_1f = analyzer_exp.update(
            FrameMetricsInput(timestamp_sec=0.1, has_face=True, ear_left=0.32, ear_right=0.32, pitch_deg=5.0, yaw_deg=55.0, roll_deg=0.0)
        )
        self.assertEqual(snap_1f.head_state, "NORMAL")
        self.assertEqual(snap_1f.eye_state, "OPEN")
        self.assertEqual(snap_1f.alert_level, 0)

    def test_alert_system_non_blocking_and_priority_escalation(self) -> None:
        fake_now = [10.0]
        alerter = AlertSystem(cooldown_sec=2.0, enable_audio=False, clock=lambda: fake_now[0])

        t0 = time.perf_counter()
        self.assertTrue(alerter.trigger(1))
        # Same level within cooldown is suppressed
        fake_now[0] = 10.5
        self.assertFalse(alerter.trigger(1))
        # Higher priority level (1 -> 2) escalates immediately bypassing cooldown
        fake_now[0] = 10.6
        self.assertTrue(alerter.trigger(2))
        elapsed = time.perf_counter() - t0
        self.assertLess(elapsed, 0.05)
        alerter.close()

    def test_alert_system_sounddevice_ndarray_tone_no_ambiguous_truth_value(self) -> None:
        """Regression test for DMS-BASE-02: np.ndarray in `or` caused ValueError on alert."""
        fake_now = [10.0]
        fake_sd = mock.MagicMock()
        fake_sd.query_devices.return_value = [{"name": "Mock Speaker"}]

        with mock.patch.dict("sys.modules", {"sounddevice": fake_sd}):
            alerter = AlertSystem(cooldown_sec=2.0, enable_audio=True, clock=lambda: fake_now[0])
            self.assertEqual(alerter.backend_name, "sounddevice")

            # Trigger level 1 (PROLONGED_EYE_CLOSURE) — previously crashed with ambiguous truth ValueError
            self.assertTrue(alerter.trigger(1))
            alerter.flush_pending_audio()
            self.assertEqual(fake_sd.play.call_count, 1)
            wave1 = fake_sd.play.call_args_list[0].args[0]
            self.assertIsInstance(wave1, np.ndarray)
            self.assertEqual(wave1.shape, (9702,))
            self.assertFalse(fake_sd.play.call_args_list[0].kwargs["blocking"])

            # Escalate to level 2 (DROWSINESS_WARNING)
            fake_now[0] = 10.5
            self.assertTrue(alerter.trigger(2))
            alerter.flush_pending_audio()
            self.assertEqual(fake_sd.play.call_count, 2)
            wave2 = fake_sd.play.call_args_list[1].args[0]
            self.assertIsInstance(wave2, np.ndarray)
            self.assertEqual(wave2.shape, (18522,))

            # Unknown level falls back cleanly to level 1 waveform
            fake_now[0] = 15.0
            self.assertTrue(alerter.trigger(99))
            alerter.flush_pending_audio()
            self.assertEqual(fake_sd.play.call_count, 3)
            wave_fb = fake_sd.play.call_args_list[2].args[0]
            self.assertEqual(wave_fb.shape, (9702,))

            alerter.close()

    def test_sustained_black_frame_distinct_from_no_face_and_preserves_r03(self) -> None:
        cfg = self._make_config()
        cfg.black_frame_duration_sec = 1.0
        analyzer = DriverTemporalAnalyzer(cfg)

        # Normal bright/textured frame without face -> TRACKING_LOST (never CAMERA_BLACK_FRAME)
        t = 0.0
        for _ in range(15):
            snap = analyzer.update(
                FrameMetricsInput(timestamp_sec=t, has_face=False, is_black_frame=False)
            )
            self.assertEqual(snap.tracking_status, "TRACKING_LOST")
            self.assertEqual(snap.eye_state, "UNKNOWN")
            self.assertEqual(snap.observed_closed_sec, 0.0)
            t += 0.1

        # Sustained black frames for >= 1.0s -> transitions to CAMERA_BLACK_FRAME, still R03 safe
        statuses = []
        for _ in range(13):
            snap = analyzer.update(
                FrameMetricsInput(timestamp_sec=t, has_face=False, is_black_frame=True)
            )
            statuses.append(snap.tracking_status)
            self.assertEqual(snap.eye_state, "UNKNOWN")
            self.assertEqual(snap.observed_closed_sec, 0.0)
            self.assertEqual(snap.closure_evidence_sec, 0.0)
            self.assertEqual(snap.drowsiness_state, "NORMAL")
            t += 0.1

        self.assertEqual(statuses[-1], "CAMERA_BLACK_FRAME")

        # Recovery when camera returns a valid face frame
        snap_rec = analyzer.update(
            FrameMetricsInput(
                timestamp_sec=t, has_face=True, ear_left=0.31, ear_right=0.31, is_black_frame=False
            )
        )
        self.assertEqual(snap_rec.tracking_status, "TRACKING_OK")
        self.assertEqual(snap_rec.eye_state, "OPEN")


if __name__ == "__main__":
    unittest.main()
