"""Comprehensive RED->GREEN regression tests for DMS-POSE-01 (Head Pose, Distraction & Arbitration)."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

from src.alert_system import AlertSystem, HEAD_DISTRACTION_AUDIO_KEY, alert_priority_rank
from src.config import BaselineConfig
from src.head_pose import (
    AlertArbitrator,
    HeadDistractionAnalyzer,
    HeadPoseCalibrator,
    HeadPoseConfig,
    HeadPoseMeasurement,
    extract_head_pose_from_matrix,
    rotation_matrix_from_driver_angles,
)
from src.hud import draw_hud
from src.localization import localize_head_orientation, localize_head_state
from src.pipeline import run_baseline_monitor
from src.session_logger import SessionLogger
from src.temporal_detector import DriverStateSnapshot


class _MockSD:
    def __init__(self) -> None:
        self.events: list[tuple[str, int | None]] = []

    def query_devices(self):
        return [{"name": "MockAudio"}]

    def play(self, wave, samplerate=44100, blocking=False):
        self.events.append(("play", int(wave.size)))

    def stop(self):
        self.events.append(("stop", None))


def _meas(p: float, y: float, r: float) -> HeadPoseMeasurement:
    return HeadPoseMeasurement(p, y, r, True, "transform_matrix", "OK")


class TestDMSPose01HeadPoseAndArbitration(unittest.TestCase):
    """Covers DMS-POSE-01 Section 9 mandatory tests + frozen eye integrity/parity."""

    def test_01_synthetic_3d_rotation_roundtrip_sign_conventions_and_mirroring(self) -> None:
        cases = [
            (0.0, 0.0, 0.0),
            (22.0, 0.0, 0.0),    # HEAD_UP
            (-20.0, 0.0, 0.0),   # HEAD_DOWN
            (0.0, 32.0, 0.0),    # HEAD_RIGHT
            (0.0, -32.0, 0.0),   # HEAD_LEFT
            (0.0, 0.0, 26.0),    # HEAD_TILT right ear down
            (0.0, 0.0, -26.0),   # HEAD_TILT left ear down
            (-15.0, 28.0, -12.0),
        ]
        for p, y, r in cases:
            mat = rotation_matrix_from_driver_angles(p, y, r)
            m_raw = extract_head_pose_from_matrix(mat, is_mirrored_input=False)
            self.assertTrue(m_raw.valid)
            self.assertAlmostEqual(m_raw.pitch_deg, p, places=2)
            self.assertAlmostEqual(m_raw.yaw_deg, y, places=2)
            self.assertAlmostEqual(m_raw.roll_deg, r, places=2)

            # Mirrored input flips yaw and roll while preserving pitch
            m_mir = extract_head_pose_from_matrix(mat, is_mirrored_input=True)
            self.assertTrue(m_mir.valid)
            self.assertAlmostEqual(m_mir.pitch_deg, p, places=2)
            self.assertAlmostEqual(m_mir.yaw_deg, -y, places=2)
            self.assertAlmostEqual(m_mir.roll_deg, -r, places=2)

    def test_02_invalid_matrix_nan_reflection_and_outlier_rejected(self) -> None:
        self.assertFalse(extract_head_pose_from_matrix(None).valid)

        bad_nan = np.eye(4, dtype=np.float64)
        bad_nan[0, 1] = np.nan
        self.assertEqual(extract_head_pose_from_matrix(bad_nan).reason_code, "INVALID_MATRIX")

        # Reflection matrix (det = -1) rejected as NON_ORTHOGONAL
        refl = np.eye(4, dtype=np.float64)
        refl[0, 0] = -1.0
        self.assertEqual(extract_head_pose_from_matrix(refl).reason_code, "NON_ORTHOGONAL")

        # Sheared non-orthogonal matrix rejected
        sheared = np.eye(4, dtype=np.float64)
        sheared[0, 1] = 0.8
        self.assertEqual(extract_head_pose_from_matrix(sheared).reason_code, "NON_ORTHOGONAL")

        # Extreme > 89 deg outlier rejected
        extreme = rotation_matrix_from_driver_angles(0.0, 95.0, 0.0)
        out = extract_head_pose_from_matrix(extreme, max_valid_abs_angle_deg=89.0)
        self.assertFalse(out.valid)

    def test_03_independent_neutral_calibration_compensates_off_center_camera_and_rejects_unstable(self) -> None:
        cfg = HeadPoseConfig(enable_warning=True, cal_duration_sec=2.0, cal_min_samples=15, cal_stable_frames=3)
        cal = HeadPoseCalibrator(cfg)
        # Camera mounted slightly off-center: driver's neutral is pitch=-8, yaw=+12, roll=+3
        prof = None
        for i in range(80):
            ts = i * 0.05
            prof = cal.add_sample(ts, _meas(-8.0, 12.0, 3.0))
            if prof is not None:
                break
        self.assertIsNotNone(prof)
        assert prof is not None
        self.assertTrue(prof.calibrated)
        self.assertAlmostEqual(prof.neutral_pitch_deg, -8.0, places=1)
        self.assertAlmostEqual(prof.neutral_yaw_deg, 12.0, places=1)

        # Unstable wild head swinging during calibration -> rejected as UNRELIABLE
        cal_bad = HeadPoseCalibrator(cfg)
        prof_bad = None
        for i in range(250):
            ts = i * 0.05
            yaw = 25.0 if (i % 2 == 0) else -25.0
            prof_bad = cal_bad.add_sample(ts, _meas(0.0, yaw, 0.0))
            if prof_bad is not None:
                break
        self.assertIsNotNone(prof_bad)
        assert prof_bad is not None
        self.assertFalse(prof_bad.calibrated)
        self.assertTrue(prof_bad.unreliable)

    def test_04_brief_turn_no_alert_sustained_turn_alerts_and_recovery_clears(self) -> None:
        cfg = HeadPoseConfig(
            enable_warning=True,
            yaw_threshold_deg=30.0,
            distraction_duration_sec=2.0,
            recovery_forward_sec=0.5,
            ema_alpha=1.0,
        )
        an = HeadDistractionAnalyzer(cfg, neutral_pose=(-5.0, 10.0, 0.0))

        # 1. Brief 1.0s right glance (rel_yaw = +35 deg) -> NO alert
        ts = 0.0
        for _ in range(25):  # 1.0s @ 25Hz
            snap = an.update(ts, _meas(-5.0, 45.0, 0.0))
            self.assertEqual(snap.head_orientation, "HEAD_RIGHT")
            self.assertEqual(snap.head_state, "NORMAL")
            self.assertFalse(snap.distraction_active)
            ts += 0.04

        # Return forward for 0.6s -> deviation resets
        for _ in range(16):
            snap = an.update(ts, _meas(-5.0, 10.0, 0.0))
            ts += 0.04
        self.assertAlmostEqual(snap.head_deviation_sec, 0.0, places=3)

        # 2. Sustained 2.4s left turn (rel_yaw = -36 deg) -> triggers DISTRACTION_WARNING (1 episode)
        alerted = False
        for _ in range(60):
            snap = an.update(ts, _meas(-5.0, -26.0, 0.0))
            if snap.distraction_active:
                alerted = True
                self.assertEqual(snap.head_state, "DISTRACTION_WARNING")
                self.assertEqual(snap.head_orientation, "HEAD_LEFT")
            ts += 0.04
        self.assertTrue(alerted)
        self.assertEqual(snap.distraction_episode_count, 1)
        # Neutral pose MUST NOT have drifted during the long left turn
        self.assertEqual(an.neutral_yaw, 10.0)

        # 3. Stable FORWARD for 0.6s -> recovery confirmed, clears distraction
        for _ in range(16):
            snap = an.update(ts, _meas(-5.0, 10.0, 0.0))
            ts += 0.04
        self.assertEqual(snap.head_state, "NORMAL")
        self.assertFalse(snap.distraction_active)
        self.assertEqual(snap.distraction_episode_count, 1)

    def test_05_roll_only_head_tilt_never_alerts_distraction_by_default(self) -> None:
        cfg = HeadPoseConfig(enable_warning=True, roll_threshold_deg=25.0, distraction_duration_sec=1.5, ema_alpha=1.0)
        self.assertFalse(cfg.roll_triggers_distraction)
        an = HeadDistractionAnalyzer(cfg)
        for i in range(100):  # 4.0s of 32 deg head tilt
            snap = an.update(i * 0.04, _meas(0.0, 0.0, 32.0))
            self.assertEqual(snap.head_orientation, "HEAD_TILT")
            self.assertEqual(snap.head_state, "NORMAL")
            self.assertFalse(snap.distraction_active)
        self.assertEqual(snap.distraction_episode_count, 0)

    def test_06_tracking_loss_and_unknown_never_accumulate_and_never_normal(self) -> None:
        cfg = HeadPoseConfig(enable_warning=True, distraction_duration_sec=2.0, ema_alpha=1.0)
        an = HeadDistractionAnalyzer(cfg)
        ts = 0.0
        # 1.0s turned down
        for _ in range(25):
            snap = an.update(ts, _meas(-26.0, 0.0, 0.0))
            ts += 0.04
        dev_before_loss = snap.head_deviation_sec
        self.assertGreater(dev_before_loss, 0.8)

        # 1.5s tracking lost / invalid -> NEVER increases head_deviation_sec, head_state == UNKNOWN (not NORMAL)
        for _ in range(38):
            snap = an.update(ts, None)
            self.assertEqual(snap.head_orientation, "UNKNOWN")
            self.assertEqual(snap.head_state, "UNKNOWN")
            self.assertLessEqual(snap.head_deviation_sec, dev_before_loss + 1e-6)
            self.assertFalse(snap.distraction_active)
            ts += 0.04
        self.assertEqual(snap.head_deviation_sec, 0.0)

    def test_07_unified_alert_arbitration_single_worker_and_independent_recovery(self) -> None:
        # Verify deterministic arbitration rules
        self.assertEqual(AlertArbitrator.arbitrate(0, False).active_source, "NONE")
        self.assertEqual(AlertArbitrator.arbitrate(0, True).audio_level, HEAD_DISTRACTION_AUDIO_KEY)
        self.assertEqual(AlertArbitrator.arbitrate(1, True).active_source, "EYE")
        self.assertEqual(AlertArbitrator.arbitrate(1, True).audio_level, 1)
        self.assertEqual(AlertArbitrator.arbitrate(3, True).audio_level, 3)

        # Verify strict priority ranking in single-worker AlertSystem (no overlapping audio, 1 worker)
        self.assertGreater(alert_priority_rank(1), alert_priority_rank(HEAD_DISTRACTION_AUDIO_KEY))
        now = [0.0]
        mock_sd = _MockSD()
        with mock.patch.dict(sys.modules, {"sounddevice": mock_sd}):
            alerter = AlertSystem(enable_audio=True, clock=lambda: now[0], config=BaselineConfig())
        try:
            self.assertEqual(alerter.workers_created, 1)
            # 1. Head distraction triggers chime
            self.assertTrue(alerter.trigger(HEAD_DISTRACTION_AUDIO_KEY))
            alerter.flush_pending_audio()
            # 2. Eye L2 arrives while Head chime active -> immediately interrupts & escalates (no cooldown delay!)
            now[0] += 0.2
            self.assertTrue(alerter.trigger(2))
            alerter.flush_pending_audio()
            self.assertIn(("stop", None), mock_sd.events)
            self.assertEqual(alerter.current_level, 2)
            # 3. Eye L2 recovers while Head distraction still active -> transitions cleanly to HEAD (does not clear!)
            arb_after_eye_rec = AlertArbitrator.arbitrate(eye_alert_level=0, head_alert_active=True)
            self.assertEqual(arb_after_eye_rec.active_source, "HEAD")
            now[0] += 3.5
            self.assertTrue(alerter.trigger(arb_after_eye_rec.audio_level))
            alerter.flush_pending_audio()
            self.assertEqual(alerter.current_level, HEAD_DISTRACTION_AUDIO_KEY)
            self.assertEqual(alerter.workers_created, 1)
        finally:
            alerter.close()

    def test_08_hud_and_session_logger_render_and_preserve_backward_compat(self) -> None:
        for ori in ("CALIBRATING", "FORWARD", "HEAD_LEFT", "HEAD_RIGHT", "HEAD_DOWN", "HEAD_UP", "HEAD_TILT", "UNKNOWN"):
            self.assertTrue(len(localize_head_orientation(ori)) > 0)
        self.assertIn("mất tập trung", localize_head_state("DISTRACTION_WARNING").lower())

        an = HeadDistractionAnalyzer(HeadPoseConfig(enable_warning=True, ema_alpha=1.0))
        hsnap = an.update(0.0, _meas(-24.0, 5.0, 2.0))
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        snap = DriverStateSnapshot(
            timestamp_sec=1.0,
            dt_sec=0.04,
            tracking_status="TRACKING_OK",
            eye_state="OPEN",
            drowsiness_state="NORMAL",
            head_state=hsnap.head_state,
            alert_level=0,
            ear_left=0.28,
            ear_right=0.29,
            ear_avg=0.285,
            ear_threshold=0.20,
            mar=0.20,
            rel_pitch_deg=hsnap.rel_pitch_deg,
            rel_yaw_deg=hsnap.rel_yaw_deg,
            rel_roll_deg=hsnap.rel_roll_deg,
            observed_closed_sec=0.0,
            closure_evidence_sec=0.0,
            head_deviation_sec=hsnap.head_deviation_sec,
            tracking_lost_sec=0.0,
            blink_count=0,
        )
        draw_hud(img, snap, fps=30.0, mar_threshold=0.65, head_pose_snapshot=hsnap)
        self.assertGreater(int(img.sum()), 0)

        with tempfile.TemporaryDirectory() as tmp:
            with SessionLogger(log_dir=tmp, log_interval_sec=0.0) as sl:
                sl.log_snapshot(
                    snap,
                    source_ts_ms=1000,
                    fps=30.0,
                    force=True,
                    head_orientation=hsnap.head_orientation,
                    head_cal_status="OK",
                    alert_source="NONE",
                    head_distraction_episodes=0,
                )
            with open(sl.filepath, "r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["head_orientation"], "HEAD_DOWN")
            self.assertEqual(rows[0]["head_cal_status"], "OK")
            self.assertEqual(rows[0]["alert_source"], "NONE")
            self.assertIn("ear_avg", rows[0])

    def test_09_frozen_eye_modules_checksums_and_eye_behavior_parity(self) -> None:
        # Verify ALL frozen eye modules & model SHA-256 remain 100% untouched
        expected_frozen = {
            "configs/eye_recognition_freeze.json": "d44898391c27b5e595d4984701cb6841653c3454184dc111ad31b1be361262e3",
            "configs/baseline_config.json": "64c1fdc096212a08d6aeaffc824ba9f94583b6c4ca3f16c206a24cee19d7859b",
            "models/eye_state_svm.joblib": "db0c26d84066fb596d2fc1bd28a849b31c27937d29279ab20f3a3650d5b136b5",
            "src/eye_roi.py": "61ac18232588d497f36e2aebff7316a481999da7b122fcce8f3679381e5edc38",
            "src/eye_preprocessing.py": "5966aae2d5a23c9e82da5ea7333923d31260f107d286428ebf7798928c10680b",
            "src/calibration.py": "be13601ccbbb026cd999556f040e0092c5ec1ee3bb854d1243a73baec0869f02",
            "src/eye_fusion.py": "7ed53dfd33e6ce585a25ca881b23b57d2553e5eb31ffd34201e5eb27cec5806d",
            "src/temporal_detector.py": "189f4b5800d9a1dce26e413cf469258f2dd2aa9a1b47ce8073f17205fb16ce3e",
            "src/svm_eye_classifier.py": "b8c0b4a7caef6a68761b24424c9fbd02b9691975716837ef68f5b4532705c937",
        }
        for rel, exp_sha in expected_frozen.items():
            actual = hashlib.sha256(Path(rel).read_bytes()).hexdigest()
            self.assertEqual(actual, exp_sha, f"Frozen eye component modified unexpectedly: {rel}")

        # Verify head_pose_freeze.json exists & matches P2 defaults
        hp_freeze = json.loads(Path("configs/head_pose_freeze.json").read_text(encoding="utf-8"))
        self.assertEqual(hp_freeze["selected_candidate"], "P2_moderate_y30_p20_d2p0")

        # Verify exact eye-behavior parity on real public video with head pose warning OFF vs ON
        sample_vid = Path("data/external_rgb/eyeblink8/eyeblink8/8/27122013_151644_cam.avi")
        if sample_vid.is_file():
            cfg_off = BaselineConfig.load("configs/baseline_config.json")
            cfg_off.enable_audio = False
            cfg_off.enable_head_pose_warning = False
            cfg_on = BaselineConfig.load("configs/baseline_config.json")
            cfg_on.enable_audio = False
            cfg_on.enable_head_pose_warning = True

            s_off = run_baseline_monitor(str(sample_vid), config=cfg_off, run_calibration=True, enable_log=False, headless=True, max_frames=120, mode="hybrid")
            s_on = run_baseline_monitor(str(sample_vid), config=cfg_on, run_calibration=True, enable_log=False, headless=True, max_frames=120, mode="hybrid")
            self.assertEqual(s_off.faces_detected, s_on.faces_detected)
            self.assertEqual(s_off.blink_count, s_on.blink_count)
            self.assertEqual(s_off.episode_count, s_on.episode_count)
            self.assertEqual(s_off.prolonged_closure_events, s_on.prolonged_closure_events)
            self.assertEqual(s_off.calibration.ear_threshold, s_on.calibration.ear_threshold)


if __name__ == "__main__":
    unittest.main()
