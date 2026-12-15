"""DMS-HYBRID-03 RED->GREEN robust calibration, HUD state & final freeze manifest tests."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import unittest

import numpy as np

from src.calibration import BaselineCalibrator, CalibrationProgressInfo
from src.config import BaselineConfig
from src.evaluation.external_rgb_adapter import verify_subject_disjoint_split
from src.evaluation.supplementary_rgb_adapter import verify_nitymed_subject_disjoint_split
from src.eye_fusion import HybridFusionConfig
from src.eye_roi import EyeROIConfig
from src.hud import draw_hud
from src.localization import (
    localize_calibration_phase,
    localize_calibration_status,
    resolve_primary_status_vi,
)
from src.temporal_detector import DriverStateSnapshot


class TestDMSHybrid03RobustCalibrationAndFreeze(unittest.TestCase):
    def test_01_microsleep_during_startup_resets_and_recovers_clean_baseline(self) -> None:
        """Reproduces nit_s09_2793: drooping + microsleep >=0.45s during startup resets instead of poisoning."""
        cal = BaselineCalibrator(
            duration_sec=3.0,
            max_duration_sec=10.0,
            min_samples=25,
            multiplier=0.70,
            default_threshold=0.23,
            stable_frames_required=5,
        )
        t = 0.0
        dt = 0.04  # 25 FPS
        # 0.0..2.2s: drowsy drooping eyes (EAR ~ 0.16)
        for _ in range(55):
            self.assertIsNone(cal.add_sample(t, 0.16, 0.16, head_pose=(-5.0, 0.0, 5.0)))
            t += dt

        # 2.2..3.6s: microsleep (EAR = 0.04 < 0.12 for 1.4s >= 0.45s) -> MUST reset & prompt open eyes!
        saw_open_prompt = False
        for _ in range(35):
            self.assertIsNone(cal.add_sample(t, 0.04, 0.04, head_pose=(5.0, 0.0, 5.0)))
            if cal.progress_info(t).phase == "OPEN_EYES_PROMPT":
                saw_open_prompt = True
            t += dt
        self.assertTrue(saw_open_prompt)
        self.assertEqual(cal.sample_count, 0)

        # 3.6..7.2s: driver wakes up and looks straight with true open eyes (EAR = 0.33)
        profile = None
        for _ in range(100):
            res = cal.add_sample(t, 0.33, 0.33, head_pose=(0.0, 0.0, 2.0))
            t += dt
            if res is not None:
                profile = res
                break

        self.assertIsNotNone(profile)
        self.assertTrue(profile.calibrated)
        self.assertFalse(profile.unreliable)
        self.assertGreaterEqual(profile.resets_triggered, 1)
        self.assertAlmostEqual(profile.ear_base_avg, 0.33, places=2)
        self.assertAlmostEqual(profile.ear_threshold, 0.231, places=2)

    def test_02_unreliable_low_base_or_dropout_calibration_rejected_honestly(self) -> None:
        """Squinted/drooping base (<0.14) or poor valid ratio (<0.60) is flagged UNRELIABLE, never fake OK."""
        # Case A: Persistent squinting (EAR = 0.125 throughout) -> LOW_BASE_EAR
        cal_squint = BaselineCalibrator(
            duration_sec=2.0, max_duration_sec=4.0, min_samples=20, multiplier=0.70, default_threshold=0.23
        )
        prof = None
        for i in range(60):
            res = cal_squint.add_sample(i * 0.1, 0.125, 0.125)
            if res is not None:
                prof = res
                break
        self.assertIsNotNone(prof)
        self.assertFalse(prof.calibrated)
        self.assertTrue(prof.unreliable)
        self.assertIn("LOW_BASE_EAR", prof.failure_reason)
        self.assertAlmostEqual(prof.ear_threshold, 0.23, places=4)

        # Case B: Heavy head-turn / low valid ratio (< 0.60) until timeout -> LOW_VALID_RATIO
        cal_noisy = BaselineCalibrator(
            duration_sec=2.0, max_duration_sec=6.0, min_samples=20, multiplier=0.70, default_threshold=0.23, stable_frames_required=5
        )
        prof2 = None
        for i in range(65):
            # Stabilize 5 frames, then alternate valid vs invalid 1:2 (valid_ratio ~ 0.40)
            if i < 5 or i % 3 == 0:
                res = cal_noisy.add_sample(i * 0.1, 0.30, 0.30, head_pose=(0.0, 0.0, 0.0))
            else:
                res = cal_noisy.add_sample(i * 0.1, 0.30, 0.30, head_pose=(0.0, 35.0, 0.0))
            if res is not None:
                prof2 = res
                break
        self.assertIsNotNone(prof2)
        self.assertFalse(prof2.calibrated)
        self.assertTrue(prof2.unreliable)
        self.assertIn("LOW_VALID_RATIO", prof2.failure_reason)

    def test_03_short_normal_blinks_do_not_reset_calibration(self) -> None:
        """Normal 0.15s blinks during calibration do not trigger prolonged-closure reset."""
        cal = BaselineCalibrator(
            duration_sec=3.0, max_duration_sec=10.0, min_samples=25, multiplier=0.70, stable_frames_required=5
        )
        prof = None
        for i in range(95):
            ts = i * 0.04
            # Two normal 4-frame blinks (0.16s < 0.45s) at frames 25..28 and 60..63
            ear = 0.07 if (25 <= i <= 28 or 60 <= i <= 63) else 0.30
            res = cal.add_sample(ts, ear, ear, head_pose=(0.0, 0.0, 0.0))
            if res is not None:
                prof = res
                break
        self.assertIsNotNone(prof)
        self.assertTrue(prof.calibrated)
        self.assertEqual(prof.resets_triggered, 0)
        self.assertAlmostEqual(prof.ear_base_avg, 0.30, places=3)

    def test_04_one_eye_occlusion_and_extreme_head_pose_excluded(self) -> None:
        """Single-eye occlusion asymmetry and extreme head pose are rejected from sample buffer."""
        cal = BaselineCalibrator(
            duration_sec=2.0, max_duration_sec=6.0, min_samples=15, multiplier=0.70, stable_frames_required=3
        )
        # 5 valid open frames to start collection
        for i in range(5):
            cal.add_sample(i * 0.1, 0.30, 0.30, head_pose=(0.0, 0.0, 0.0))
        before = cal.sample_count
        # 1) Severe one-eye occlusion (0.30 vs 0.12 -> ratio 0.40 < 0.60, diff 0.18 > 0.10)
        cal.add_sample(0.5, 0.30, 0.12, head_pose=(0.0, 0.0, 0.0))
        # 2) Extreme yaw=35 deg
        cal.add_sample(0.6, 0.30, 0.30, head_pose=(0.0, 35.0, 0.0))
        # 3) Extreme pitch=-30 deg
        cal.add_sample(0.7, 0.30, 0.30, head_pose=(-30.0, 0.0, 0.0))
        # 4) Extreme roll=28 deg
        cal.add_sample(0.8, 0.30, 0.30, head_pose=(0.0, 0.0, 28.0))
        self.assertEqual(cal.sample_count, before)

    def test_05_hud_distinguishes_all_six_vietnamese_calibration_states(self) -> None:
        """All 6 required Vietnamese calibration phrases exist and calibrating never shows 'Bình thường'."""
        self.assertEqual(localize_calibration_phase("WAITING_FACE"), "Đang chờ khuôn mặt")
        self.assertEqual(localize_calibration_phase("COLLECTING"), "Đang hiệu chuẩn")
        self.assertEqual(localize_calibration_phase("OPEN_EYES_PROMPT"), "Vui lòng mở mắt tự nhiên")
        self.assertEqual(localize_calibration_phase("EXTENDING"), "Đang kéo dài hiệu chuẩn")
        self.assertEqual(localize_calibration_status("OK", calibrated=True), "Hiệu chuẩn thành công")
        self.assertEqual(localize_calibration_status("UNRELIABLE", calibrated=False), "Hiệu chuẩn không đáng tin cậy")
        self.assertEqual(localize_calibration_status("INSUFFICIENT", calibrated=False), "Chưa đủ dữ liệu hiệu chuẩn")

        badge_cal, sev_cal = resolve_primary_status_vi("TRACKING_OK", 0, "NORMAL", eye_state="OPEN", calibrating=True)
        self.assertEqual(sev_cal, "CALIBRATING")
        self.assertNotIn("Bình thường", badge_cal)

        # Render HUD in OPEN_EYES_PROMPT and UNRELIABLE states cleanly
        snap = DriverStateSnapshot(
            timestamp_sec=2.5, dt_sec=0.04, tracking_status="TRACKING_OK", eye_state="OPEN",
            drowsiness_state="NORMAL", head_state="EXPERIMENTAL_DISABLED", alert_level=0,
            ear_left=0.06, ear_right=0.06, ear_avg=0.06, ear_threshold=0.23, mar=0.2,
            rel_pitch_deg=0.0, rel_yaw_deg=0.0, rel_roll_deg=0.0, observed_closed_sec=0.0,
            closure_evidence_sec=0.0, head_deviation_sec=0.0, tracking_lost_sec=0.0,
            blink_count=0, active_mode="hybrid", ear_eye_state="CLOSED", ear_open_threshold=0.245,
        )
        for info, status in (
            (CalibrationProgressInfo("OPEN_EYES_PROMPT", 0.0, 0, 25, 2.5, 10.0), None),
            (None, "UNRELIABLE"),
            (None, "INSUFFICIENT"),
        ):
            img = np.zeros((480, 640, 3), dtype=np.uint8)
            draw_hud(img, snap, fps=25.0, mar_threshold=0.65, calibration_info=info, calibration_status=status)
            self.assertGreater(int(img.sum()), 0)

    def test_06_final_freeze_manifest_matches_runtime_and_frozen_svm_sha256(self) -> None:
        """Final eye recognition freeze manifest matches canonical runtime config and frozen SHA-256."""
        freeze_path = Path("configs/eye_recognition_freeze.json")
        self.assertTrue(freeze_path.is_file())
        manifest = json.loads(freeze_path.read_text(encoding="utf-8"))

        cfg = BaselineConfig.load(Path("configs/baseline_config.json"))
        roi_cfg = EyeROIConfig(padding_scale=cfg.roi_padding_scale, enable_roll_alignment=cfg.roi_enable_roll_alignment)
        hyb_cfg = HybridFusionConfig(
            policy=cfg.hybrid_policy,
            deep_ear_ratio=cfg.hybrid_deep_ear_ratio,
            svm_open_veto_margin=cfg.hybrid_svm_open_veto_margin,
        )

        expected_sha = "db0c26d84066fb596d2fc1bd28a849b31c27937d29279ab20f3a3650d5b136b5"
        self.assertEqual(manifest["frozen_svm"]["model_sha256"], expected_sha)
        model_path = Path(manifest["frozen_svm"]["model_path"])
        if model_path.is_file():
            actual_sha = hashlib.sha256(model_path.read_bytes()).hexdigest().lower()
            self.assertEqual(actual_sha, expected_sha)

        self.assertEqual(manifest["eye_roi"]["padding_scale"], roi_cfg.padding_scale)
        self.assertEqual(manifest["eye_roi"]["enable_roll_alignment"], roi_cfg.enable_roll_alignment)
        self.assertEqual(manifest["hybrid_fusion"]["policy"], hyb_cfg.policy)
        self.assertEqual(manifest["hybrid_fusion"]["deep_ear_ratio"], hyb_cfg.deep_ear_ratio)
        self.assertEqual(manifest["hybrid_fusion"]["svm_open_veto_margin"], hyb_cfg.svm_open_veto_margin)
        self.assertEqual(manifest["temporal_detector"]["prolonged_closure_sec"], cfg.prolonged_closure_sec)
        self.assertEqual(manifest["temporal_detector"]["drowsiness_warning_sec"], cfg.drowsiness_warning_sec)
        self.assertEqual(manifest["temporal_detector"]["severe_drowsiness_sec"], cfg.severe_drowsiness_sec)
        self.assertEqual(manifest["temporal_detector"]["recovery_open_sec"], cfg.recovery_open_sec)
        self.assertTrue(verify_subject_disjoint_split()["disjoint_ok"])
        self.assertTrue(verify_nitymed_subject_disjoint_split()["disjoint_ok"])
        self.assertEqual(manifest["locked_test_status"], "LOCKED_PENDING_PROJECT_LEAD_APPROVAL")


if __name__ == "__main__":
    unittest.main()
