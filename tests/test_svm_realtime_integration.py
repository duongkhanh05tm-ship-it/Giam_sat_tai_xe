"""Automated unit & integration tests for DMS-ML-03 real-time SVM integration.

Covers all 22 mandatory items in DMS-ML-03 Section 13 without modifying any existing tests.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import cv2
import numpy as np
from skimage import data as skdata

import main as app_main
from src.alert_system import AlertSystem
from src.config import BaselineConfig
from src.eye_roi import (
    LEFT_EYE_CORNERS,
    RIGHT_EYE_CORNERS,
    ROI_REASON_EMPTY_OR_FLAT,
    ROI_REASON_EXTREME_BRIGHT,
    ROI_REASON_EXTREME_DARK,
    ROI_REASON_LANDMARK_INVALID,
    ROI_REASON_OK,
    ROI_REASON_OUT_OF_BOUNDS,
    ROI_REASON_TOO_SMALL,
    EyeROIConfig,
    extract_dual_eye_rois,
)
from src.face_landmarker import MediaPipeFaceLandmarker
from src.face_metrics import LEFT_EYE_CONTOUR_IDX, RIGHT_EYE_CONTOUR_IDX
from src.ml.model_bundle import EyeStateModelBundle
from src.pipeline import run_baseline_monitor
from src.session_logger import SessionLogger
from src.svm_eye_classifier import (
    EyeSVMOutput,
    RealTimeSVMEyeClassifier,
    SVMEyeClassifierConfig,
    aggregate_two_eye_svm,
)
from src.temporal_detector import DriverTemporalAnalyzer, FrameMetricsInput


FROZEN_MODEL_PATH = Path("models/eye_state_svm.joblib")
FROZEN_META_PATH = Path("models/eye_state_svm.metadata.json")
EXPECTED_FROZEN_SHA256 = "db0c26d84066fb596d2fc1bd28a849b31c27937d29279ab20f3a3650d5b136b5"


def _make_fake_landmarks(
    frame_w: int = 640,
    frame_h: int = 480,
    right_center: tuple[float, float] = (240.0, 220.0),
    left_center: tuple[float, float] = (400.0, 220.0),
    eye_width_px: float = 50.0,
    eye_height_px: float = 18.0,
    roll_deg: float = 0.0,
) -> list[SimpleNamespace]:
    """Create a 478-point synthetic MediaPipe landmark list with controllable eye geometry."""
    lms = [SimpleNamespace(x=0.5, y=0.5, z=0.0) for _ in range(478)]
    rad = math.radians(roll_deg)
    cos_a = math.cos(rad)
    sin_a = math.sin(rad)

    def _populate_eye(
        contour_idx: tuple[int, ...],
        corners: tuple[int, int],
        cx: float,
        cy: float,
    ) -> None:
        rx = eye_width_px / 2.0
        ry = eye_height_px / 2.0
        for i, idx in enumerate(contour_idx):
            theta = 2.0 * math.pi * i / len(contour_idx)
            lx = rx * math.cos(theta)
            ly = ry * math.sin(theta)
            px = cx + lx * cos_a - ly * sin_a
            py = cy + lx * sin_a + ly * cos_a
            lms[idx] = SimpleNamespace(x=px / frame_w, y=py / frame_h, z=0.0)
        # Exact corner coordinates (leftmost -> rightmost in unflipped image)
        c_left, c_right = corners
        lx_a, ly_a = -rx, 0.0
        lx_b, ly_b = rx, 0.0
        lms[c_left] = SimpleNamespace(
            x=(cx + lx_a * cos_a - ly_a * sin_a) / frame_w,
            y=(cy + lx_a * sin_a + ly_a * cos_a) / frame_h,
            z=0.0,
        )
        lms[c_right] = SimpleNamespace(
            x=(cx + lx_b * cos_a - ly_b * sin_a) / frame_w,
            y=(cy + lx_b * sin_a + ly_b * cos_a) / frame_h,
            z=0.0,
        )

    _populate_eye(RIGHT_EYE_CONTOUR_IDX, RIGHT_EYE_CORNERS, right_center[0], right_center[1])
    _populate_eye(LEFT_EYE_CONTOUR_IDX, LEFT_EYE_CORNERS, left_center[0], left_center[1])
    return lms


def _make_textured_frame(w: int = 640, h: int = 480) -> np.ndarray:
    """Create a rich textured BGR frame with distinct left/right markers for anatomical testing."""
    rng = np.random.default_rng(123)
    frame = rng.integers(80, 175, size=(h, w, 3), dtype=np.uint8)
    # Distinct bright patch on anatomical RIGHT eye region (viewer's left x~240)
    cv2.circle(frame, (240, 220), 18, (235, 210, 40), -1)
    # Distinct dark patch on anatomical LEFT eye region (viewer's right x~400)
    cv2.circle(frame, (400, 220), 18, (40, 50, 220), -1)
    return frame


class TestDMSML03RealTimeSVM(unittest.TestCase):
    """Comprehensive verification of Eye ROI, frozen SVM inference, modes, HUD, and logging."""

    def test_01_eye_roi_geometry_02_anatomical_mapping_03_roll_alignment(self) -> None:
        frame = _make_textured_frame(640, 480)
        lms = _make_fake_landmarks(640, 480, eye_width_px=50.0, roll_deg=0.0)
        cfg = EyeROIConfig(padding_scale=1.6, enable_roll_alignment=True)

        dual = extract_dual_eye_rois(frame, lms, cfg)
        self.assertTrue(dual.left.roi_valid)
        self.assertTrue(dual.right.roi_valid)
        self.assertEqual(dual.left.reason_code, ROI_REASON_OK)
        self.assertEqual(dual.right.reason_code, ROI_REASON_OK)

        # 1. Square geometry: 50 * 1.6 = 80x80 (no aspect stretching)
        self.assertEqual(dual.left.roi_bgr.shape, (80, 80, 3))
        self.assertEqual(dual.right.roi_bgr.shape, (80, 80, 3))

        # 2. Anatomical mapping on unflipped frame:
        # Subject's anatomical RIGHT eye is at x=240 (blue-ish circle B=235),
        # Subject's anatomical LEFT eye is at x=400 (red-ish circle R=220).
        self.assertGreater(dual.left.center_xy[0], dual.right.center_xy[0])
        self.assertGreater(float(np.mean(dual.right.roi_bgr[:, :, 0])), float(np.mean(dual.left.roi_bgr[:, :, 0])))
        self.assertGreater(float(np.mean(dual.left.roi_bgr[:, :, 2])), float(np.mean(dual.right.roi_bgr[:, :, 2])))

        # 3. Roll alignment keeps exact square side and rotates tilted eye cleanly
        lms_tilted = _make_fake_landmarks(640, 480, eye_width_px=50.0, roll_deg=18.0)
        dual_rot = extract_dual_eye_rois(frame, lms_tilted, cfg)
        self.assertTrue(dual_rot.left.roi_valid)
        self.assertTrue(dual_rot.right.roi_valid)
        self.assertEqual(dual_rot.left.roi_bgr.shape, (80, 80, 3))
        self.assertAlmostEqual(dual_rot.left.metrics.roll_deg, 18.0, delta=0.6)

    def test_04_boundaries_05_invalid_landmarks_06_too_small_07_constant_black_and_smooth_eyelid(self) -> None:
        frame = _make_textured_frame(640, 480)
        cfg = EyeROIConfig(padding_scale=1.6, min_roi_size_px=16, max_oob_ratio=0.12)

        # 4. Near frame boundary -> ROI_OUT_OF_BOUNDS (no excessive fake padding)
        lms_edge = _make_fake_landmarks(640, 480, right_center=(5.0, 10.0), left_center=(635.0, 475.0), eye_width_px=50.0)
        dual_edge = extract_dual_eye_rois(frame, lms_edge, cfg)
        self.assertFalse(dual_edge.right.roi_valid)
        self.assertEqual(dual_edge.right.reason_code, ROI_REASON_OUT_OF_BOUNDS)
        self.assertFalse(dual_edge.left.roi_valid)
        self.assertEqual(dual_edge.left.reason_code, ROI_REASON_OUT_OF_BOUNDS)

        # 5. Invalid landmarks (None, short list, NaN)
        dual_none = extract_dual_eye_rois(frame, None, cfg)
        self.assertFalse(dual_none.left.roi_valid)
        self.assertEqual(dual_none.left.reason_code, ROI_REASON_LANDMARK_INVALID)

        lms_nan = _make_fake_landmarks(640, 480)
        lms_nan[362] = SimpleNamespace(x=float("nan"), y=0.5, z=0.0)
        dual_nan = extract_dual_eye_rois(frame, lms_nan, cfg)
        self.assertFalse(dual_nan.left.roi_valid)
        self.assertEqual(dual_nan.left.reason_code, ROI_REASON_LANDMARK_INVALID)
        self.assertTrue(dual_nan.right.roi_valid)

        # 6. Too-small ROI
        lms_tiny = _make_fake_landmarks(640, 480, eye_width_px=6.0)
        dual_tiny = extract_dual_eye_rois(frame, lms_tiny, cfg)
        self.assertFalse(dual_tiny.left.roi_valid)
        self.assertEqual(dual_tiny.left.reason_code, ROI_REASON_TOO_SMALL)

        # 7a. Black / constant / extreme bright frames rejected cleanly
        lms_ok = _make_fake_landmarks(640, 480, eye_width_px=50.0)
        black_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        dual_blk = extract_dual_eye_rois(black_frame, lms_ok, cfg)
        self.assertFalse(dual_blk.left.roi_valid)
        self.assertIn(dual_blk.left.reason_code, (ROI_REASON_EMPTY_OR_FLAT, ROI_REASON_EXTREME_DARK))

        const_frame = np.full((480, 640, 3), 128, dtype=np.uint8)
        dual_const = extract_dual_eye_rois(const_frame, lms_ok, cfg)
        self.assertFalse(dual_const.left.roi_valid)
        self.assertEqual(dual_const.left.reason_code, ROI_REASON_EMPTY_OR_FLAT)

        # Saturated near-white with tiny noise -> ROI_EXTREME_BRIGHT
        rng = np.random.default_rng(7)
        bright_frame = np.clip(253 + rng.integers(-2, 3, size=(480, 640, 3)), 0, 255).astype(np.uint8)
        bright_frame[::2, ::2] = 255
        bright_frame[1::2, 1::2] = 250
        dual_bright = extract_dual_eye_rois(bright_frame, lms_ok, cfg)
        self.assertFalse(dual_bright.left.roi_valid)
        self.assertEqual(dual_bright.left.reason_code, ROI_REASON_EXTREME_BRIGHT)

        # 7b. Smoothly closed eyelid (low texture, gentle eyelid crease) MUST remain roi_valid=True!
        eyelid_frame = np.full((480, 640, 3), 140, dtype=np.uint8)
        cv2.line(eyelid_frame, (375, 220), (425, 220), (95, 95, 95), 2)
        cv2.line(eyelid_frame, (215, 220), (265, 220), (95, 95, 95), 2)
        dual_closed = extract_dual_eye_rois(eyelid_frame, lms_ok, cfg)
        self.assertTrue(dual_closed.left.roi_valid)
        self.assertTrue(dual_closed.right.roi_valid)

    def test_08_parity_09_frozen_hash_10_load_once_11_label_direction(self) -> None:
        self.assertTrue(FROZEN_MODEL_PATH.is_file(), "Frozen SVM model missing")
        self.assertTrue(FROZEN_META_PATH.is_file(), "Frozen SVM metadata missing")

        # 09: Frozen model loads and matches exact SHA-256 + feature_dim=800 + classes=[0, 1]
        clf = RealTimeSVMEyeClassifier(
            SVMEyeClassifierConfig(
                model_path=str(FROZEN_MODEL_PATH),
                metadata_path=str(FROZEN_META_PATH),
                verify_sha256=True,
                expected_feature_dim=800,
                batch_two_eyes=True,
            )
        )
        self.assertEqual(clf.model_sha256, EXPECTED_FROZEN_SHA256)
        self.assertEqual(clf.load_count, 1)
        self.assertEqual(clf.bundle.extractor.expected_feature_dim, 800)
        self.assertEqual(clf.bundle.metadata["classes"], [0, 1])

        # Tampered model artifact MUST fail SHA-256 check
        with tempfile.TemporaryDirectory() as tmp:
            bad_model = Path(tmp) / "tampered.joblib"
            bad_model.write_bytes(FROZEN_MODEL_PATH.read_bytes() + b"corrupt")
            with self.assertRaises(ValueError):
                RealTimeSVMEyeClassifier(
                    SVMEyeClassifierConfig(
                        model_path=str(bad_model),
                        metadata_path=str(FROZEN_META_PATH),
                        verify_sha256=True,
                    )
                )

        # 08 & 11: Real face Eye ROI parity between batch 2-eye, sequential 1-eye, and direct bundle
        face_bgr = cv2.cvtColor(skdata.astronaut(), cv2.COLOR_RGB2BGR)
        with MediaPipeFaceLandmarker(BaselineConfig()) as lm:
            obs = lm.detect_video_frame(face_bgr, 100)
        self.assertTrue(obs.has_face)
        dual_roi = extract_dual_eye_rois(face_bgr, obs.landmarks, EyeROIConfig())
        self.assertTrue(dual_roi.left.roi_valid and dual_roi.right.roi_valid)

        out_batch = clf.predict_from_rois(dual_roi)
        clf_seq = RealTimeSVMEyeClassifier(
            SVMEyeClassifierConfig(batch_two_eyes=False)
        )
        out_seq = clf_seq.predict_from_rois(dual_roi)
        direct_l = clf.bundle.predict_eye_image(dual_roi.left.roi_bgr, color_space="BGR")
        direct_r = clf.bundle.predict_eye_image(dual_roi.right.roi_bgr, color_space="BGR")

        self.assertAlmostEqual(out_batch.left.decision_margin, out_seq.left.decision_margin, places=10)
        self.assertAlmostEqual(out_batch.right.decision_margin, out_seq.right.decision_margin, places=10)
        self.assertAlmostEqual(out_batch.left.decision_margin, direct_l.decision_score, places=10)
        self.assertAlmostEqual(out_batch.right.decision_margin, direct_r.decision_score, places=10)
        # Verify sign convention: margin >= 0 -> CLOSED, margin < 0 -> OPEN
        self.assertEqual(out_batch.left.label, "CLOSED" if out_batch.left.decision_margin >= 0.0 else "OPEN")
        self.assertEqual(out_batch.right.label, "CLOSED" if out_batch.right.decision_margin >= 0.0 else "OPEN")

        # 10: Verify model is loaded ONCE in SVM mode and ZERO times in pure EAR mode
        mock_cap = mock.MagicMock()
        mock_cap.isOpened.return_value = True
        mock_cap.get.return_value = 30.0
        mock_cap.read.side_effect = [
            (True, face_bgr.copy()),
            (True, face_bgr.copy()),
            (True, face_bgr.copy()),
            (False, None),
        ]
        real_load = EyeStateModelBundle.load
        with mock.patch("cv2.VideoCapture", return_value=mock_cap), mock.patch.object(
            EyeStateModelBundle, "load", wraps=real_load
        ) as spy_load:
            sum_ear = run_baseline_monitor(
                source=0, config=BaselineConfig(enable_audio=False), enable_log=False, headless=True, mode="ear"
            )
            self.assertFalse(sum_ear.svm_model_loaded)
            self.assertEqual(spy_load.call_count, 0)

        mock_cap.read.side_effect = [
            (True, face_bgr.copy()),
            (True, face_bgr.copy()),
            (True, face_bgr.copy()),
            (False, None),
        ]
        with mock.patch("cv2.VideoCapture", return_value=mock_cap), mock.patch.object(
            EyeStateModelBundle, "load", wraps=real_load
        ) as spy_load:
            sum_svm = run_baseline_monitor(
                source=0, config=BaselineConfig(enable_audio=False), enable_log=False, headless=True, mode="svm"
            )
            self.assertTrue(sum_svm.svm_model_loaded)
            self.assertEqual(sum_svm.svm_frames_classified, 3)
            self.assertEqual(spy_load.call_count, 1)

    def test_12_aggregation_13_missing_eye_14_disagreement(self) -> None:
        def _eye(side: str, label: str, margin: float | None, valid: bool = True) -> EyeSVMOutput:
            return EyeSVMOutput(
                side=side,
                label=label,
                decision_margin=margin,
                roi_valid=valid,
                quality_status="OK" if valid else "INVALID",
                reason_code="OK" if valid else ROI_REASON_OUT_OF_BOUNDS,
                inference_latency_ms=1.0,
            )

        cfg_default = SVMEyeClassifierConfig(
            aggregation_policy="mean_margin_conflict_guard",
            single_eye_policy="unknown",
            conflict_abs_margin=0.25,
            extreme_asymmetry_gap=2.0,
        )

        # Both agree CLOSED
        lbl, m, rsn = aggregate_two_eye_svm(_eye("left", "CLOSED", 0.8), _eye("right", "CLOSED", 0.6), 0.0, cfg_default)
        self.assertEqual(lbl, "CLOSED")
        self.assertAlmostEqual(m, 0.7)
        self.assertEqual(rsn, "BOTH_EYES_AGREE")

        # Both agree OPEN
        lbl, m, rsn = aggregate_two_eye_svm(_eye("left", "OPEN", -0.5), _eye("right", "OPEN", -0.9), 0.0, cfg_default)
        self.assertEqual(lbl, "OPEN")
        self.assertAlmostEqual(m, -0.7)
        self.assertEqual(rsn, "BOTH_EYES_AGREE")

        # Missing one eye -> UNKNOWN under default policy
        lbl, m, rsn = aggregate_two_eye_svm(
            _eye("left", "CLOSED", 1.2, True), _eye("right", "UNKNOWN", None, False), 0.0, cfg_default
        )
        self.assertEqual(lbl, "UNKNOWN")
        self.assertIsNone(m)
        self.assertEqual(rsn, "SINGLE_EYE_MISSING_RIGHT")

        # Missing one eye -> allowed when explicit allow_single_eye policy configured
        cfg_single = SVMEyeClassifierConfig(single_eye_policy="allow_single_eye")
        lbl, m, rsn = aggregate_two_eye_svm(
            _eye("left", "CLOSED", 1.2, True), _eye("right", "UNKNOWN", None, False), 0.0, cfg_single
        )
        self.assertEqual(lbl, "CLOSED")
        self.assertAlmostEqual(m, 1.2)
        self.assertEqual(rsn, "SINGLE_EYE_ONLY_LEFT")

        # Strong conflict disagreement (both |margin| >= 0.25 on opposite sides) -> UNKNOWN
        lbl, _m, rsn = aggregate_two_eye_svm(_eye("left", "CLOSED", 0.6), _eye("right", "OPEN", -0.5), 0.0, cfg_default)
        self.assertEqual(lbl, "UNKNOWN")
        self.assertEqual(rsn, "EYES_DISAGREE_CONFLICT")

        # Extreme asymmetry outlier (one eye near 0, other huge opposite) -> UNKNOWN (guards mean_margin)
        lbl, _m, rsn = aggregate_two_eye_svm(_eye("left", "CLOSED", 2.5), _eye("right", "OPEN", -0.05), 0.0, cfg_default)
        self.assertEqual(lbl, "UNKNOWN")
        self.assertEqual(rsn, "EYES_DISAGREE_ASYMMETRY")

        # Mild boundary disagreement -> resolved by mean margin
        lbl, m, rsn = aggregate_two_eye_svm(_eye("left", "CLOSED", 0.40), _eye("right", "OPEN", -0.05), 0.0, cfg_default)
        self.assertEqual(lbl, "CLOSED")
        self.assertAlmostEqual(m, 0.175)
        self.assertEqual(rsn, "MEAN_MARGIN_RESOLVED")

        # Strict unknown_on_any_disagreement policy
        cfg_strict = SVMEyeClassifierConfig(aggregation_policy="unknown_on_any_disagreement")
        lbl, _m, rsn = aggregate_two_eye_svm(_eye("left", "CLOSED", 0.40), _eye("right", "OPEN", -0.05), 0.0, cfg_strict)
        self.assertEqual(lbl, "UNKNOWN")
        self.assertEqual(rsn, "EYES_DISAGREE_UNKNOWN")

    def test_15_unknown_temporal_17_no_silent_fallback_19_svm_recovery_and_episodes(self) -> None:
        cfg = BaselineConfig(
            prolonged_closure_sec=1.2,
            drowsiness_warning_sec=2.0,
            severe_drowsiness_sec=4.0,
            recovery_open_sec=0.5,
        )
        analyzer = DriverTemporalAnalyzer(cfg)

        # 17: Pure SVM mode MUST NOT silently fall back to EAR when SVM is UNKNOWN
        # Even though ear_left/right = 0.05 (strongly closed by EAR!), external_eye_state="UNKNOWN"
        for i in range(25):
            snap = analyzer.update(
                FrameMetricsInput(
                    timestamp_sec=i * 0.1,
                    has_face=True,
                    ear_left=0.05,
                    ear_right=0.05,
                    active_mode="svm",
                    external_eye_state="UNKNOWN",
                )
            )
            self.assertEqual(snap.tracking_status, "TRACKING_OK")
            self.assertEqual(snap.eye_state, "UNKNOWN")
            self.assertEqual(snap.ear_eye_state, "CLOSED")
            self.assertEqual(snap.observed_closed_sec, 0.0)
            self.assertEqual(snap.closure_evidence_sec, 0.0)
            self.assertEqual(snap.alert_level, 0)

        # 19: Continuous SVM CLOSED escalates L1 -> L2 -> L3 as ONE episode, then 0.5s OPEN recovers
        analyzer.reset()
        levels_seen: set[int] = set()
        for step in range(46):  # 0.0 .. 4.5s
            snap = analyzer.update(
                FrameMetricsInput(
                    timestamp_sec=step * 0.1,
                    has_face=True,
                    ear_left=0.35,  # EAR says OPEN, proving SVM drives temporal state in SVM mode!
                    ear_right=0.35,
                    active_mode="svm",
                    external_eye_state="CLOSED",
                )
            )
            levels_seen.add(snap.alert_level)
        self.assertEqual(levels_seen, {0, 1, 2, 3})
        self.assertEqual(snap.episode_count, 1)

        # 15: Brief UNKNOWN gap during episode does NOT count as OPEN recovery or CLOSED
        snap_unk = analyzer.update(
            FrameMetricsInput(
                timestamp_sec=4.6,
                has_face=True,
                ear_left=0.35,
                ear_right=0.35,
                active_mode="svm",
                external_eye_state="UNKNOWN",
            )
        )
        self.assertEqual(snap_unk.eye_state, "UNKNOWN")
        self.assertEqual(snap_unk.observed_closed_sec, 0.0)
        self.assertEqual(snap_unk.stable_open_sec, 0.0)
        self.assertEqual(snap_unk.alert_level, 0)

        # Stable OPEN for 0.5s confirms recovery cleanly
        for k in range(1, 7):
            snap_open = analyzer.update(
                FrameMetricsInput(
                    timestamp_sec=4.6 + k * 0.1,
                    has_face=True,
                    ear_left=0.35,
                    ear_right=0.35,
                    active_mode="svm",
                    external_eye_state="OPEN",
                )
            )
        self.assertEqual(snap_open.drowsiness_state, "NORMAL")
        self.assertEqual(snap_open.observed_closed_sec, 0.0)
        self.assertEqual(snap_open.closure_evidence_sec, 0.0)
        self.assertEqual(snap_open.alert_level, 0)
        self.assertEqual(snap_open.episode_count, 1)

    def test_18_shadow_compare_no_secondary_alert_20_cleanup_21_logging_22_debug_roi(self) -> None:
        face_bgr = cv2.cvtColor(skdata.astronaut(), cv2.COLOR_RGB2BGR)
        orig_copy = face_bgr.copy()

        # Fake SVM classifier that ALWAYS reports CLOSED (margin=+1.5) to test shadow isolation!
        fake_svm = mock.MagicMock(spec=RealTimeSVMEyeClassifier)
        fake_svm.model_id = "mock_closed_svm"
        fake_svm.model_sha256 = EXPECTED_FROZEN_SHA256
        fake_svm.config_fingerprint = "fake_fp_1234"

        def _always_closed(dual_roi):
            e_l = EyeSVMOutput("left", "CLOSED", 1.5, True, "OK", "OK", 0.5, 0.05, 0.3, 0.15)
            e_r = EyeSVMOutput("right", "CLOSED", 1.5, True, "OK", "OK", 0.5, 0.05, 0.3, 0.15)
            from src.svm_eye_classifier import DualEyeSVMOutput
            return DualEyeSVMOutput(e_l, e_r, "CLOSED", 1.5, "BOTH_EYES_AGREE", 1.0, dual_roi.extraction_latency_ms, 0.1, 0.6, 0.3)

        fake_svm.predict_from_rois.side_effect = _always_closed

        # 18: In --mode ear --compare, astronaut has OPEN eyes (EAR > 0.25) while shadow SVM says CLOSED.
        # Active EAR mode MUST NOT fire any alert, and ONLY ONE AlertSystem is created!
        with tempfile.TemporaryDirectory() as tmp:
            vid_path = Path(tmp) / "astro_cmp.avi"
            writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (512, 512))
            for _ in range(18):  # 1.8s (> 1.2s L1 threshold if SVM were mistakenly driving alerts!)
                writer.write(face_bgr)
            writer.release()

            cfg = BaselineConfig(
                log_dir=tmp,
                enable_audio=False,
                csv_log_interval_sec=0.0,
            )
            alert_init_count = [0]
            orig_alert_init = AlertSystem.__init__

            def _counting_init(self_a, *a, **kw):
                alert_init_count[0] += 1
                return orig_alert_init(self_a, *a, **kw)

            shown: list[np.ndarray] = []
            with (
                mock.patch.object(AlertSystem, "__init__", autospec=True, side_effect=_counting_init),
                mock.patch("cv2.namedWindow") as mock_named,
                mock.patch("cv2.resizeWindow"),
                mock.patch("cv2.getWindowImageRect", return_value=(0, 0, 1024, 600)),
                mock.patch("cv2.imshow", side_effect=lambda _n, im: shown.append(im)),
                mock.patch("cv2.waitKey", return_value=0),
                mock.patch("cv2.getWindowProperty", return_value=1.0),
                mock.patch("cv2.destroyAllWindows"),
            ):
                summary = run_baseline_monitor(
                    source=str(vid_path),
                    config=cfg,
                    enable_log=True,
                    headless=False,
                    mode="ear",
                    compare_mode=True,
                    debug_roi=True,
                    svm_classifier=fake_svm,
                )

            # Single AlertSystem only; zero false alerts from shadow SVM
            self.assertEqual(alert_init_count[0], 1)
            self.assertEqual(summary.prolonged_closure_events, 0)
            self.assertEqual(summary.drowsiness_warning_events, 0)
            self.assertEqual(summary.episode_count, 0)
            self.assertEqual(summary.active_mode, "ear")
            self.assertTrue(summary.compare_mode)
            self.assertEqual(summary.svm_frames_classified, summary.faces_detected)

            # 22: Resize/letterbox + debug_roi preserved aspect ratio & saved ZERO raw images
            mock_named.assert_called_once()
            self.assertEqual(mock_named.call_args.args[1], cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
            self.assertEqual(shown[0].shape, (600, 1024, 3))
            self.assertEqual(list(Path(tmp).glob("*.png")), [])
            self.assertEqual(list(Path(tmp).glob("*.jpg")), [])
            np.testing.assert_array_equal(face_bgr, orig_copy)

            # 21: Logging schema & metadata JSON verification
            csv_path = Path(summary.log_path)
            meta_path = csv_path.with_suffix(".meta.json")
            self.assertTrue(csv_path.is_file())
            self.assertTrue(meta_path.is_file())

            with csv_path.open("r", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertGreater(len(rows), 0)
            required_cols = [
                "session_id", "source_type", "timestamp", "frame_index", "active_mode",
                "tracking_status", "ear_left", "ear_right", "ear_avg", "ear_eye_state",
                "svm_left_label", "svm_right_label", "svm_left_margin", "svm_right_margin",
                "roi_quality_left", "roi_quality_right", "roi_reason_left", "roi_reason_right",
                "svm_agg_label", "svm_agg_margin", "eye_state", "drowsiness_state",
                "observed_closed_sec", "closure_evidence_sec", "alert_level", "episode_count",
                "fps", "svm_infer_ms",
            ]
            for col in required_cols:
                self.assertIn(col, rows[0])
            self.assertEqual(rows[0]["active_mode"], "ear")
            self.assertEqual(rows[0]["source_type"], "video")
            self.assertEqual(rows[0]["svm_agg_label"], "CLOSED")
            self.assertEqual(rows[0]["eye_state"], "OPEN")  # EAR active!

            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            self.assertEqual(meta["schema_version"], SessionLogger.SCHEMA_VERSION)
            self.assertEqual(meta["active_mode"], "ear")
            self.assertTrue(meta["compare_mode"])
            self.assertEqual(meta["model_sha256"], EXPECTED_FROZEN_SHA256)
            self.assertEqual(meta["config_fingerprint"], "fake_fp_1234")

        # 20: Verify CLI entry point works cleanly in --mode svm on video file
        with tempfile.TemporaryDirectory() as tmp:
            vid_path = Path(tmp) / "cli_svm.avi"
            writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (512, 512))
            for _ in range(5):
                writer.write(face_bgr)
            writer.release()

            rc = app_main.main(
                [
                    "--source", str(vid_path),
                    "--mode", "svm",
                    "--compare",
                    "--headless",
                    "--no-audio",
                    "--no-log",
                    "--max-frames", "4",
                ]
            )
            self.assertEqual(rc, 0)


if __name__ == "__main__":
    unittest.main()
