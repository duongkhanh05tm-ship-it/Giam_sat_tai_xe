"""Automated regression & verification tests for DMS-ML-04 (bugfixes, latency optimization, RGB eval)."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
import unittest
from unittest import mock
import sys

import cv2
import numpy as np

from src.alert_system import AlertSystem
from src.calibration import BaselineCalibrator
from src.config import BaselineConfig
from src.eye_preprocessing import EyePreprocessingConfig, preprocess_eye_image
from src.eye_roi import EyeROIConfig, extract_dual_eye_rois
from src.hud import draw_debug_roi_inset, fit_frame_to_window
from src.ml.model_bundle import EyeStateModelBundle, compute_artifact_sha256
from src.temporal_detector import DriverTemporalAnalyzer, FrameMetricsInput


PROJECT_ROOT = Path(__file__).resolve().parents[1]
FROZEN_SHA256 = "db0c26d84066fb596d2fc1bd28a849b31c27937d29279ab20f3a3650d5b136b5"


class TestDMSML04TemporalAndBlinkFixes(unittest.TestCase):
    """RED->GREEN tests for fast blink detection, repeated blinks, squint context, recovery, and timestamps."""

    def test_01_fast_single_frame_blink_at_30fps_is_detected(self) -> None:
        """Reproduces Owner bug #2: 33ms 1-frame blink at 30 FPS was dropped by hardcoded 0.05s minimum."""
        cfg = BaselineConfig(ear_threshold_default=0.23, ear_hysteresis_margin=0.02)
        analyzer = DriverTemporalAnalyzer(cfg)
        dt = 1.0 / 30.0
        t = 0.0
        blink_events = 0
        for i in range(60):
            # 1 single closed frame (~33.3ms) at frame 20
            ear = 0.10 if i == 20 else 0.30
            snap = analyzer.update(FrameMetricsInput(timestamp_sec=t, has_face=True, ear_left=ear, ear_right=ear))
            if snap.event == "blink_detected":
                blink_events += 1
            self.assertEqual(snap.alert_level, 0)
            t += dt

        self.assertEqual(blink_events, 1)
        self.assertEqual(snap.blink_count, 1)

    def test_02_repeated_normal_blinks_counted_without_false_alert(self) -> None:
        cfg = BaselineConfig(ear_threshold_default=0.23, ear_hysteresis_margin=0.02)
        analyzer = DriverTemporalAnalyzer(cfg)
        dt = 1.0 / 30.0
        t = 0.0
        # 5 normal blinks (each ~133ms = 4 frames closed, separated by 0.6s open)
        closed_indices = set()
        for start in (15, 40, 65, 90, 115):
            for k in range(4):
                closed_indices.add(start + k)

        for i in range(150):
            ear = 0.10 if i in closed_indices else 0.30
            snap = analyzer.update(FrameMetricsInput(timestamp_sec=t, has_face=True, ear_left=ear, ear_right=ear))
            self.assertEqual(snap.alert_level, 0)
            t += dt

        self.assertEqual(snap.blink_count, 5)
        self.assertEqual(snap.closure_evidence_sec, 0.0)

    def test_03_prolonged_closure_not_counted_as_blink_and_tracking_loss_never_increments_blink(self) -> None:
        cfg = BaselineConfig(ear_threshold_default=0.23, ear_hysteresis_margin=0.02)
        analyzer = DriverTemporalAnalyzer(cfg)
        t = 0.0
        # Open -> 1.5s prolonged closure -> 0.6s open recovery
        for _ in range(5):
            analyzer.update(FrameMetricsInput(timestamp_sec=t, has_face=True, ear_left=0.30, ear_right=0.30))
            t += 0.1
        for _ in range(15):
            snap = analyzer.update(FrameMetricsInput(timestamp_sec=t, has_face=True, ear_left=0.08, ear_right=0.08))
            t += 0.1
        self.assertGreaterEqual(snap.alert_level, 1)
        for _ in range(7):
            snap = analyzer.update(FrameMetricsInput(timestamp_sec=t, has_face=True, ear_left=0.30, ear_right=0.30))
            t += 0.1
        self.assertEqual(snap.blink_count, 0)
        self.assertEqual(snap.closure_evidence_sec, 0.0)

        # Tracking lost transition after brief dip must NEVER count as blink
        analyzer.update(FrameMetricsInput(timestamp_sec=t, has_face=True, ear_left=0.10, ear_right=0.10))
        t += 0.1
        analyzer.update(FrameMetricsInput(timestamp_sec=t, has_face=False))
        t += 0.1
        snap = analyzer.update(FrameMetricsInput(timestamp_sec=t, has_face=True, ear_left=0.30, ear_right=0.30))
        self.assertEqual(snap.blink_count, 0)

    def test_04_hysteresis_recovery_evidence_reset_and_audio_clear_integration(self) -> None:
        class _FakeSD:
            def __init__(self) -> None:
                self.stops = 0
                self.plays = 0

            def query_devices(self):
                return [{"name": "Fake"}]

            def play(self, wave, samplerate=44100, blocking=False):
                self.plays += 1

            def stop(self):
                self.stops += 1

        fake_sd = _FakeSD()
        now = [0.0]
        cfg = BaselineConfig(ear_threshold_default=0.23, ear_hysteresis_margin=0.02)
        analyzer = DriverTemporalAnalyzer(cfg)
        with mock.patch.dict(sys.modules, {"sounddevice": fake_sd}):
            alerter = AlertSystem(enable_audio=True, config=cfg, clock=lambda: now[0])
        try:
            # Close eyes 2.2s -> L2 triggered
            for step in range(24):
                now[0] = step * 0.1
                ear = 0.30 if step == 0 else 0.08
                snap = analyzer.update(FrameMetricsInput(timestamp_sec=now[0], has_face=True, ear_left=ear, ear_right=ear))
                if snap.alert_level > 0:
                    alerter.trigger(snap.alert_level)
                else:
                    alerter.clear()
            alerter.flush_pending_audio()
            self.assertGreaterEqual(fake_sd.plays, 1)
            self.assertEqual(snap.alert_level, 2)

            # Open eyes above open_thresh (0.25) -> immediate audio clear() & full reset after 0.5s
            for _ in range(6):
                now[0] += 0.1
                snap = analyzer.update(FrameMetricsInput(timestamp_sec=now[0], has_face=True, ear_left=0.29, ear_right=0.29))
                if snap.alert_level > 0:
                    alerter.trigger(snap.alert_level)
                else:
                    alerter.clear()
            self.assertEqual(snap.alert_level, 0)
            self.assertEqual(snap.observed_closed_sec, 0.0)
            self.assertEqual(snap.closure_evidence_sec, 0.0)
            self.assertGreaterEqual(fake_sd.stops, 1)
        finally:
            alerter.close()

    def test_05_calibration_with_noisy_samples_and_per_eye_asymmetry(self) -> None:
        cal = BaselineCalibrator(
            duration_sec=2.0,
            max_duration_sec=6.0,
            min_samples=20,
            stable_frames_required=3,
            multiplier=0.75,
        )
        t = 0.0
        profile = None
        for i in range(70):
            # Simulate per-eye asymmetry (L=0.28, R=0.24) + periodic blink dips
            if i in (15, 16, 40, 41):
                el, er = 0.10, 0.09
            else:
                el, er = 0.28, 0.24
            profile = cal.add_sample(t, el, er, head_pose=(1.0, 0.0, 0.0))
            if profile is not None:
                break
            t += 1.0 / 30.0
        self.assertIsNotNone(profile)
        assert profile is not None
        self.assertTrue(profile.calibrated)
        self.assertGreater(profile.ear_base_left, profile.ear_base_right)
        self.assertGreater(profile.ear_threshold, 0.15)

    def test_06_timestamp_irregularity_clamped_and_zero_dt_ignored_for_blink(self) -> None:
        cfg = BaselineConfig(max_dt_sec=0.25)
        analyzer = DriverTemporalAnalyzer(cfg)
        analyzer.update(FrameMetricsInput(timestamp_sec=1.0, has_face=True, ear_left=0.30, ear_right=0.30))
        # Zero-dt duplicate closed frame must NOT count as a blink
        analyzer.update(FrameMetricsInput(timestamp_sec=1.0, has_face=True, ear_left=0.09, ear_right=0.09))
        snap = analyzer.update(FrameMetricsInput(timestamp_sec=1.033, has_face=True, ear_left=0.30, ear_right=0.30))
        self.assertEqual(snap.blink_count, 0)
        # Non-monotonic timestamp raises ValueError
        with self.assertRaises(ValueError):
            analyzer.update(FrameMetricsInput(timestamp_sec=0.5, has_face=True, ear_left=0.30, ear_right=0.30))


class TestDMSML04ROIFrozenParityAndLatencyFix(unittest.TestCase):
    """Covers Eye ROI edge cases, frozen preprocessing parity, and fit_frame_to_window optimization."""

    def test_01_fit_frame_to_window_canvas_reuse_matches_pure_output_exactly(self) -> None:
        src = np.random.default_rng(42).integers(0, 255, size=(480, 640, 3), dtype=np.uint8)
        pure = fit_frame_to_window(src, 1920, 1080)
        self.assertEqual(pure.shape, (1080, 1920, 3))

        reusable = np.empty((1080, 1920, 3), dtype=np.uint8)
        reused = fit_frame_to_window(src, 1920, 1080, out_canvas=reusable)
        self.assertIs(reused, reusable)
        self.assertTrue(np.array_equal(pure, reused))

        # Verify aspect ratio preserved (1440x1080 centered with 240px side bars)
        self.assertTrue(np.all(reused[:, :240] == 15))
        self.assertTrue(np.all(reused[:, 1680:] == 15))

    def test_02_roi_invalid_blurred_and_boundary_clipped_handling(self) -> None:
        # Constant flat frame -> invalid ROI with explicit reason code
        flat_frame = np.full((480, 640, 3), 120, dtype=np.uint8)

        class _Pt:
            def __init__(self, x: float, y: float) -> None:
                self.x = x
                self.y = y

        lms = [_Pt(0.5, 0.5) for _ in range(478)]
        # Valid-looking eye corners near center, but flat texture -> EMPTY_OR_FLAT
        for idx, (x, y) in [(33, (0.35, 0.4)), (133, (0.43, 0.4)), (362, (0.57, 0.4)), (263, (0.65, 0.4))]:
            lms[idx] = _Pt(x, y)
        res_flat = extract_dual_eye_rois(flat_frame, lms, EyeROIConfig())
        self.assertFalse(res_flat.left.roi_valid)
        self.assertFalse(res_flat.right.roi_valid)

        # Out-of-bounds eye near top edge -> OOB rejected cleanly
        textured = np.random.default_rng(7).integers(20, 220, size=(480, 640, 3), dtype=np.uint8)
        lms_oob = [_Pt(0.01, 0.01) for _ in range(478)]
        lms_oob[33] = _Pt(0.0, 0.01)
        lms_oob[133] = _Pt(0.08, 0.01)
        lms_oob[362] = _Pt(0.92, 0.01)
        lms_oob[263] = _Pt(0.99, 0.01)
        res_oob = extract_dual_eye_rois(textured, lms_oob, EyeROIConfig())
        self.assertFalse(res_oob.left.roi_valid)
        self.assertFalse(res_oob.right.roi_valid)

    def test_03_frozen_model_sha256_and_preprocessing_parity(self) -> None:
        model_path = PROJECT_ROOT / "models" / "eye_state_svm.joblib"
        meta_path = PROJECT_ROOT / "models" / "eye_state_svm.metadata.json"
        actual_sha = compute_artifact_sha256(model_path)
        self.assertEqual(actual_sha, FROZEN_SHA256)

        bundle = EyeStateModelBundle.load(model_path, metadata_path=meta_path, verify_sha256=True)
        self.assertIsNotNone(bundle)

        # Parity between GRAY and equivalent BGR/RGB inputs in shared preprocessing
        cfg_pre = EyePreprocessingConfig(image_size=(48, 48), normalization="raw_0_1")
        gray = np.random.default_rng(12).integers(10, 240, size=(48, 48), dtype=np.uint8)
        bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        p_gray = preprocess_eye_image(gray, color_space="GRAY", config=cfg_pre)
        p_bgr = preprocess_eye_image(bgr, color_space="BGR", config=cfg_pre)
        p_rgb = preprocess_eye_image(rgb, color_space="RGB", config=cfg_pre)
        self.assertTrue(np.allclose(p_gray, p_bgr, atol=1e-6))
        self.assertTrue(np.allclose(p_gray, p_rgb, atol=1e-6))


class TestDMSML04RGBEvaluationHarness(unittest.TestCase):
    """Tests for Phase B offline RGB evaluation metrics, event matching, and schema validation."""

    def test_01_frame_metrics_preserve_unknown_and_compute_exact_confusion_matrix(self) -> None:
        from src.evaluation.rgb_eval import compute_frame_classification_metrics

        gt = ["OPEN", "OPEN", "CLOSED", "CLOSED", "CLOSED", "UNKNOWN"]
        pr = ["OPEN", "CLOSED", "CLOSED", "OPEN", "UNKNOWN", "UNKNOWN"]
        m = compute_frame_classification_metrics(gt, pr)
        self.assertEqual(m["gt_known_frames"], 5)
        self.assertEqual(m["gt_unknown_frames"], 1)
        self.assertEqual(m["covered_frames"], 4)
        self.assertEqual(m["pred_unknown_on_known_gt"], 1)
        self.assertAlmostEqual(m["valid_coverage"], 0.8, places=4)
        self.assertAlmostEqual(m["unknown_rate"], 0.2, places=4)
        self.assertAlmostEqual(m["accuracy_on_covered"], 0.5, places=4)
        # Penalizing UNKNOWN treats 1 UNKNOWN out of 5 known GT as incorrect -> 2/5 = 0.4
        self.assertAlmostEqual(m["accuracy_penalizing_unknown"], 0.4, places=4)
        self.assertAlmostEqual(m["closed_fnr"], 0.5, places=4)
        self.assertAlmostEqual(m["open_fpr"], 0.5, places=4)

    def test_02_event_matching_delays_false_alarms_and_disagreement_matrix(self) -> None:
        from src.evaluation.rgb_eval import (
            TimeInterval,
            compute_ear_vs_svm_disagreement,
            match_events,
        )

        gt_ev = [TimeInterval(10.0, 14.0, "prolonged_closure"), TimeInterval(30.0, 33.0, "prolonged_closure")]
        pred_ev = [
            TimeInterval(11.2, 14.5, "prolonged_closure"),  # matches #1: det=+1.2s, rec=+0.5s
            TimeInterval(20.0, 21.5, "prolonged_closure"),  # false alarm
        ]
        res = match_events(gt_ev, pred_ev, tolerance_sec=0.35, duration_minutes=1.0)
        self.assertEqual(res["matched_tp"], 1)
        self.assertEqual(res["missed_events"], 1)
        self.assertEqual(res["false_alarms"], 1)
        self.assertAlmostEqual(res["precision"], 0.5, places=4)
        self.assertAlmostEqual(res["recall"], 0.5, places=4)
        self.assertAlmostEqual(res["detection_delay_sec_median"], 1.2, places=4)
        self.assertAlmostEqual(res["recovery_delay_sec_median"], 0.5, places=4)

        dis = compute_ear_vs_svm_disagreement(
            ["CLOSED", "CLOSED", "OPEN", "OPEN", "CLOSED"],
            ["OPEN", "CLOSED", "OPEN", "CLOSED", "UNKNOWN"],
            ["BOTH_EYES_AGREE", "BOTH_EYES_AGREE", "BOTH_EYES_AGREE", "BOTH_EYES_AGREE", "EYES_DISAGREE_CONFLICT"],
        )
        self.assertEqual(dis["ear_closed_svm_open"], 1)
        self.assertEqual(dis["both_closed"], 1)
        self.assertEqual(dis["both_open"], 1)
        self.assertEqual(dis["ear_open_svm_closed"], 1)
        self.assertEqual(dis["svm_unknown_or_invalid_roi"], 1)
        self.assertEqual(dis["svm_left_right_disagreement"], 1)

    def test_03_end_to_end_rgb_evaluator_runs_on_synthetic_video_with_squint_context(self) -> None:
        import json
        import tempfile
        from skimage import data as skdata
        from src.evaluation.rgb_eval import evaluate_rgb_session

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            vid = tmp_p / "synth.avi"
            face_bgr = cv2.cvtColor(skdata.astronaut(), cv2.COLOR_RGB2BGR)
            h, w = face_bgr.shape[:2]
            writer = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (w, h))
            try:
                for _ in range(6):
                    writer.write(face_bgr)
            finally:
                writer.release()

            ann = {
                "session_id": "synth_test_001",
                "split": "dev",
                "subject_id": "SYNTH",
                "video_path": "synth.avi",
                "eye_state_segments": [{"start_sec": 0.0, "end_sec": 1.0, "state": "OPEN"}],
                "blink_events": [],
                "prolonged_closure_events": [],
                "context_segments": [{"start_sec": 0.0, "end_sec": 1.0, "context": "mild_squint"}],
            }
            ann_path = tmp_p / "ann.json"
            ann_path.write_text(json.dumps(ann), encoding="utf-8")

            report = evaluate_rgb_session(ann_path, run_calibration=False)
            self.assertEqual(report["session_id"], "synth_test_001")
            self.assertEqual(report["frozen_svm_sha256"], FROZEN_SHA256)
            self.assertIn("mild_squint", report["context_breakdown"])
            self.assertEqual(report["method_a_ear"]["frame_metrics"]["gt_known_frames"], 6)
            self.assertEqual(report["method_b_frozen_svm"]["frame_metrics"]["gt_known_frames"], 6)

    def test_04_local_annotator_quality_gate_invariants_and_resumable_drafts(self) -> None:
        import tempfile
        from src.evaluation.rgb_annotator import AnnotationTimeline, CONTEXT_HOTKEYS
        from src.evaluation.rgb_eval import (
            BLINK_MATCH_TOLERANCE_SEC,
            CANONICAL_CONTEXT_LABELS,
            TimeInterval,
            match_events,
        )

        # Check 7: Annotator context hotkeys stay 100% synced with canonical context taxonomy
        self.assertEqual({ctx for ctx, _ in CONTEXT_HOTKEYS.values()}, set(CANONICAL_CONTEXT_LABELS.keys()))

        tl = AnnotationTimeline(
            session_id="rgb_dev_s01_001",
            split="dev",
            subject_id="S01",
            video_path_rel="../videos/rgb_dev_s01_001.mp4",
            duration_sec=30.0,
            fps=30.0,
        )
        # Check 2: Before viewing, ENTIRE video is UNKNOWN (never silently confirmed OPEN!)
        self.assertEqual(tl.state_at(5.0), "UNKNOWN")
        self.assertFalse(tl.to_annotation_dict()["annotation_confirmed_by_owner"])

        # Advance reviewed frontier to 22.0s; [0..22] defaults OPEN while (22..30] stays UNKNOWN
        tl.mark_reviewed_to(22.0)
        self.assertEqual(tl.state_at(5.0), "OPEN")
        self.assertEqual(tl.state_at(25.0), "UNKNOWN")

        # Check 1: Blink B creates CLOSED frames AND painting OPEN over it prunes the blink
        tl.toggle_blink_mark(5.0)
        tl.toggle_blink_mark(5.12)
        self.assertEqual(tl.state_at(5.06), "CLOSED")
        self.assertEqual(len(tl.to_annotation_dict()["blink_events"]), 1)
        tl.paint_state_interval(4.9, 5.2, "OPEN")
        self.assertEqual(tl.state_at(5.06), "OPEN")
        self.assertEqual(len(tl.to_annotation_dict()["blink_events"]), 0)

        # Re-add a valid blink [6.0, 6.1] and a prolonged closure [10.0, 12.5] (even stepping backward!)
        tl.toggle_blink_mark(6.0)
        tl.toggle_blink_mark(6.1)
        tl.toggle_state_mark("CLOSED", 12.5)
        tl.toggle_state_mark("CLOSED", 10.0)
        self.assertEqual(tl.state_at(11.0), "CLOSED")

        # Check 3: Overlapping contexts (mild_squint + head_pose) coexist cleanly with OPEN & CLOSED
        tl.toggle_context("mild_squint", 9.0)
        tl.toggle_context("mild_squint", 14.0)
        tl.toggle_context("head_pose", 10.5)
        tl.toggle_context("head_pose", 13.0)

        # Check 5: Unclosed marker blocks confirmation even if video were fully reviewed
        tl.toggle_context("yawn", 18.0)  # intentionally left open
        self.assertTrue(tl.has_unclosed_markers())
        with tempfile.TemporaryDirectory() as tmp:
            draft_p, confirmed_draft = tl.save_json(Path(tmp) / "rgb_dev_s01_001.json", confirmed_by_owner=True)
            self.assertFalse(confirmed_draft)

            # Undo closes/removes the unclosed yawn start while keeping reviewed_until_sec monotonic
            self.assertTrue(tl.undo())
            self.assertFalse(tl.has_unclosed_markers())
            self.assertAlmostEqual(tl.reviewed_until_sec, 22.0, places=3)

            # Check 4: Reload partial draft, resume to end (within 2 frames of 30.0s), delete saved blink, save confirmed
            tl.save_json(draft_p, confirmed_by_owner=True)
            resumed = AnnotationTimeline.load_existing(
                draft_p, video_path_rel="../videos/rgb_dev_s01_001.mp4", duration_sec=30.0, fps=30.0
            )
            self.assertAlmostEqual(resumed.reviewed_until_sec, 22.0, places=3)
            self.assertEqual(resumed.state_at(11.0), "CLOSED")
            self.assertEqual(resumed.state_at(25.0), "UNKNOWN")

            # Edit saved marker after reload using delete_markers_at (key X)
            resumed.delete_markers_at(6.05)
            self.assertEqual(resumed.state_at(6.05), "OPEN")

            # Review through end-of-video (29.96s within 2 frames of 30.0s -> complete)
            resumed.mark_reviewed_to(29.96)
            self.assertTrue(resumed.is_review_complete)
            self.assertEqual(resumed.state_at(25.0), "OPEN")
            _final_p, confirmed_final = resumed.save_json(draft_p, confirmed_by_owner=True)
            self.assertTrue(confirmed_final)

        # Check 6: Rapid adjacent blinks (0.40s apart) MUST NOT cross-match with tighter ±0.15s tolerance
        gt_blinks = [TimeInterval(10.0, 10.12, "blink"), TimeInterval(10.50, 10.62, "blink")]
        pred_only_second = [TimeInterval(10.48, 10.60, "blink")]
        m_blink = match_events(gt_blinks, pred_only_second, tolerance_sec=BLINK_MATCH_TOLERANCE_SEC)
        self.assertEqual(m_blink["matched_tp"], 1)
        self.assertEqual(m_blink["missed_events"], 1)
        self.assertAlmostEqual(m_blink["detection_delay_sec_median"], -0.02, places=3)
        # Prediction 0.30s away from a missed blink must NOT falsely match at ±0.15s
        pred_too_far = [TimeInterval(10.35, 10.42, "blink")]
        m_far = match_events([TimeInterval(10.0, 10.10, "blink")], pred_too_far, tolerance_sec=BLINK_MATCH_TOLERANCE_SEC)
        self.assertEqual(m_far["matched_tp"], 0)
        self.assertEqual(m_far["false_alarms"], 1)

    def test_05_robust_calibration_eliminates_upper_percentile_bias_and_keeps_blink_resistance(self) -> None:
        """Selected DMS-ML-04 A3 fix: true blink-filtered median avoids inflating open-eye baseline."""
        cal = BaselineCalibrator(duration_sec=2.0, min_samples=20, multiplier=0.70, stable_frames_required=3)
        # Natural relaxed open eyes oscillating symmetrically around 0.26 (0.22..0.30) + 3 blink dips (0.09)
        natural_ears = [0.22, 0.24, 0.25, 0.26, 0.26, 0.27, 0.28, 0.30] * 10
        profile = None
        t = 0.0
        for i, val in enumerate(natural_ears):
            ear = 0.09 if i in (15, 35, 55) else val
            profile = cal.add_sample(t, ear, ear)
            if profile is not None:
                break
            t += 1.0 / 30.0
        self.assertIsNotNone(profile)
        assert profile is not None
        self.assertTrue(profile.calibrated)
        # True median of non-blink samples is ~0.26 (old upper-70% would inflate to ~0.275+)
        self.assertAlmostEqual(profile.ear_base_avg, 0.26, delta=0.008)
        self.assertAlmostEqual(profile.ear_threshold, 0.26 * 0.70, delta=0.008)

    def test_06_external_rgb_tag_adapter_semantics_and_subject_disjoint_split(self) -> None:
        import tempfile
        from src.evaluation.external_rgb_adapter import (
            parse_blinking_matters_tag,
            verify_subject_disjoint_split,
        )

        split_info = verify_subject_disjoint_split()
        self.assertTrue(split_info["disjoint_ok"])
        self.assertEqual(split_info["subject_overlap"], [])

        sample_tag = (
            "#eye-blink annotation file version 1.1\n"
            "#glasses: YES\n"
            "#start\n"
            "0:-1:X:X:X:X:X:0:0:0:0\n"
            "1:1:X:X:X:X:X:0:0:0:0\n"
            "2:1:X:C:X:C:X:0:0:0:0\n"
            "3:1:X:X:X:X:X:0:0:0:0\n"
            "4:-1:X:X:U:X:X:0:0:0:0\n"
            "5:2:X:X:X:X:X:0:0:0:0\n"
            "6:2:X:X:X:X:X:0:0:0:0\n"
            "#end\n"
        )
        sample_txt = "\n".join(f"{i} {i * 0.04:.3f}" for i in range(7))
        with tempfile.TemporaryDirectory() as tmp:
            tp = Path(tmp) / "sample.tag"
            xp = Path(tmp) / "sample.txt"
            tp.write_text(sample_tag, encoding="utf-8")
            xp.write_text(sample_txt, encoding="utf-8")
            gt = parse_blinking_matters_tag(tp, txt_path=xp)

        self.assertEqual(gt.headers["glasses"], "YES")
        self.assertEqual(gt.frame_eye_states[0], "OPEN")
        self.assertEqual(gt.frame_eye_states[1], "UNKNOWN")  # transition frame != OPEN/CLOSED
        self.assertEqual(gt.frame_eye_states[2], "CLOSED")   # both C
        self.assertEqual(gt.frame_eye_states[3], "UNKNOWN")  # transition frame
        self.assertEqual(gt.frame_eye_states[4], "UNKNOWN")  # unclear U
        self.assertEqual(len(gt.blink_events_all), 2)
        self.assertEqual(len(gt.blink_events_complete), 1)
        self.assertEqual(len(gt.blink_events_incomplete), 1)
        self.assertEqual(len(gt.prolonged_closure_events), 0)


if __name__ == "__main__":
    unittest.main()
