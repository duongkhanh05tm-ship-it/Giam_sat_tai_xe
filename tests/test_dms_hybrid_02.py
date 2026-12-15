"""Unit tests for DMS-HYBRID-02 supplementary dataset adapters and strict UNKNOWN-penalized metrics."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from src.evaluation.rgb_eval import TimeInterval
from src.evaluation.run_supplementary_robustness import (
    compute_strict_frame_metrics,
    match_prolonged_alerts,
)
from src.evaluation.supplementary_rgb_adapter import (
    NITYMED_FL3D_REGISTRY,
    parse_fl3d_video_annotations,
    verify_nitymed_subject_disjoint_split,
)


class TestDMSHybrid02AdaptersAndMetrics(unittest.TestCase):
    def test_01_nitymed_fl3d_subject_split_is_strictly_disjoint(self) -> None:
        info = verify_nitymed_subject_disjoint_split()
        self.assertTrue(info["disjoint_ok"])
        self.assertEqual(info["subject_overlap"], [])
        self.assertEqual(len(info["dev_subjects"]), 11)
        self.assertEqual(len(info["test_subjects"]), 8)
        self.assertEqual(info["dev_video_count"] + info["test_video_count"], len(NITYMED_FL3D_REGISTRY))
        self.assertEqual(len(NITYMED_FL3D_REGISTRY), 44)

    def test_02_fl3d_annotation_semantics_keep_yawning_as_context_not_binary_eye_state(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            jp = Path(tmpdir) / "annotations_final.json"
            # 25 FPS: frames 0..9 alert, frames 20..59 microsleep (40 frames = 1.6s >= 1.2s), frames 70..89 yawning
            payload = {}
            for i in range(0, 10):
                payload[f"./P_test/frame{i}.jpg"] = {"driver_state": "alert"}
            for i in range(20, 60):
                payload[f"./P_test/frame{i}.jpg"] = {"driver_state": "microsleep"}
            for i in range(70, 90):
                payload[f"./P_test/frame{i}.jpg"] = {"driver_state": "yawning"}
            jp.write_text(json.dumps(payload), encoding="utf-8")

            parsed = parse_fl3d_video_annotations(jp, fps=25.0)
            self.assertEqual(parsed.frame_eye_states[5], "OPEN")
            self.assertEqual(parsed.frame_eye_states[30], "CLOSED")
            # Yawning is NEVER blindly forced to OPEN or CLOSED
            self.assertEqual(parsed.frame_eye_states[75], "UNKNOWN")
            self.assertIn(75, parsed.yawning_frames)
            self.assertEqual(len(parsed.prolonged_closure_events), 1)
            self.assertAlmostEqual(parsed.prolonged_closure_events[0].start_sec, 0.80, places=2)
            self.assertAlmostEqual(parsed.prolonged_closure_events[0].end_sec, 2.40, places=2)

    def test_03_unknown_penalized_macro_f1_cannot_be_gamed_by_unknown_predictions(self) -> None:
        gt = ["CLOSED"] * 10 + ["OPEN"] * 10
        # Model A predicts half of CLOSED frames as UNKNOWN (perfect on covered, bad coverage)
        pred_gaming = ["CLOSED"] * 5 + ["UNKNOWN"] * 5 + ["OPEN"] * 10
        m = compute_strict_frame_metrics(gt, pred_gaming)
        self.assertEqual(m["macro_f1_on_covered"], 1.0)
        self.assertLess(m["macro_f1_penalizing_unknown"], 0.85)
        self.assertAlmostEqual(m["closed_recall_including_unknown"], 0.5, places=4)
        self.assertEqual(m["confusion_matrix"]["UNKNOWN_on_GT_CLOSED"], 5)

    def test_04_prolonged_alert_matching_computes_detection_and_recovery_delay(self) -> None:
        gt_ev = [TimeInterval(10.0, 13.0, "prolonged_closure"), TimeInterval(30.0, 32.0, "prolonged_closure")]
        pred_ev = [
            TimeInterval(11.2, 13.1, "alert_l1+"),  # matches event 1 (det=+1.2s, rec=+0.1s)
            TimeInterval(20.0, 21.5, "alert_l1+"),  # unmatched false alarm
        ]
        res = match_prolonged_alerts(gt_ev, pred_ev, tolerance_sec=0.5)
        self.assertEqual(res["matched_tp"], 1)
        self.assertEqual(res["missed_events"], 1)
        self.assertEqual(res["unmatched_false_alerts"], 1)
        self.assertAlmostEqual(res["recall"], 0.5, places=4)
        self.assertAlmostEqual(res["detection_delays"][0], 1.2, places=3)
        self.assertAlmostEqual(res["recovery_delays"][0], 0.1, places=3)


if __name__ == "__main__":
    unittest.main()
