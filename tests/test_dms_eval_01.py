"""Automated unit tests for DMS-EVAL-01 locked evaluation & freeze verification."""

from __future__ import annotations

import unittest

from src.evaluation.rgb_eval import TimeInterval
from src.evaluation.run_locked_rgb_evaluation import (
    AlertEpisodeRecord,
    compute_comprehensive_frame_metrics,
    match_prolonged_episodes_with_tiers,
    verify_freeze_integrity,
)


class TestDMSEval01FreezeAndMetrics(unittest.TestCase):
    """Verify preflight freeze integrity gate, UNKNOWN-penalized metrics, and tier matching."""

    def test_01_preflight_freeze_integrity_passes_on_canonical_repo(self) -> None:
        res = verify_freeze_integrity()
        self.assertTrue(res["all_passed"])
        self.assertEqual(
            res["svm_model_sha256"],
            "db0c26d84066fb596d2fc1bd28a849b31c27937d29279ab20f3a3650d5b136b5",
        )
        self.assertTrue(res["checks"]["calibration_c1_match"])
        self.assertTrue(res["checks"]["hybrid_h3a_match"])
        self.assertTrue(res["checks"]["eyeblink8_subject_disjoint"])
        self.assertTrue(res["checks"]["nitymed_subject_disjoint"])

    def test_02_unknown_penalized_metrics_cannot_be_gamed_by_unknown(self) -> None:
        gt = ["CLOSED", "CLOSED", "CLOSED", "CLOSED", "OPEN", "OPEN", "OPEN", "OPEN", "UNKNOWN"]
        pr = ["CLOSED", "CLOSED", "UNKNOWN", "OPEN", "OPEN", "OPEN", "CLOSED", "UNKNOWN", "OPEN"]
        m = compute_comprehensive_frame_metrics(gt, pr)
        cm = m["confusion_matrix"]
        self.assertEqual(cm["TP_closed_as_closed"], 2)
        self.assertEqual(cm["FN_closed_as_open"], 1)
        self.assertEqual(cm["UNKNOWN_on_GT_CLOSED"], 1)
        self.assertEqual(cm["TN_open_as_open"], 2)
        self.assertEqual(cm["FP_open_as_closed"], 1)
        self.assertEqual(cm["UNKNOWN_on_GT_OPEN"], 1)
        self.assertEqual(m["gt_known_frames"], 8)
        self.assertEqual(m["gt_unknown_frames"], 1)
        self.assertEqual(m["covered_frames"], 6)
        self.assertAlmostEqual(m["valid_coverage"], 0.75, places=4)
        self.assertAlmostEqual(m["accuracy_on_covered"], 4.0 / 6.0, places=4)
        self.assertAlmostEqual(m["accuracy_penalizing_unknown"], 4.0 / 8.0, places=4)
        self.assertAlmostEqual(m["closed_recall_on_covered"], 2.0 / 3.0, places=4)
        self.assertAlmostEqual(m["closed_recall_including_unknown"], 2.0 / 4.0, places=4)
        self.assertLess(m["macro_f1_penalizing_unknown"], m["macro_f1_on_covered"])

    def test_03_prolonged_tier_matching_and_unmatched_separation(self) -> None:
        gt_events = [
            TimeInterval(1.0, 2.5, "prolonged_closure"),   # 1.5s (during calibration -> missed)
            TimeInterval(10.0, 12.6, "prolonged_closure"), # 2.6s (L1 & L2 eligible -> matched L2)
            TimeInterval(20.0, 24.5, "prolonged_closure"), # 4.5s (L1, L2, L3 eligible -> matched L3)
        ]
        pred_eps = [
            AlertEpisodeRecord(TimeInterval(11.1, 12.7, "alert"), 2, 11.1, 12.0, None, 0, 40, 0, 0),
            AlertEpisodeRecord(TimeInterval(21.2, 24.6, "alert"), 3, 21.2, 22.0, 24.0, 0, 85, 0, 0),
            AlertEpisodeRecord(TimeInterval(30.0, 31.0, "alert"), 1, 30.0, None, None, 20, 0, 0, 0),   # OPEN FA
            AlertEpisodeRecord(TimeInterval(40.0, 41.2, "alert"), 1, 40.0, None, None, 2, 0, 25, 0),   # Yawn alert
            AlertEpisodeRecord(TimeInterval(50.0, 50.8, "alert"), 1, 50.0, None, None, 0, 0, 0, 15),   # Unlabeled
        ]
        res = match_prolonged_episodes_with_tiers(gt_events, pred_eps, tolerance_sec=0.50, cal_end_sec=3.2)
        self.assertEqual(res["gt_events"], 3)
        self.assertEqual(res["matched_tp"], 2)
        self.assertEqual(res["missed_events"], 1)
        self.assertTrue(res["missed_details"][0]["overlapped_calibration"])
        self.assertEqual(res["l1_gt"], 3)
        self.assertEqual(res["l1_tp"], 2)
        self.assertEqual(res["l2_gt"], 2)
        self.assertEqual(res["l2_tp"], 2)
        self.assertEqual(res["l3_gt"], 1)
        self.assertEqual(res["l3_tp"], 1)
        self.assertEqual(res["confirmed_open_fa"], 1)
        self.assertEqual(res["yawning_context_alerts"], 1)
        self.assertEqual(res["unlabeled_unknown_alerts"], 1)
        self.assertEqual(res["total_unmatched_alerts"], 3)


if __name__ == "__main__":
    unittest.main()
