"""DMS-HYBRID-01 deterministic safety regression & runtime parity tests.

NOTE: These tests cover synthetic deterministic sequences and runtime/HUD/audio
integration (distinct from real-video RGB evaluation on Eyeblink8 + Talking Face).
Because Eyeblink8 & Talking Face contain 0 prolonged-closure events >= 1.2s,
these synthetic tests verify the state-machine and fusion safety invariants directly.
"""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import cv2
import numpy as np

from src.alert_system import AlertSystem
from src.config import BaselineConfig
from src.eye_fusion import HybridEyeStateFusion, HybridFusionConfig
from src.hud import draw_hud
from src.localization import localize_hybrid_reason, localize_mode, resolve_primary_status_vi
from src.pipeline import run_baseline_monitor
from src.session_logger import SessionLogger
from src.svm_eye_classifier import EyeSVMOutput, SVMEyeClassifierConfig, aggregate_two_eye_svm
from src.temporal_detector import DriverStateSnapshot, DriverTemporalAnalyzer, FrameMetricsInput


class _FakeSoundDevice:
    """Deterministic non-blocking sounddevice mock for verifying alert clearance."""

    def __init__(self) -> None:
        self.play_calls: int = 0
        self.stop_calls: int = 0

    def query_devices(self, kind: str | None = None) -> dict[str, str]:
        return {"name": "FakeSpeaker"}

    def play(self, data: np.ndarray, samplerate: int, blocking: bool = False) -> None:
        self.play_calls += 1

    def stop(self) -> None:
        self.stop_calls += 1


class TestDMSHybrid01SafetyAndIntegration(unittest.TestCase):
    def _make_analyzer(self, policy: str = "borderline_margin_aware") -> DriverTemporalAnalyzer:
        cfg = BaselineConfig(enable_audio=False, detection_mode="hybrid")
        fcfg = HybridFusionConfig(
            policy=policy,
            deep_ear_ratio=0.75,
            svm_open_veto_margin=0.25,
            temporal_open_confirm_frames=3,
        )
        return DriverTemporalAnalyzer(
            cfg,
            ear_threshold=0.20,
            hybrid_fusion=HybridEyeStateFusion(fcfg),
            hybrid_use_ear_blink=True,
        )

    def test_01_continuous_closure_escalates_l1_l2_l3_single_episode(self) -> None:
        """Continuous closure in hybrid mode escalates L1 (1.2s) -> L2 (2.0s) -> L3 (4.0s) as 1 episode."""
        an = self._make_analyzer()
        levels: dict[float, int] = {}
        t = 0.0
        for _ in range(46):
            snap = an.update(
                FrameMetricsInput(
                    timestamp_sec=round(t, 2),
                    has_face=True,
                    ear_left=0.10,
                    ear_right=0.10,
                    active_mode="hybrid",
                    svm_agg_label="CLOSED",
                    svm_agg_margin=0.90,
                )
            )
            levels[round(t, 2)] = snap.alert_level
            t += 0.1

        self.assertEqual(levels[1.1], 0)
        self.assertEqual(levels[1.2], 1)
        self.assertEqual(levels[2.0], 2)
        self.assertEqual(levels[4.0], 3)
        self.assertEqual(snap.episode_count, 1)
        self.assertEqual(snap.hybrid_reason, "AGREE_CLOSED_DEEP")

    def test_02_deep_ear_closure_overrides_svm_open_and_reaches_l3(self) -> None:
        """Safety invariant: single or repeated SVM OPEN NEVER vetoes deep EAR closure (<0.75*thr)."""
        an = self._make_analyzer()
        # ear_threshold=0.20 -> deep cutoff = 0.15; feed ear=0.11 (<0.15) with strong SVM OPEN (-1.20)
        snap = None
        for i in range(45):
            snap = an.update(
                FrameMetricsInput(
                    timestamp_sec=i * 0.1,
                    has_face=True,
                    ear_left=0.11,
                    ear_right=0.11,
                    active_mode="hybrid",
                    svm_agg_label="OPEN",
                    svm_agg_margin=-1.20,
                )
            )
        assert snap is not None
        self.assertEqual(snap.eye_state, "CLOSED")
        self.assertEqual(snap.hybrid_reason, "DEEP_EAR_OVERRIDES_SVM_OPEN")
        self.assertTrue(snap.hybrid_disagreement)
        self.assertEqual(snap.alert_level, 3)
        self.assertEqual(snap.episode_count, 1)

    def test_03_borderline_ear_and_stable_svm_open_prevents_false_alarm(self) -> None:
        """Case D-like borderline EAR (0.16..0.205) with clear SVM OPEN (-0.50) stays OPEN with 0 alerts."""
        an = self._make_analyzer()
        # ear_threshold=0.20 -> deep cutoff=0.15, open_thr=0.215. Feed 0.175 (borderline CLOSED) for 5s
        max_level = 0
        snap = None
        for i in range(55):
            snap = an.update(
                FrameMetricsInput(
                    timestamp_sec=i * 0.1,
                    has_face=True,
                    ear_left=0.175,
                    ear_right=0.175,
                    active_mode="hybrid",
                    svm_agg_label="OPEN",
                    svm_agg_margin=-0.50,
                )
            )
            max_level = max(max_level, snap.alert_level)
        assert snap is not None
        self.assertEqual(snap.ear_eye_state, "CLOSED")
        self.assertEqual(snap.eye_state, "OPEN")
        self.assertEqual(snap.hybrid_reason, "BORDERLINE_EAR_MODERATED_SVM_OPEN")
        self.assertEqual(max_level, 0)
        self.assertEqual(snap.episode_count, 0)

    def test_04_svm_two_eye_disagreement_and_invalid_roi_never_become_open_or_accumulate(self) -> None:
        """Case E-like SVM left/right disagreement -> UNKNOWN; NEVER turned into OPEN or false CLOSED."""
        l_eye = EyeSVMOutput("left", "CLOSED", 0.22, True, "OK", "OK", 1.0)
        r_eye = EyeSVMOutput("right", "OPEN", -1.85, True, "OK", "OK", 1.0)
        agg_lbl, agg_m, agg_rsn = aggregate_two_eye_svm(l_eye, r_eye, config=SVMEyeClassifierConfig())
        self.assertEqual(agg_lbl, "UNKNOWN")
        self.assertEqual(agg_rsn, "EYES_DISAGREE_ASYMMETRY")

        an = self._make_analyzer()
        # Borderline EAR=0.185 + SVM UNKNOWN (from asymmetry or invalid ROI) for 3.0s
        snap = None
        for i in range(32):
            snap = an.update(
                FrameMetricsInput(
                    timestamp_sec=i * 0.1,
                    has_face=True,
                    ear_left=0.185,
                    ear_right=0.185,
                    active_mode="hybrid",
                    svm_agg_label=agg_lbl,
                    svm_agg_margin=agg_m,
                    svm_agg_reason=agg_rsn,
                )
            )
        assert snap is not None
        self.assertEqual(snap.eye_state, "UNKNOWN")
        self.assertEqual(snap.hybrid_reason, "BORDERLINE_EAR_SVM_UNKNOWN")
        self.assertEqual(snap.observed_closed_sec, 0.0)
        self.assertEqual(snap.closure_evidence_sec, 0.0)
        self.assertEqual(snap.alert_level, 0)

        # Conversely, DEEP EAR=0.10 + SVM UNKNOWN (invalid ROI) keeps safety CLOSED
        snap_deep = an.update(
            FrameMetricsInput(
                timestamp_sec=3.3,
                has_face=True,
                ear_left=0.10,
                ear_right=0.10,
                active_mode="hybrid",
                svm_agg_label="UNKNOWN",
                svm_agg_margin=None,
                svm_agg_reason="BOTH_EYES_INVALID",
            )
        )
        self.assertEqual(snap_deep.eye_state, "CLOSED")
        self.assertEqual(snap_deep.hybrid_reason, "DEEP_EAR_CLOSED_SVM_UNKNOWN")

    def test_05_tracking_loss_mid_episode_does_not_accumulate_evidence(self) -> None:
        """Tracking loss mid-episode never adds closure time and decays evidence after grace period."""
        an = self._make_analyzer()
        # Build 1.5s closed (L1)
        for i in range(16):
            snap = an.update(
                FrameMetricsInput(
                    timestamp_sec=i * 0.1,
                    has_face=True,
                    ear_left=0.10,
                    ear_right=0.10,
                    active_mode="hybrid",
                    svm_agg_label="CLOSED",
                    svm_agg_margin=0.80,
                )
            )
        ev_before_loss = snap.closure_evidence_sec
        self.assertGreaterEqual(ev_before_loss, 1.49)
        self.assertEqual(snap.alert_level, 1)

        # Lose face tracking for 1.0s (past 0.3s grace)
        for j in range(1, 11):
            snap_lost = an.update(
                FrameMetricsInput(
                    timestamp_sec=1.5 + j * 0.1,
                    has_face=False,
                    active_mode="hybrid",
                )
            )
            self.assertEqual(snap_lost.tracking_status, "TRACKING_LOST")
            self.assertEqual(snap_lost.eye_state, "UNKNOWN")
            self.assertEqual(snap_lost.observed_closed_sec, 0.0)
            self.assertEqual(snap_lost.alert_level, 0)
            self.assertLessEqual(snap_lost.closure_evidence_sec, ev_before_loss + 1e-6)
        self.assertLess(snap_lost.closure_evidence_sec, ev_before_loss - 0.5)

    def test_06_recovery_after_l3_and_no_stale_audio(self) -> None:
        """Opening eyes after L3 immediately halts alerts, clears audio, and resets at >=0.5s."""
        an = self._make_analyzer()
        cfg = BaselineConfig(enable_audio=True, detection_mode="hybrid")
        fake_sd = _FakeSoundDevice()
        with mock.patch.dict(sys.modules, {"sounddevice": fake_sd}):
            alerter = AlertSystem(
                cooldown_sec=cfg.alert_cooldown_sec,
                enable_audio=True,
                config=cfg,
            )
        try:
            # Reach L3 (4.2s)
            for i in range(43):
                snap = an.update(
                    FrameMetricsInput(
                        timestamp_sec=i * 0.1,
                        has_face=True,
                        ear_left=0.09,
                        ear_right=0.09,
                        active_mode="hybrid",
                        svm_agg_label="CLOSED",
                        svm_agg_margin=1.10,
                    )
                )
                if snap.alert_level > 0:
                    alerter.trigger(snap.alert_level)
            self.assertEqual(snap.alert_level, 3)

            # Open eyes -> immediate alert_level=0 + alerter.clear(), then confirmed recovery at 0.5s
            stops_before = fake_sd.stop_calls
            for j in range(1, 7):
                snap = an.update(
                    FrameMetricsInput(
                        timestamp_sec=4.2 + j * 0.1,
                        has_face=True,
                        ear_left=0.28,
                        ear_right=0.28,
                        active_mode="hybrid",
                        svm_agg_label="OPEN",
                        svm_agg_margin=-1.10,
                    )
                )
                self.assertEqual(snap.alert_level, 0)
                alerter.clear()
                if j < 5:
                    self.assertEqual(snap.drowsiness_state, "RECOVERING")
            self.assertEqual(snap.drowsiness_state, "NORMAL")
            self.assertEqual(snap.observed_closed_sec, 0.0)
            self.assertEqual(snap.closure_evidence_sec, 0.0)
            self.assertGreater(fake_sd.stop_calls, stops_before)
        finally:
            alerter.close()

    def test_07_fast_blink_preserved_via_canonical_ear_in_hybrid_mode(self) -> None:
        """Fast 1-frame (~33ms) blink is counted in hybrid mode even if SVM says OPEN on that frame."""
        an = self._make_analyzer()
        dt = 1.0 / 30.0
        # Open baseline
        for i in range(5):
            an.update(
                FrameMetricsInput(
                    timestamp_sec=i * dt,
                    has_face=True,
                    ear_left=0.28,
                    ear_right=0.28,
                    active_mode="hybrid",
                    svm_agg_label="OPEN",
                    svm_agg_margin=-1.0,
                )
            )
        # Single fast closed frame (borderline EAR, SVM still OPEN due to motion blur)
        an.update(
            FrameMetricsInput(
                timestamp_sec=5 * dt,
                has_face=True,
                ear_left=0.17,
                ear_right=0.17,
                active_mode="hybrid",
                svm_agg_label="OPEN",
                svm_agg_margin=-0.6,
            )
        )
        # Reopen
        snap_open = an.update(
            FrameMetricsInput(
                timestamp_sec=6 * dt,
                has_face=True,
                ear_left=0.28,
                ear_right=0.28,
                active_mode="hybrid",
                svm_agg_label="OPEN",
                svm_agg_margin=-1.0,
            )
        )
        self.assertEqual(snap_open.blink_count, 1)
        self.assertEqual(snap_open.event, "blink_detected")
        self.assertEqual(snap_open.alert_level, 0)

    def test_08_hud_never_displays_unknown_as_normal_and_renders_hybrid_disagreement(self) -> None:
        """UNKNOWN eye state never renders as 'Bình thường'; Hybrid HUD renders cleanly with thresholds."""
        badge, sev = resolve_primary_status_vi("TRACKING_OK", 0, "NORMAL", eye_state="UNKNOWN")
        self.assertEqual(sev, "EYE_UNKNOWN")
        self.assertNotIn("Bình thường", badge)
        self.assertIn("Không xác định", badge)
        self.assertEqual(localize_mode("hybrid"), "HYBRID (EAR + SVM)")
        self.assertTrue(len(localize_hybrid_reason("BORDERLINE_EAR_MODERATED_SVM_OPEN")) > 5)

        img = np.zeros((480, 640, 3), dtype=np.uint8)
        snap = DriverStateSnapshot(
            timestamp_sec=5.0,
            dt_sec=0.033,
            tracking_status="TRACKING_OK",
            eye_state="UNKNOWN",
            drowsiness_state="NORMAL",
            head_state="EXPERIMENTAL_DISABLED",
            alert_level=0,
            ear_left=0.200,
            ear_right=0.186,
            ear_avg=0.193,
            ear_threshold=0.191,
            mar=0.25,
            rel_pitch_deg=-3.5,
            rel_yaw_deg=-7.0,
            rel_roll_deg=6.8,
            observed_closed_sec=0.0,
            closure_evidence_sec=0.0,
            head_deviation_sec=0.0,
            tracking_lost_sec=0.0,
            blink_count=2,
            active_mode="hybrid",
            ear_eye_state="CLOSED",
            svm_left_label="CLOSED",
            svm_right_label="OPEN",
            svm_left_margin=0.22,
            svm_right_margin=-1.85,
            svm_agg_label="UNKNOWN",
            svm_agg_margin=-0.81,
            svm_agg_reason="EYES_DISAGREE_ASYMMETRY",
            roi_quality_left="OK",
            roi_quality_right="OK",
            hybrid_reason="BORDERLINE_EAR_SVM_UNKNOWN",
            hybrid_ear_zone="BORDERLINE_CLOSED",
            hybrid_disagreement=True,
            ear_open_threshold=0.206,
        )
        draw_hud(img, snap, fps=29.7, mar_threshold=0.65, calibrated=True, calibration_status="OK", debug_roi=True)
        self.assertGreater(int(img.sum()), 0)
        self.assertIn("hybrid_reason", SessionLogger.HEADERS)
        self.assertIn("hybrid_ear_zone", SessionLogger.HEADERS)

    def test_09_runtime_hybrid_pipeline_headless_smoke_and_single_canonical_parity(self) -> None:
        """End-to-end headless smoke of --mode hybrid loads frozen SVM once and logs hybrid fields."""
        cfg = BaselineConfig(enable_audio=False, detection_mode="hybrid")
        cfg.validate()
        with tempfile.TemporaryDirectory() as tmpdir:
            vid_path = Path(tmpdir) / "hybrid_smoke.avi"
            fourcc = cv2.VideoWriter_fourcc(*"MJPG")
            writer = cv2.VideoWriter(str(vid_path), fourcc, 30.0, (320, 240))
            for _ in range(5):
                writer.write(np.full((240, 320, 3), 120, dtype=np.uint8))
            writer.release()

            cfg.log_dir = tmpdir
            summary = run_baseline_monitor(
                source=str(vid_path),
                config=cfg,
                run_calibration=False,
                enable_log=True,
                headless=True,
                max_frames=4,
                mode="hybrid",
            )
            self.assertEqual(summary.active_mode, "hybrid")
            self.assertTrue(summary.svm_model_loaded)
            self.assertEqual(
                summary.svm_model_sha256,
                "db0c26d84066fb596d2fc1bd28a849b31c27937d29279ab20f3a3650d5b136b5",
            )
            self.assertEqual(summary.frames_processed, 4)
            self.assertIsNotNone(summary.log_path)
            csv_text = Path(summary.log_path).read_text(encoding="utf-8")
            self.assertIn("hybrid_reason", csv_text.splitlines()[0])


if __name__ == "__main__":
    unittest.main()
