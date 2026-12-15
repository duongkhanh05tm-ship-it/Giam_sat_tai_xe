"""Automated regression, parity, lifecycle & offscreen PySide6 tests for DMS-UI-01.

Coverage:
1. All 13 frozen artifact SHA-256 checksums (including MediaPipe face_landmarker.task & head_pose.py).
2. Per-frame exact parity between canonical `MonitoringEngine` and direct frozen reference
   pipeline over 180 frames of a real public RGB video (eye states, thresholds, blinks,
   episodes, evidence, SVM labels, AND Head Pose Method A + P2 + AlertArbitrator).
3. `LatestFrameSlot` bounded 1-slot display buffer (max_size=1, drop counter).
4. `MonitoringWorker` cooperative lifecycle: real video EOF, 3-cycle Start/Stop/Restart
   without QThread.terminate(), camera error, tracking loss, calibration UNRELIABLE,
   and simultaneous Eye L2 + Head distraction arbitration.
5. Offscreen PySide6 `MainWindow` UI transitions across all 5 screens at 1366x768 & 1920x1080,
   Basic <-> Technical toggle, async History & Statistics views (empty, corrupted, valid CSV),
   Settings validation & persistence (volume cap <= 0.45, R05 opt-in default False).
6. Real `cmd.exe` launcher verification for missing PySide6 error reporting.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
from PySide6.QtWidgets import QApplication

from src.calibration import CalibrationProfile, CalibrationProgressInfo
from src.config import BaselineConfig, DEFAULT_CONFIG_PATH
from src.eye_fusion import HybridEyeStateFusion
from src.eye_roi import extract_dual_eye_rois
from src.face_landmarker import MediaPipeFaceLandmarker
from src.face_metrics import (
    LEFT_EYE_IDX,
    RIGHT_EYE_IDX,
    eye_aspect_ratio,
    head_pose_angles,
    head_pose_from_transform_matrix,
    mouth_aspect_ratio,
)
from src.head_pose import (
    AlertArbitrator,
    ArbitratedAlert,
    HeadDistractionAnalyzer,
    HeadPoseCalibrator,
    HeadPoseSnapshot,
    extract_head_pose_from_matrix,
)
from src.monitoring_engine import (
    MonitoringEngine,
    make_eye_calibrator,
    make_head_pose_config,
    make_hybrid_config,
    make_roi_config,
    make_svm_config,
)
from src.session_logger import SessionLogger
from src.svm_eye_classifier import RealTimeSVMEyeClassifier
from src.temporal_detector import DriverStateSnapshot, DriverTemporalAnalyzer, FrameMetricsInput
from src.ui.main_window import MainWindow
from src.ui.preferences import UIPreferences
from src.ui.views_analytics import HistoryView, StatisticsView
from src.ui.widgets import bgr_to_owned_qimage
from src.ui.worker import (
    DisplayFramePacket,
    LatestFrameSlot,
    MonitoringWorker,
    SessionFinishedSummary,
    SessionHistoryLoader,
    parse_session_csv_record,
)
from src.video_source import VideoSource, is_black_frame

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_NITYMED_VIDEO = (
    PROJECT_ROOT
    / "data"
    / "external_rgb"
    / "nitymed"
    / "DSM_Dataset-HDTV720"
    / "Microsleep"
    / "Female"
    / "HDTV720"
    / "P1043089_720.mp4"
)

FROZEN_ARTIFACTS_SHA256: dict[str, str] = {
    "configs/eye_recognition_freeze.json": "d44898391c27b5e595d4984701cb6841653c3454184dc111ad31b1be361262e3",
    "configs/baseline_config.json": "64c1fdc096212a08d6aeaffc824ba9f94583b6c4ca3f16c206a24cee19d7859b",
    "configs/head_pose_freeze.json": "d728f2cd9b0c6e71af359ea44e93148a38676a53dddc1e3f729b75c8650d57ff",
    "models/eye_state_svm.joblib": "db0c26d84066fb596d2fc1bd28a849b31c27937d29279ab20f3a3650d5b136b5",
    "models/eye_state_svm.metadata.json": "bc44030c9e4aabf31b58ff23b4ee3aebd8831adc62481da95e216040c9489b04",
    "models/face_landmarker.task": "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
    "src/eye_roi.py": "61ac18232588d497f36e2aebff7316a481999da7b122fcce8f3679381e5edc38",
    "src/eye_preprocessing.py": "5966aae2d5a23c9e82da5ea7333923d31260f107d286428ebf7798928c10680b",
    "src/calibration.py": "be13601ccbbb026cd999556f040e0092c5ec1ee3bb854d1243a73baec0869f02",
    "src/eye_fusion.py": "7ed53dfd33e6ce585a25ca881b23b57d2553e5eb31ffd34201e5eb27cec5806d",
    "src/temporal_detector.py": "189f4b5800d9a1dce26e413cf469258f2dd2aa9a1b47ce8073f17205fb16ce3e",
    "src/svm_eye_classifier.py": "b8c0b4a7caef6a68761b24424c9fbd02b9691975716837ef68f5b4532705c937",
    "src/head_pose.py": "970d5fa525eebd0f66b5c03383493186f4cc511c4a4f94ac5007811e87af6a68",
}


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _get_qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication(["test_dms_ui_01"])
    return app  # type: ignore[return-value]


def _make_dummy_packet(
    *,
    tracking_status: str = "TRACKING_OK",
    eye_state: str = "OPEN",
    drowsiness_state: str = "NORMAL",
    alert_level: int = 0,
    head_state: str = "FORWARD",
    head_alert_active: bool = False,
    cal_unreliable: bool = False,
) -> DisplayFramePacket:
    frame = np.full((360, 640, 3), 24, dtype=np.uint8)
    roi = np.full((48, 48, 3), 90, dtype=np.uint8)
    snap = DriverStateSnapshot(
        timestamp_sec=12.5,
        dt_sec=0.033,
        tracking_status=tracking_status,
        eye_state=eye_state,
        drowsiness_state=drowsiness_state,
        head_state=head_state,
        alert_level=alert_level,
        ear_left=0.14 if alert_level > 0 else 0.29,
        ear_right=0.15 if alert_level > 0 else 0.30,
        ear_avg=0.145 if alert_level > 0 else 0.295,
        ear_threshold=0.23,
        mar=0.24,
        rel_pitch_deg=3.0,
        rel_yaw_deg=34.0 if head_alert_active else 2.0,
        rel_roll_deg=1.0,
        observed_closed_sec=2.4 if alert_level >= 2 else 0.0,
        closure_evidence_sec=2.4 if alert_level >= 2 else 0.0,
        head_deviation_sec=2.2 if head_alert_active else 0.0,
        tracking_lost_sec=0.0 if tracking_status == "TRACKING_OK" else 1.5,
        blink_count=6,
        episode_count=1 if alert_level > 0 else 0,
        active_mode="hybrid",
        ear_eye_state=eye_state,
        svm_left_label=eye_state,
        svm_right_label=eye_state,
        svm_agg_label=eye_state,
        svm_agg_margin=0.65 if alert_level > 0 else -0.80,
        roi_quality_left="OK",
        roi_quality_right="OK",
        hybrid_reason="BOTH_CLOSED" if alert_level > 0 else "BOTH_OPEN",
    )
    hsnap = HeadPoseSnapshot(
        timestamp_sec=12.5,
        head_orientation="HEAD_RIGHT" if head_alert_active else "FORWARD",
        head_state="DISTRACTION_WARNING" if head_alert_active else head_state,
        calibration_status="OK",
        raw_pitch_deg=3.0,
        raw_yaw_deg=34.0 if head_alert_active else 2.0,
        raw_roll_deg=1.0,
        rel_pitch_deg=3.0,
        rel_yaw_deg=34.0 if head_alert_active else 2.0,
        rel_roll_deg=1.0,
        head_deviation_sec=2.2 if head_alert_active else 0.0,
        stable_forward_sec=0.0,
        distraction_episode_count=1 if head_alert_active else 0,
        distraction_active=head_alert_active,
        event="HEAD_DISTRACTION_WARNING" if head_alert_active else "",
    )
    arb = AlertArbitrator.arbitrate(
        eye_alert_level=alert_level,
        head_alert_active=head_alert_active,
    )
    cal_prof = CalibrationProfile(
        calibrated=not cal_unreliable,
        ear_base_avg=0.29,
        ear_base_left=0.29,
        ear_base_right=0.29,
        ear_threshold=0.23,
        sample_count=12 if cal_unreliable else 45,
        neutral_pitch_deg=0.0,
        neutral_yaw_deg=0.0,
        neutral_roll_deg=0.0,
        unreliable=cal_unreliable,
        failure_reason="LOW_MEDIAN_EAR" if cal_unreliable else "",
    )
    return DisplayFramePacket(
        frame_qimage=bgr_to_owned_qimage(frame),
        left_roi_qimage=bgr_to_owned_qimage(roi),
        right_roi_qimage=bgr_to_owned_qimage(roi),
        snapshot=snap,
        head_snapshot=hsnap,
        arbitrated_alert=arb,
        calibration_profile=cal_prof,
        calibration_info=CalibrationProgressInfo(
            phase="DONE",
            progress=1.0,
            sample_count=45,
            min_samples=25,
            elapsed_sec=3.0,
            max_duration_sec=10.0,
        ),
        inference_fps=29.4,
        inference_ms=14.2,
        elapsed_session_sec=12.5,
        frame_index=375,
        total_video_frames=0,
        video_fps=30.0,
        display_frames_dropped=0,
    )


class TestFrozenIntegrityAndPerFrameParity(unittest.TestCase):
    """Sections 2, 4 & 12: Verify all 13 frozen checksums & exact per-frame MonitoringEngine parity."""

    def test_01_all_13_frozen_artifacts_unchanged(self) -> None:
        for rel_path, expected in FROZEN_ARTIFACTS_SHA256.items():
            full = PROJECT_ROOT / rel_path
            self.assertTrue(full.exists(), f"Missing frozen file: {rel_path}")
            actual = _sha256_file(full)
            self.assertEqual(actual, expected, f"Frozen checksum mismatch for {rel_path}")

    def test_02_per_frame_exact_parity_monitoring_engine_vs_frozen_reference(self) -> None:
        if not SAMPLE_NITYMED_VIDEO.exists():
            self.skipTest(f"Sample public video not present: {SAMPLE_NITYMED_VIDEO}")

        config = BaselineConfig.load(DEFAULT_CONFIG_PATH)
        config.enable_head_pose_warning = True
        config.enable_audio = False

        # Canonical MonitoringEngine under test
        engine = MonitoringEngine(
            config=config,
            mode="hybrid",
            compare_mode=True,
            run_calibration=True,
        )

        # Direct independent frozen reference pipeline over the exact same 180 frames
        roi_cfg = make_roi_config(config)
        svm_cfg = make_svm_config(config)
        hyb_cfg = make_hybrid_config(config)
        hp_cfg = make_head_pose_config(config)

        ref_lm = MediaPipeFaceLandmarker(config)
        ref_svm = RealTimeSVMEyeClassifier(svm_config=svm_cfg, roi_config=roi_cfg)
        ref_cal = make_eye_calibrator(config)
        ref_fusion = HybridEyeStateFusion(hyb_cfg)
        ref_det = DriverTemporalAnalyzer(
            config,
            hybrid_fusion=ref_fusion,
            hybrid_use_ear_blink=config.hybrid_use_ear_blink,
        )
        ref_hcal = HeadPoseCalibrator(hp_cfg)
        ref_hdet = HeadDistractionAnalyzer(hp_cfg)

        src = VideoSource(str(SAMPLE_NITYMED_VIDEO), width=config.camera_width, height=config.camera_height)
        n_checked = 0
        try:
            while n_checked < 180:
                res = src.read()
                if res is None:
                    break
                frame = res.frame
                ts = res.timestamp_sec
                ts_ms = res.timestamp_ms

                eng_out = engine.process_frame(frame, ts, ts_ms)

                # Reference path (zero shared state with engine)
                h_px, w_px = frame.shape[:2]
                black_frame = is_black_frame(
                    frame,
                    mean_thresh=config.black_frame_mean_thresh,
                    std_thresh=config.black_frame_std_thresh,
                )
                face_obs = ref_lm.detect_video_frame(frame, ts_ms)
                ear_l = ear_r = mar = None
                legacy_hp = None
                head_meas = None
                svm_out = None

                if face_obs.has_face and face_obs.landmarks is not None and not black_frame:
                    lm = face_obs.landmarks
                    ear_l = eye_aspect_ratio(lm, LEFT_EYE_IDX, w_px, h_px)
                    ear_r = eye_aspect_ratio(lm, RIGHT_EYE_IDX, w_px, h_px)
                    mar = mouth_aspect_ratio(lm, w_px, h_px)
                    legacy_hp = head_pose_from_transform_matrix(face_obs.transform_matrix)
                    if legacy_hp is None:
                        legacy_hp = head_pose_angles(lm, w_px, h_px)
                    head_meas = extract_head_pose_from_matrix(
                        face_obs.transform_matrix,
                        is_mirrored_input=False,
                        max_valid_abs_angle_deg=hp_cfg.max_valid_abs_angle_deg,
                        max_ortho_error=hp_cfg.max_ortho_error,
                    )
                    dual_roi = extract_dual_eye_rois(frame, lm, config=roi_cfg)
                    svm_out = ref_svm.predict_from_rois(dual_roi)

                calibrating_now = not ref_cal.is_finished
                if calibrating_now:
                    prof = ref_cal.add_sample(ts, ear_l, ear_r, legacy_hp)
                    if prof is not None:
                        ref_det.set_calibration(
                            prof.ear_threshold,
                            (prof.neutral_pitch_deg, prof.neutral_yaw_deg, prof.neutral_roll_deg),
                        )
                        ref_det.reset(clear_history=False)
                        calibrating_now = False

                head_cal_now = not ref_hcal.is_finished
                if head_cal_now:
                    hp_prof = ref_hcal.add_sample(ts, head_meas)
                    if hp_prof is not None:
                        ref_hdet.set_calibration(hp_prof)
                        head_cal_now = False
                ref_hsnap = ref_hdet.update(ts, head_meas, calibrating=head_cal_now, is_black_frame=black_frame)

                if not calibrating_now:
                    ref_snap = ref_det.update(
                        FrameMetricsInput(
                            timestamp_sec=ts,
                            has_face=face_obs.has_face and not black_frame,
                            is_black_frame=black_frame,
                            ear_left=ear_l,
                            ear_right=ear_r,
                            mar=mar,
                            pitch_deg=legacy_hp[0] if legacy_hp else None,
                            yaw_deg=legacy_hp[1] if legacy_hp else None,
                            roll_deg=legacy_hp[2] if legacy_hp else None,
                            active_mode="hybrid",
                            svm_left_label=svm_out.left.label if svm_out else "",
                            svm_right_label=svm_out.right.label if svm_out else "",
                            svm_left_margin=svm_out.left.decision_margin if svm_out else None,
                            svm_right_margin=svm_out.right.decision_margin if svm_out else None,
                            svm_agg_label=svm_out.aggregate_label if svm_out else "UNKNOWN",
                            svm_agg_margin=svm_out.aggregate_margin if svm_out else None,
                            svm_agg_reason=svm_out.aggregation_reason if svm_out else "NO_FACE",
                            roi_quality_left=svm_out.left.quality_status if svm_out else "",
                            roi_quality_right=svm_out.right.quality_status if svm_out else "",
                            roi_reason_left=svm_out.left.reason_code if svm_out else "",
                            roi_reason_right=svm_out.right.reason_code if svm_out else "",
                            svm_infer_ms=svm_out.total_inference_ms if svm_out else None,
                        )
                    )
                    ref_arb = AlertArbitrator.arbitrate(
                        eye_alert_level=ref_snap.alert_level,
                        head_alert_active=ref_hsnap.distraction_active,
                    )

                    # Strict per-frame exact assertions post-calibration
                    s_e = eng_out.snapshot
                    self.assertEqual(s_e.eye_state, ref_snap.eye_state, f"frame={n_checked} eye_state")
                    self.assertEqual(s_e.ear_eye_state, ref_snap.ear_eye_state, f"frame={n_checked} ear_eye_state")
                    self.assertEqual(s_e.drowsiness_state, ref_snap.drowsiness_state, f"frame={n_checked} drowsiness_state")
                    self.assertEqual(s_e.alert_level, ref_snap.alert_level, f"frame={n_checked} alert_level")
                    self.assertEqual(s_e.blink_count, ref_snap.blink_count, f"frame={n_checked} blink_count")
                    self.assertEqual(s_e.episode_count, ref_snap.episode_count, f"frame={n_checked} episode_count")
                    self.assertAlmostEqual(s_e.ear_threshold, ref_snap.ear_threshold, places=9)
                    self.assertAlmostEqual(s_e.observed_closed_sec, ref_snap.observed_closed_sec, places=9)
                    self.assertAlmostEqual(s_e.closure_evidence_sec, ref_snap.closure_evidence_sec, places=9)
                    self.assertEqual(s_e.svm_agg_label, ref_snap.svm_agg_label)
                    self.assertEqual(eng_out.arbitrated_alert.active_source, ref_arb.active_source)

                # Head pose parity on EVERY single frame (including during calibration!)
                h_e = eng_out.head_snapshot
                self.assertEqual(h_e.head_state, ref_hsnap.head_state, f"frame={n_checked} head_state")
                self.assertEqual(h_e.head_orientation, ref_hsnap.head_orientation)
                self.assertEqual(h_e.distraction_active, ref_hsnap.distraction_active)
                n_checked += 1
        finally:
            src.release()
            engine.close()
            ref_lm.close()

        self.assertEqual(n_checked, 180)


class TestWorkerAndBoundedBuffer(unittest.TestCase):
    """Sections 4 & 12: LatestFrameSlot max_size=1, cooperative worker EOF, multi-cycle & errors."""

    def test_01_latest_frame_slot_bounded_max_size_one_drops_stale_display_frames(self) -> None:
        _get_qapp()
        slot = LatestFrameSlot()
        self.assertEqual(slot.max_size, 1)
        p1 = _make_dummy_packet(alert_level=0)
        p2 = _make_dummy_packet(alert_level=1)
        p3 = _make_dummy_packet(alert_level=2)

        self.assertTrue(slot.push(p1))   # slot was empty
        self.assertFalse(slot.push(p2))  # overwrote p1 -> drop=1
        self.assertFalse(slot.push(p3))  # overwrote p2 -> drop=2
        self.assertEqual(slot.display_frames_dropped, 2)

        popped = slot.pop()
        self.assertIsNotNone(popped)
        assert popped is not None
        self.assertEqual(popped.snapshot.alert_level, 2)
        self.assertIsNone(slot.pop())

    def test_02_worker_real_video_eof_and_three_start_stop_cycles(self) -> None:
        app = _get_qapp()
        if not SAMPLE_NITYMED_VIDEO.exists():
            self.skipTest(f"Sample public video not present: {SAMPLE_NITYMED_VIDEO}")

        config = BaselineConfig.load(DEFAULT_CONFIG_PATH)
        config.enable_audio = False

        # 1) EOF completion on short synthetic 10-frame video (verifies tracking loss + EOF cleanly)
        with tempfile.TemporaryDirectory() as tmp:
            short_vid = Path(tmp) / "short_eof.avi"
            writer = cv2.VideoWriter(str(short_vid), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (320, 240))
            try:
                for _ in range(10):
                    writer.write(np.full((240, 320, 3), 50, dtype=np.uint8))
            finally:
                writer.release()

            summaries: list[SessionFinishedSummary] = []
            w_eof = MonitoringWorker(
                source=str(short_vid),
                config=config,
                mode="hybrid",
                compare_mode=True,
                run_calibration=False,
                enable_log=False,
            )
            w_eof.session_finished.connect(summaries.append)
            w_eof.start()
            self.assertTrue(w_eof.wait(15000))
            app.processEvents()
            self.assertEqual(len(summaries), 1)
            self.assertEqual(summaries[0].ended_reason, "EOF")
            self.assertEqual(summaries[0].frames_processed, 10)
            self.assertEqual(summaries[0].faces_detected, 0)  # blank frames -> TRACKING_LOST
            self.assertFalse(w_eof.isRunning())

        # 2) Three Start -> Stop -> Restart cycles cleanly without QThread.terminate()
        for cycle in range(3):
            summaries_c: list[SessionFinishedSummary] = []
            worker = MonitoringWorker(
                source=str(SAMPLE_NITYMED_VIDEO),
                config=config,
                mode="hybrid",
                compare_mode=True,
                run_calibration=True,
                enable_log=False,
                max_frames=12,
            )
            worker.session_finished.connect(summaries_c.append)
            worker.start()
            self.assertTrue(worker.wait(20000), f"Cycle {cycle} worker did not exit cleanly")
            app.processEvents()
            self.assertFalse(worker.isRunning())
            self.assertEqual(len(summaries_c), 1)
            self.assertGreater(summaries_c[0].frames_processed, 0)

    def test_03_worker_missing_video_emits_vietnamese_error_cleanly(self) -> None:
        app = _get_qapp()
        config = BaselineConfig.load(DEFAULT_CONFIG_PATH)
        config.enable_audio = False
        errors: list[str] = []
        summaries: list[SessionFinishedSummary] = []
        worker = MonitoringWorker(
            source="Z:/nonexistent_folder/missing_video_nhom13.mp4",
            config=config,
            enable_log=False,
        )
        worker.error_occurred.connect(errors.append)
        worker.session_finished.connect(summaries.append)
        worker.start()
        self.assertTrue(worker.wait(10000))
        app.processEvents()
        self.assertEqual(len(errors), 1)
        self.assertIn("Không thể mở nguồn", errors[0])
        self.assertEqual(len(summaries), 1)
        self.assertEqual(summaries[0].ended_reason, "ERROR")


class TestOffscreenPySide6Dashboard(unittest.TestCase):
    """Sections 5-12: Offscreen 5-screen PySide6 UI transitions, layouts, analytics, settings."""

    def test_01_main_window_five_screens_1366x768_and_1920x1080_and_mode_toggle(self) -> None:
        app = _get_qapp()
        config = BaselineConfig.load(DEFAULT_CONFIG_PATH)
        config.enable_audio = False
        prefs = UIPreferences(enable_audio=False, enable_head_distraction_warning=False)

        win = MainWindow(config=config, prefs=prefs)
        try:
            win.show()
            app.processEvents()
            self.assertEqual(win.size().width(), 1366)
            self.assertEqual(win.size().height(), 768)

            # Switch across all 5 screens cleanly
            for key in ("live", "video", "history", "stats", "settings", "live"):
                win.switch_screen(key)
                app.processEvents()

            # Basic <-> Technical mode toggle preserves single window & updates visibility
            self.assertFalse(win.live_view.tech_card.isVisible())
            win.live_view.tech_chk.setChecked(True)
            app.processEvents()
            self.assertTrue(win.live_view.tech_card.isVisible())

            # Inject simultaneous Eye L2 + Head distraction + UNRELIABLE calibration packet
            pkt = _make_dummy_packet(
                eye_state="CLOSED",
                drowsiness_state="DROWSINESS_WARNING",
                alert_level=2,
                head_state="DISTRACTION_WARNING",
                head_alert_active=True,
                cal_unreliable=True,
            )
            win.live_view.render_packet(pkt)
            app.processEvents()
            self.assertIn("CẤP 2", win.live_view.eye_alert_badge.text())
            self.assertIn("Nguy cơ mất tập trung", win.live_view.head_alert_badge.text())
            self.assertIn("không đáng tin cậy", win.live_view.canvas._top_banner_text.lower())

            # Inject TRACKING_LOST packet -> R03/honesty: never say safe/normal
            pkt_lost = _make_dummy_packet(tracking_status="TRACKING_LOST", eye_state="UNKNOWN")
            win.live_view.render_packet(pkt_lost)
            app.processEvents()
            self.assertIn("Mất dấu", win.live_view.eye_alert_badge.text())

            # Resize to 1920x1080 and minimum 1024x640 cleanly
            win.resize(1920, 1080)
            app.processEvents()
            self.assertEqual(win.size().width(), 1920)
            win.resize(1024, 640)
            app.processEvents()
            self.assertEqual(win.size().width(), 1024)
        finally:
            win.close()
            app.processEvents()

    def test_02_history_and_statistics_handle_empty_corrupted_and_valid_csv(self) -> None:
        app = _get_qapp()
        with tempfile.TemporaryDirectory() as tmp:
            log_dir = Path(tmp)
            # 1) Empty directory
            loader_empty = SessionHistoryLoader(log_dir)
            loaded_empty: list = []
            loader_empty.loaded.connect(loaded_empty.append)
            loader_empty.start()
            self.assertTrue(loader_empty.wait(5000))
            app.processEvents()
            self.assertEqual(loaded_empty, [[]])

            # 2) Corrupted CSV does not crash parser
            bad_csv = log_dir / "session_bad.csv"
            bad_csv.write_text("not,a,valid,header\n\x00broken,,,", encoding="utf-8")
            rec_bad = parse_session_csv_record(bad_csv)
            self.assertIsNotNone(rec_bad)
            assert rec_bad is not None
            self.assertEqual(rec_bad.row_count, 1)

            # 3) Valid CSV written by canonical SessionLogger
            logger = SessionLogger(log_dir=log_dir, source_type="webcam")
            try:
                for idx in range(5):
                    snap = _make_dummy_packet(alert_level=1 if idx >= 3 else 0).snapshot
                    snap.timestamp_sec = float(idx) * 0.5
                    logger.log_snapshot(snap, source_ts_ms=idx * 500, fps=30.0, force=True, frame_index=idx)
            finally:
                logger.close()

            records_loaded: list = []
            loader = SessionHistoryLoader(log_dir)
            loader.loaded.connect(records_loaded.append)
            loader.start()
            self.assertTrue(loader.wait(5000))
            app.processEvents()
            self.assertEqual(len(records_loaded), 1)
            self.assertGreaterEqual(len(records_loaded[0]), 2)

            hv = HistoryView(log_dir=log_dir)
            sv = StatisticsView()
            hv.set_records(records_loaded[0])
            sv.set_records(records_loaded[0])
            app.processEvents()
            self.assertGreaterEqual(hv.table.rowCount(), 2)
            self.assertGreaterEqual(sv.session_combo.count(), 2)
            hv.close()
            sv.close()

    def test_03_preferences_validation_volume_cap_and_r05_default_false(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            pref_path = Path(tmp) / "ui_prefs.json"
            # Out-of-range camera or volume scale must be explicitly rejected
            with self.assertRaises(ValueError):
                UIPreferences(default_camera_index=-5).validate()
            with self.assertRaises(ValueError):
                UIPreferences(audio_volume_scale=1.5).validate()

            # Valid save/load roundtrip and strict cap <= audio_max_volume (0.45)
            prefs = UIPreferences(
                default_camera_index=1,
                audio_volume_scale=1.0,
                enable_head_distraction_warning=False,
            )
            prefs.save(pref_path)
            loaded = UIPreferences.load(pref_path)
            self.assertEqual(loaded.default_camera_index, 1)
            self.assertFalse(loaded.enable_head_distraction_warning)

            base_cfg = BaselineConfig.load(DEFAULT_CONFIG_PATH)
            runtime_cfg = loaded.apply_to_runtime_config(base_cfg)
            self.assertLessEqual(runtime_cfg.audio_l1_volume, base_cfg.audio_max_volume)
            self.assertLessEqual(runtime_cfg.audio_l2_volume, base_cfg.audio_max_volume)
            self.assertLessEqual(runtime_cfg.audio_l3_volume, base_cfg.audio_max_volume)
            self.assertFalse(runtime_cfg.enable_head_pose_warning)

            # Confirm default UIPreferences obeys R05 (head pose warning OFF by default)
            defaults = UIPreferences()
            self.assertFalse(defaults.enable_head_distraction_warning)

    def test_04_run_bat_reports_missing_pyside6_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sandbox = Path(tmp) / "DMS Missing PySide6 (Nhóm 13)"
            (sandbox / "src" / "ui").mkdir(parents=True)
            (sandbox / "models").mkdir(parents=True)
            shutil.copy2(PROJECT_ROOT / "run.bat", sandbox / "run.bat")
            (sandbox / "src" / "ui" / "app.py").write_text("print('ok')\n", encoding="utf-8")
            venv_junction = sandbox / ".venv"
            subprocess.run(
                ["cmd.exe", "/c", "mklink", "/J", str(venv_junction), str(PROJECT_ROOT / ".venv")],
                check=True,
                capture_output=True,
            )
            try:
                (sandbox / "PySide6.py").write_text("raise ImportError('Simulated missing PySide6')\n", encoding="utf-8")
                env = os.environ.copy()
                env["DMS_NO_PAUSE"] = "1"
                res = subprocess.run(
                    ["cmd.exe", "/c", str(sandbox / "run.bat")],
                    text=True,
                    capture_output=True,
                    cwd=str(sandbox),
                    env=env,
                    encoding="utf-8",
                    errors="replace",
                    timeout=15,
                )
                self.assertEqual(res.returncode, 1, msg=res.stdout + res.stderr)
                self.assertIn("PySide6", res.stdout)
                self.assertIn("setup.bat", res.stdout)
            finally:
                if venv_junction.exists():
                    os.rmdir(venv_junction)


if __name__ == "__main__":
    unittest.main()
