"""Capture privacy-safe real offscreen PySide6 screenshots of all 5 dashboard screens (DMS-UI-01).

Uses ONLY clean synthetic schematic video/ROI placeholders (ZERO personal or dataset face images)
so screenshots can be safely reviewed and committed in artifacts/ui_screenshots/.
"""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
from PySide6.QtWidgets import QApplication

from src.calibration import CalibrationProfile, CalibrationProgressInfo
from src.config import BaselineConfig, DEFAULT_CONFIG_PATH
from src.head_pose import AlertArbitrator, HeadPoseSnapshot
from src.temporal_detector import DriverStateSnapshot
from src.ui.main_window import MainWindow
from src.ui.preferences import UIPreferences
from src.ui.widgets import bgr_to_owned_qimage
from src.ui.worker import DisplayFramePacket, SessionHistoryRecord

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = PROJECT_ROOT / "artifacts" / "ui_screenshots"


def _make_synthetic_camera_frame(w: int = 960, h: int = 540, eyes_closed: bool = False) -> np.ndarray:
    """Create a clean, privacy-safe synthetic driver silhouette frame (no real faces)."""
    img = np.full((h, w, 3), (24, 21, 18), dtype=np.uint8)
    # Subtle grid
    for x in range(0, w, 60):
        cv2.line(img, (x, 0), (x, h), (33, 30, 26), 1)
    for y in range(0, h, 60):
        cv2.line(img, (0, y), (w, y), (33, 30, 26), 1)

    cx, cy = w // 2, h // 2 - 10
    # Schematic head silhouette
    cv2.ellipse(img, (cx, cy), (110, 145), 0, 0, 360, (58, 52, 46), -1, cv2.LINE_AA)
    cv2.ellipse(img, (cx, cy), (110, 145), 0, 0, 360, (98, 92, 86), 2, cv2.LINE_AA)
    # Schematic eyes + landmark contour highlight
    eye_col = (68, 68, 239) if eyes_closed else (94, 197, 34)
    for ex in (cx - 42, cx + 42):
        ey = cy - 22
        if eyes_closed:
            cv2.line(img, (ex - 22, ey), (ex + 22, ey), eye_col, 3, cv2.LINE_AA)
        else:
            cv2.ellipse(img, (ex, ey), (22, 10), 0, 0, 360, (220, 226, 234), -1, cv2.LINE_AA)
            cv2.circle(img, (ex, ey), 6, (40, 38, 35), -1, cv2.LINE_AA)
            cv2.ellipse(img, (ex, ey), (22, 10), 0, 0, 360, eye_col, 2, cv2.LINE_AA)
    # Nose & mouth guide
    cv2.line(img, (cx, cy - 10), (cx, cy + 28), (110, 105, 100), 2, cv2.LINE_AA)
    cv2.ellipse(img, (cx, cy + 62), (28, 8), 0, 0, 180, (130, 120, 115), 2, cv2.LINE_AA)
    # Non-intrusive synthetic watermark in corner
    cv2.putText(
        img,
        "SYNTHETIC PREVIEW FRAME (PRIVACY-SAFE)",
        (16, h - 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (120, 130, 145),
        1,
        cv2.LINE_AA,
    )
    return img


def _make_synthetic_eye_roi(closed: bool = False) -> np.ndarray:
    roi = np.full((64, 64, 3), (48, 44, 40), dtype=np.uint8)
    if closed:
        cv2.line(roi, (10, 32), (54, 32), (210, 200, 195), 3, cv2.LINE_AA)
        cv2.rectangle(roi, (1, 1), (62, 62), (68, 68, 239), 2)
    else:
        cv2.ellipse(roi, (32, 32), (22, 10), 0, 0, 360, (230, 234, 240), -1, cv2.LINE_AA)
        cv2.circle(roi, (32, 32), 7, (45, 42, 40), -1, cv2.LINE_AA)
        cv2.rectangle(roi, (1, 1), (62, 62), (94, 197, 34), 2)
    return roi


def _make_packet(*, alert_level: int = 0, head_alert: bool = False, cal_unreliable: bool = False) -> DisplayFramePacket:
    closed = alert_level > 0
    frame = _make_synthetic_camera_frame(eyes_closed=closed)
    roi = _make_synthetic_eye_roi(closed=closed)
    eye_s = "CLOSED" if closed else "OPEN"
    drowsy = "DROWSINESS_WARNING" if alert_level >= 2 else ("PROLONGED_EYE_CLOSURE" if alert_level == 1 else "NORMAL")
    snap = DriverStateSnapshot(
        timestamp_sec=42.8,
        dt_sec=0.033,
        tracking_status="TRACKING_OK",
        eye_state=eye_s,
        drowsiness_state=drowsy,
        head_state="DISTRACTION_WARNING" if head_alert else "FORWARD",
        alert_level=alert_level,
        ear_left=0.132 if closed else 0.289,
        ear_right=0.141 if closed else 0.296,
        ear_avg=0.137 if closed else 0.293,
        ear_threshold=0.221,
        ear_open_threshold=0.243,
        mar=0.21,
        rel_pitch_deg=-3.2 if not head_alert else -12.4,
        rel_yaw_deg=1.8 if not head_alert else 34.6,
        rel_roll_deg=0.9 if not head_alert else 6.1,
        observed_closed_sec=2.35 if alert_level >= 2 else 0.0,
        closure_evidence_sec=2.35 if alert_level >= 2 else 0.0,
        head_deviation_sec=2.45 if head_alert else 0.0,
        tracking_lost_sec=0.0,
        blink_count=14,
        episode_count=1 if alert_level > 0 else 0,
        active_mode="hybrid",
        ear_eye_state=eye_s,
        svm_left_label=eye_s,
        svm_right_label=eye_s,
        svm_left_margin=0.68 if closed else -0.94,
        svm_right_margin=0.74 if closed else -1.12,
        svm_agg_label=eye_s,
        svm_agg_margin=0.71 if closed else -1.03,
        svm_agg_reason="BOTH_VALID_MEAN_MARGIN",
        roi_quality_left="OK",
        roi_quality_right="OK",
        hybrid_reason="BOTH_CLOSED" if closed else "BOTH_OPEN",
    )
    hsnap = HeadPoseSnapshot(
        timestamp_sec=42.8,
        head_orientation="HEAD_RIGHT" if head_alert else "FORWARD",
        head_state="DISTRACTION_WARNING" if head_alert else "FORWARD",
        calibration_status="OK",
        raw_pitch_deg=-3.2 if not head_alert else -12.4,
        raw_yaw_deg=1.8 if not head_alert else 34.6,
        raw_roll_deg=0.9 if not head_alert else 6.1,
        rel_pitch_deg=-3.2 if not head_alert else -12.4,
        rel_yaw_deg=1.8 if not head_alert else 34.6,
        rel_roll_deg=0.9 if not head_alert else 6.1,
        head_deviation_sec=2.45 if head_alert else 0.0,
        stable_forward_sec=0.0 if head_alert else 4.2,
        distraction_episode_count=1 if head_alert else 0,
        distraction_active=head_alert,
        event="HEAD_DISTRACTION_WARNING" if head_alert else "",
    )
    arb = AlertArbitrator.arbitrate(eye_alert_level=alert_level, head_alert_active=head_alert)
    cal = CalibrationProfile(
        calibrated=not cal_unreliable,
        ear_base_avg=0.295,
        ear_base_left=0.292,
        ear_base_right=0.298,
        ear_threshold=0.221,
        sample_count=18 if cal_unreliable else 64,
        neutral_pitch_deg=-1.0,
        neutral_yaw_deg=0.5,
        neutral_roll_deg=0.2,
        unreliable=cal_unreliable,
        failure_reason="HIGH_EAR_IQR" if cal_unreliable else "",
    )
    return DisplayFramePacket(
        frame_qimage=bgr_to_owned_qimage(frame),
        left_roi_qimage=bgr_to_owned_qimage(roi),
        right_roi_qimage=bgr_to_owned_qimage(roi),
        snapshot=snap,
        head_snapshot=hsnap,
        arbitrated_alert=arb,
        calibration_profile=cal,
        calibration_info=CalibrationProgressInfo(phase="DONE", progress=1.0, sample_count=64, min_samples=25, elapsed_sec=3.0, max_duration_sec=10.0),
        inference_fps=36.8,
        inference_ms=22.4,
        elapsed_session_sec=42.8,
        frame_index=1284,
        total_video_frames=1800,
        video_fps=30.0,
        display_frames_dropped=0,
    )


def _demo_history_records() -> list[SessionHistoryRecord]:
    ts = [round(i * 0.5, 1) for i in range(120)]
    ear = [round(0.28 + 0.02 * np.sin(i * 0.2) - (0.14 if 45 <= i <= 52 else 0.0), 3) for i in range(120)]
    yaw = [round(4.0 * np.sin(i * 0.15) + (32.0 if 80 <= i <= 88 else 0.0), 1) for i in range(120)]
    pitch = [round(-2.0 + 3.0 * np.cos(i * 0.12), 1) for i in range(120)]
    alerts = [2 if 48 <= i <= 52 else (1 if 46 <= i < 48 else 0) for i in range(120)]
    return [
        SessionHistoryRecord(
            session_id="session_20261215_120000_001",
            csv_path="logs/session_20261215_120000_001.csv",
            created_at="2026-12-15 12:00:00",
            source_type="video",
            active_mode="hybrid",
            duration_sec=60.0,
            row_count=240,
            blink_count=16,
            eye_episodes=1,
            head_episodes=1,
            tracking_ok_pct=98.3,
            l1_rows=8,
            l2_rows=10,
            l3_rows=0,
            head_warn_rows=14,
            ts_series=ts,
            ear_series=ear,
            yaw_series=yaw,
            pitch_series=pitch,
            alert_series=alerts,
        ),
        SessionHistoryRecord(
            session_id="session_20261215_114000_002",
            csv_path="logs/session_20261215_114000_002.csv",
            created_at="2026-12-15 11:40:00",
            source_type="webcam",
            active_mode="hybrid",
            duration_sec=185.4,
            row_count=741,
            blink_count=49,
            eye_episodes=2,
            head_episodes=0,
            tracking_ok_pct=96.5,
            l1_rows=14,
            l2_rows=6,
            l3_rows=2,
            head_warn_rows=0,
            ts_series=ts[:80],
            ear_series=ear[:80],
            yaw_series=yaw[:80],
            pitch_series=pitch[:80],
            alert_series=alerts[:80],
        ),
    ]


def _save(win: MainWindow, app: QApplication, filename: str) -> None:
    app.processEvents()
    app.processEvents()
    pix = win.grab()
    out = OUT_DIR / filename
    pix.save(str(out), "PNG")
    print(f"[Saved] {out.name} ({pix.width()}x{pix.height()})")


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    app = QApplication.instance() or QApplication(["capture_ui_screenshots"])
    cfg = BaselineConfig.load(DEFAULT_CONFIG_PATH)
    cfg.enable_audio = False
    prefs = UIPreferences(enable_audio=False, technical_mode=False, enable_head_distraction_warning=False)

    win = MainWindow(config=cfg, prefs=prefs)
    win.resize(1366, 768)
    win.show()
    app.processEvents()

    # 1) Live Basic 1366x768
    win.switch_screen("live")
    win.live_view.tech_chk.setChecked(False)
    win.live_view.render_packet(_make_packet(alert_level=0, head_alert=False))
    win._update_header_status("MONITORING", "Đang giám sát")
    _save(win, app, "01_live_basic_1366x768.png")

    # 2) Live Technical 1366x768
    win.live_view.tech_chk.setChecked(True)
    win.live_view.render_packet(_make_packet(alert_level=0, head_alert=False))
    _save(win, app, "02_live_technical_1366x768.png")

    # 3) Simultaneous Eye L2 + Head Distraction + UNRELIABLE calibration banner 1366x768
    win.live_view.head_warn_chk.setChecked(True)
    win.live_view.render_packet(_make_packet(alert_level=2, head_alert=True, cal_unreliable=True))
    _save(win, app, "03_alert_eye_l2_and_head_1366x768.png")

    # 4) Video Analysis 1366x768
    win.switch_screen("video")
    win.video_view.file_lbl.setText("P1043089_720.mp4 (video mẫu phân tích)")
    win.video_view.state_badge.set_badge("Đang phân tích", "accent")
    win.video_view.render_packet(_make_packet(alert_level=1, head_alert=False))
    _save(win, app, "04_video_analysis_1366x768.png")

    # 5) History 1366x768 (strictly synthetic demo records — never exposes local Owner logs!)
    demo_recs = _demo_history_records()
    win.history_view._log_dir = Path("Z:/nonexistent_demo_only_no_real_logs")
    win.switch_screen("history")
    if win.history_view._loader is not None:
        win.history_view._loader.wait(5000)
        app.processEvents()
    win.history_view.set_records(demo_recs)
    _save(win, app, "05_history_1366x768.png")

    # 6) Statistics 1366x768
    win.switch_screen("stats")
    if win.history_view._loader is not None:
        win.history_view._loader.wait(5000)
        app.processEvents()
    win.stats_view.set_records(demo_recs)
    _save(win, app, "06_statistics_1366x768.png")

    # 7) Settings 1366x768
    win.switch_screen("settings")
    _save(win, app, "07_settings_1366x768.png")

    # 8) Live Technical 1920x1080
    win.switch_screen("live")
    win.resize(1920, 1080)
    win.live_view.tech_chk.setChecked(True)
    win.live_view.render_packet(_make_packet(alert_level=0, head_alert=False))
    _save(win, app, "08_live_technical_1920x1080.png")

    win.close()
    app.processEvents()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
