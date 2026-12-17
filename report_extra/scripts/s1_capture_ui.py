"""Section 1: capture PySide6 screenshots (Qt offscreen, QWidget.grab, 1366x768) on Dev demo clips.

Uses the real MainWindow -> VideoAnalysisView -> MonitoringWorker -> MonitoringEngine path,
fast mode (no realtime pacing), audio OFF, logging OFF, R05 at its default (OFF), overlay ON.
No source timestamp is altered; the worker is only paused while a displayed packet is grabbed.
The display slot keeps only the latest packet, so a captured packet may be a few frames after
the first frame of a state; the exact source second / frame index is recorded for each image.

  a) calibration in progress  : clip 02, first displayed packet with C1 phase != DONE and ts >= 2.0 s
  b) normal monitoring        : clip 02, first displayed packet after C1 DONE, eye OPEN, level 0, ts >= 3.6 s
  c) L2 warning               : clip 02, first displayed packet with eye alert level 2
  c') L3 warning              : clip 03, first displayed packet with eye alert level 3
  d) video summary (EOF)      : clip 04 analysed to the end (16.7 s)
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from _common import OUT, REPO, git_head, sha256_file

from PySide6.QtCore import QEvent
from PySide6.QtWidgets import QApplication

from src.config import BaselineConfig, DEFAULT_CONFIG_PATH
from src.ui.main_window import MainWindow
from src.ui.preferences import UIPreferences

DEMO = REPO / "data/demo_videos"
CLIP02 = DEMO / "02_nham_mat_keo_dai_cui_dau_P1043115.mp4"
CLIP03 = DEMO / "03_canh_bao_tang_cap_P1042793.mp4"
CLIP04 = DEMO / "04_ngap_ban_dem_P1043120.mp4"
SIZE = (1366, 768)
NOTES: list[dict] = []


def pump(app, ready, timeout=300):
    deadline = monotonic() + timeout
    while not ready():
        if monotonic() > deadline:
            raise TimeoutError("Timed out waiting for Qt")
        app.processEvents()
        sleep(.003)
    app.processEvents()
    app.sendPostedEvents(None, QEvent.Type.DeferredDelete)


def grab(app, window, name, extra):
    window.resize(*SIZE)
    for _ in range(3):
        app.processEvents()
    pix = window.grab()
    if (pix.width(), pix.height()) != SIZE:
        raise AssertionError(f"grab size {pix.width()}x{pix.height()} (use 100% Qt scale)")
    path = OUT / f"ui_{name}.png"
    if not pix.save(str(path)):
        raise OSError(path)
    NOTES.append({"file": path.name, **extra})
    print(path.name, extra)


def describe(pkt) -> dict:
    s, arb, cal = pkt.snapshot, pkt.arbitrated_alert, pkt.calibration_info
    return {
        "source_sec": round(s.timestamp_sec, 3),
        "fid_0based_DERIVED": int(round(s.timestamp_sec * pkt.video_fps)) if pkt.video_fps else None,
        "frames_processed": pkt.frame_index,
        "calibration_phase": cal.phase if cal else None,
        "calibration_progress": round(cal.progress, 3) if cal else None,
        "tracking_status": s.tracking_status,
        "eye_state": s.eye_state,
        "drowsiness_state": s.drowsiness_state,
        "eye_alert_level": arb.eye_alert_level,
        "active_source": arb.active_source,
        "closure_evidence_sec_E": round(s.closure_evidence_sec, 3),
        "observed_closed_sec_O": round(s.observed_closed_sec, 3),
        "ear_threshold_T": round(s.ear_threshold, 4),
        "blink_count": s.blink_count,
        "episode_count": s.episode_count,
    }


def run_clip(app, window, clip: Path, targets: dict, to_eof=False):
    """targets: name -> predicate(pkt). Captures each once, then stops (or runs to EOF)."""
    view = window.video_view
    view.set_video_path(clip)
    done, pending, captured = [], [], set()
    original = view.render_packet

    def render(pkt):
        if pending:
            return
        original(pkt)
        for name, pred in targets.items():
            if name not in captured and pred(pkt):
                view._worker.set_paused(True)
                pending.append((name, pkt))
                break

    view.render_packet = render
    view.session_completed.connect(done.append)
    try:
        view.start_btn.click()
        while not done:
            pump(app, lambda: pending or done)
            if pending:
                name, pkt = pending[0]
                grab(app, window, name, {"video": clip.name, **describe(pkt)})
                captured.add(name)
                pending.clear()
                if captured == set(targets) and not to_eof:
                    view._worker.set_paused(False)
                    view.stop_analysis(5000)
                    pump(app, lambda: bool(done))
                    break
                view._worker.set_paused(False)
    finally:
        view.render_packet = original
        view.session_completed.disconnect(done.append)
    if captured != set(targets):
        raise AssertionError(f"{clip.name}: captured {captured}, wanted {set(targets)}")
    return done[0]


def main():
    app = QApplication([])
    app.setQuitOnLastWindowClosed(False)
    with TemporaryDirectory() as folder:
        cfg = BaselineConfig.load(DEFAULT_CONFIG_PATH)
        cfg.log_dir = folder
        prefs = UIPreferences(enable_audio=False, enable_logging=False)
        window = MainWindow(cfg, prefs)
        window.resize(*SIZE)
        window.show()
        try:
            window.switch_screen("video")
            pump(app, lambda: True)
            cal = lambda p: p.calibration_info is not None and p.calibration_info.phase != "DONE" \
                and p.snapshot.timestamp_sec >= 2.0
            normal = lambda p: (p.calibration_info is None or p.calibration_info.phase == "DONE") \
                and p.snapshot.timestamp_sec >= 3.6 and p.snapshot.eye_state == "OPEN" \
                and p.arbitrated_alert.eye_alert_level == 0 and p.snapshot.tracking_status == "TRACKING_OK"
            run_clip(app, window, CLIP02, {
                "a_calibrating": cal,
                "b_monitoring_normal": normal,
                "c_alert_L2": lambda p: p.arbitrated_alert.eye_alert_level == 2,
            })
            run_clip(app, window, CLIP03, {
                "c_alert_L3": lambda p: p.arbitrated_alert.eye_alert_level == 3,
            })
            summary = run_clip(app, window, CLIP04, {}, to_eof=True)
            pump(app, lambda: True)
            grab(app, window, "d_video_summary_eof", {
                "video": CLIP04.name, "ended_reason": summary.ended_reason,
                "frames_processed": summary.frames_processed,
                "blink_count": summary.blink_count,
                "eye_episode_count": summary.eye_episode_count,
                "calibration_ok": summary.calibration_ok,
                "avg_inference_fps_NOT_A_BENCHMARK": round(summary.avg_inference_fps, 2),
            })
        finally:
            if not window.close():
                raise RuntimeError("Window cleanup failed")
    meta = {
        "head_commit": git_head(),
        "qt_platform": os.environ.get("QT_QPA_PLATFORM"),
        "settings": {"mode": "hybrid + C1 (UI default)", "audio": False, "logging": False,
                     "realtime_pacing": False, "head_pose_R05": False, "overlay": True},
        "video_sha256": {p.name: sha256_file(p) for p in (CLIP02, CLIP03, CLIP04)},
        "captures": NOTES,
    }
    (OUT / "ui_captures.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print("wrote report_extra/ui_captures.json")


if __name__ == "__main__":
    main()
