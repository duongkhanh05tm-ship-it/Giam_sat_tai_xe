"""Repeated offscreen Start/Stop and full public Dev sessions with per-cycle telemetry."""
import argparse
import gc
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import psutil
from PySide6.QtCore import QCoreApplication, QEvent, QEventLoop, QTimer
from PySide6.QtWidgets import QApplication

from src.config import BaselineConfig, DEFAULT_CONFIG_PATH
from src.evaluation.run_handover_parity import DEV, ROOT
from src.ui.main_window import MainWindow
from src.ui.preferences import UIPreferences
from src.ui.worker import MonitoringWorker, SessionHistoryLoader


def run(minutes):
    app = QApplication.instance() or QApplication([])
    app.setQuitOnLastWindowClosed(False)
    proc = psutil.Process()
    proc.cpu_percent()
    config = BaselineConfig.load(DEFAULT_CONFIG_PATH)
    config.log_dir = "logs/qa01_soak"
    prefs = UIPreferences(enable_audio=False, enable_logging=False, enable_head_distraction_warning=True)
    path = ROOT / next(s.rel_video_path for s in DEV if s.session_id == "nit_s08_2787")
    output = Path("artifacts/evaluation/handover_soak.json")
    samples, cycles, errors = [], [], []
    start = time.monotonic()

    def elapsed():
        return round(time.monotonic() - start, 2)

    def sample():
        samples.append([elapsed(), round(proc.memory_info().rss / 2**20, 2),
                        proc.num_threads(), proc.num_handles(), proc.cpu_percent()])

    def on_exception(kind, exc, traceback):
        errors.append(str(exc))
        sys.__excepthook__(kind, exc, traceback)

    sys.excepthook = on_exception
    timer = QTimer()
    timer.timeout.connect(sample)
    timer.start(15000)
    sample()
    window = MainWindow(config=config, prefs=prefs)
    window.show()
    index = 0
    while index < 20 or elapsed() < minutes * 60:
        index += 1
        stop_early = index <= 20
        live = index % 2 == 1
        view = window.live_view if live else window.video_view
        window.switch_screen("live" if live else "video")
        loop = QEventLoop()
        done = []

        def complete(summary):
            done.append(summary)
            loop.quit()

        view.session_completed.connect(complete)
        if live:
            view.tech_chk.setChecked(index % 4 == 1)
            view.start_monitoring(source_override=str(path))
        else:
            view.set_video_path(path)
            view.pace_audio_chk.setChecked(not stop_early)
            view.start_btn.click()
        worker = view._worker
        slot = worker.frame_slot
        timed_out = False

        def tick():
            nonlocal timed_out
            if time.monotonic() - session_start > 300:
                timed_out = True
                worker.request_stop()
                loop.quit()
            elif stop_early and slot.frames_pushed >= 25:
                worker.request_stop()

        session_start = time.monotonic()
        control = QTimer()
        control.timeout.connect(tick)
        control.start(50)
        if stop_early:
            for screen in ("history", "stats", "settings", "live", "video"):
                window.switch_screen(screen)
        loop.exec()
        control.stop()
        view.session_completed.disconnect(complete)
        if timed_out or errors or len(done) != 1 or done[0].ended_reason != ("STOPPED" if stop_early else "EOF"):
            raise RuntimeError((index, errors, done))
        if not stop_early and done[0].frames_processed != 3288:
            raise RuntimeError(done)
        app.processEvents()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        del worker, slot, loop, control
        if index in (10, 20):
            if not window.close():
                raise RuntimeError("Window did not close")
            window.deleteLater()
            QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
            window = MainWindow(config=config, prefs=prefs)
            window.show()
        gc.collect()
        cycles.append([index, elapsed(), "live" if live else "video", done[0].ended_reason,
                       done[0].frames_processed, done[0].display_frames_dropped,
                       round(proc.memory_info().rss / 2**20, 2), proc.num_threads(), proc.num_handles(),
                       len(window.findChildren(MonitoringWorker)), len(window.findChildren(SessionHistoryLoader))])
        print(cycles[-1], flush=True)
        output.write_text(json.dumps(dict(
            platform=app.platformName(), video=path.name, errors=errors,
            cycle_columns=["index", "s", "view", "end", "frames", "display_drops", "rss_mib",
                           "threads", "handles", "retained_workers", "retained_loaders"],
            cycles=cycles, sample_columns=["s", "rss_mib", "threads", "handles", "cpu_pct"],
            samples=samples), separators=(",", ":")) + "\n")
    timer.stop()
    if not window.close() or errors:
        raise RuntimeError(errors)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--minutes", type=int, default=30)
    run(parser.parse_args().minutes)
