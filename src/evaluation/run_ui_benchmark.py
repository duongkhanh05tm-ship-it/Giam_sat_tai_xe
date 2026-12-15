"""Desktop repaint benchmark on public Dev clips (no camera or audio).

Use QT_QPA_PLATFORM=offscreen (default) or windows. Read-to-repaint latency
includes UI delivery, not physical display latency. Run run_ui_soak separately.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import time
from typing import Any

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import psutil
from PySide6.QtCore import QEvent, QEventLoop, QObject, QThread, QTimer, Qt
from PySide6.QtWidgets import QApplication

from src.config import BaselineConfig, DEFAULT_CONFIG_PATH
from src.ui.main_window import MainWindow
from src.ui.preferences import UIPreferences
from src.ui.worker import LatestFrameSlot, MonitoringWorker, SessionFinishedSummary

PROJECT_ROOT = Path(__file__).resolve().parents[2]
VID_480P = PROJECT_ROOT / "data" / "external_rgb" / "eyeblink8" / "eyeblink8" / "1" / "26122013_223310_cam.avi"
VID_720P = PROJECT_ROOT / "data" / "external_rgb" / "nitymed" / "DSM_Dataset-HDTV720" / "Microsleep" / "Female" / "HDTV720" / "P1042787_720.mp4"
OUT_DIR = PROJECT_ROOT / "artifacts" / "evaluation"


class _PaintCounter(QObject):
    """Detect repaint requests that the platform skipped, e.g. a minimized window."""

    def __init__(self, canvas):
        super().__init__(canvas)
        self.count = 0
        canvas.installEventFilter(self)

    def eventFilter(self, watched, event):
        if event.type() == QEvent.Type.Paint:
            self.count += 1
        return False


def _pct(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    return round(float(np.percentile(np.asarray(values, dtype=np.float64), p)), 2)


def _run_scenario(
    app: QApplication,
    *,
    name: str,
    video_path: Path,
    resolution_tag: str,
    win_size: tuple[int, int],
    technical_mode: bool,
    max_frames: int = 180,
) -> dict[str, Any]:
    proc = psutil.Process(os.getpid())
    config = BaselineConfig.load(DEFAULT_CONFIG_PATH)
    config.enable_audio = False
    config.enable_head_pose_warning = True

    prefs = UIPreferences(
        enable_audio=False,
        technical_mode=technical_mode,
        enable_head_distraction_warning=True,
        enable_logging=False,
    )
    win = MainWindow(config=config, prefs=prefs)
    # Apply the same release policy when measuring an older dashboard too.
    win.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
    win.resize(win_size[0], win_size[1])
    win.show()
    app.processEvents()
    paints = _PaintCounter(win.live_view.canvas)

    slot = LatestFrameSlot()
    worker = MonitoringWorker(
        source=str(video_path),
        config=config,
        mode="hybrid",
        compare_mode=True,
        run_calibration=True,
        enable_log=False,
        show_overlay=True,
        technical_mode=technical_mode,
        pace_realtime=False,
        max_frames=max_frames,
        frame_slot=slot,
    )

    inf_ms_samples: list[float] = []
    render_ms_samples: list[float] = []
    e2e_ms_samples: list[float] = []
    ui_tick_lags_ms: list[float] = []
    rss_samples = []
    thread_counts = []
    errors = []
    proc.cpu_percent()
    finished_holder: list[SessionFinishedSummary] = []

    loop = QEventLoop()
    last_tick = [time.perf_counter()]

    def _on_tick() -> None:
        now = time.perf_counter()
        dt_ms = (now - last_tick[0]) * 1000.0
        last_tick[0] = now
        lag = max(0.0, dt_ms - 16.0)
        ui_tick_lags_ms.append(lag)

    t_first_frame: list[float] = []

    def _on_frame() -> None:
        if QThread.currentThread() != app.thread():
            errors.append("Rendering off GUI thread")
            worker.request_stop()
            return
        pkt = slot.pop()
        if pkt is None:
            return
        if not t_first_frame:
            t_first_frame.append(time.perf_counter())
            proc.cpu_percent()
            ui_tick_lags_ms.clear()
        before = paints.count
        t0 = time.perf_counter()
        win.live_view.render_packet(pkt)
        win.live_view.canvas.repaint()
        r_ms = (time.perf_counter() - t0) * 1000.0
        if paints.count == before:
            errors.append(f"No synchronous canvas paint at frame {pkt.frame_index}")
            worker.request_stop()
            return
        inf_ms_samples.append(pkt.inference_ms)
        render_ms_samples.append(r_ms)
        e2e_ms_samples.append((time.perf_counter() - pkt.capture_started) * 1000.0)
        rss = proc.memory_info().rss / (1024.0 * 1024.0)
        rss_samples.append(rss)
        thread_counts.append(proc.num_threads())

    def _on_done(summary: SessionFinishedSummary) -> None:
        finished_holder.append(summary)
        loop.quit()

    worker.frame_available.connect(_on_frame)
    worker.session_finished.connect(_on_done)

    timer = QTimer()
    timer.setInterval(16)
    timer.timeout.connect(_on_tick)
    timer.start()

    t_wall0 = time.perf_counter()
    worker.start()
    loop.exec()
    if not worker.wait(15000):
        raise TimeoutError(name)
    t_end = time.perf_counter()
    t_wall = max(1e-6, t_end - t_wall0)
    cold_start_ms = round((t_first_frame[0] - t_wall0) * 1000.0, 1) if t_first_frame else 0.0
    t_steady = max(1e-6, t_end - t_first_frame[0]) if t_first_frame else t_wall
    timer.stop()
    cpu = proc.cpu_percent()

    actual_size = f"{win.width()}x{win.height()}"
    canvas = win.live_view.canvas
    canvas_size = f"{canvas.width()}x{canvas.height()}"
    paint_events = paints.count
    if not win.close():
        raise RuntimeError(f"Cannot close benchmark window for {name}")
    app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    app.processEvents()
    gc.collect()
    if any(isinstance(widget, MainWindow) for widget in app.topLevelWidgets()):
        raise AssertionError(f"Dashboard still alive after {name}")

    summary = finished_holder[0]
    frames_inf = summary.frames_processed
    frames_disp = len(render_ms_samples)

    if (errors or summary.ended_reason != "EOF" or frames_inf != max_frames
            or frames_disp + slot.display_frames_dropped != frames_inf):
        raise AssertionError((errors, summary, frames_disp))
    return {
        "scenario": name,
        "video": video_path.name,
        "video_resolution": resolution_tag,
        "window_size": f"{win_size[0]}x{win_size[1]}",
        "actual_window_size": actual_size,
        "canvas_size": canvas_size,
        "ui_mode": "technical" if technical_mode else "basic",
        "evidence_status": "MEASURED_NATIVE_QT" if app.platformName() == "windows" else "MEASURED_OFFSCREEN_QT",
        "frames_inferred": frames_inf,
        "frames_displayed": frames_disp,
        "paint_events": paint_events,
        "cold_start_ms": cold_start_ms,
        "steady_wall_sec": round(t_steady, 3),
        "inference_throughput_fps": round((frames_inf - 1) / t_steady, 2),
        "display_fps": round((frames_disp - 1) / t_steady, 2),
        "inference_latency_median_ms": _pct(inf_ms_samples, 50),
        "inference_latency_p95_ms": _pct(inf_ms_samples, 95),
        "ui_render_cost_median_ms": _pct(render_ms_samples, 50),
        "ui_render_cost_p95_ms": _pct(render_ms_samples, 95),
        "end_to_end_latency_median_ms": _pct(e2e_ms_samples, 50),
        "end_to_end_latency_p95_ms": _pct(e2e_ms_samples, 95),
        "ui_event_loop_lag_median_ms": _pct(ui_tick_lags_ms, 50),
        "ui_event_loop_lag_p95_ms": _pct(ui_tick_lags_ms, 95),
        "end_to_end_latency_p99_ms": _pct(e2e_ms_samples, 99),
        "displayed_over_33ms": sum(ms > 1000 / 30 for ms in e2e_ms_samples),
        "ui_render_cost_p99_ms": _pct(render_ms_samples, 99),
        "ui_event_loop_lag_p99_ms": _pct(ui_tick_lags_ms, 99),
        "cpu_pct_process": cpu,
        "peak_threads": max(thread_counts),
        "steady_rss_mib": _pct(rss_samples[len(rss_samples)//2:], 50),
        "buffer_max_size": slot.max_size,
        "display_frames_dropped": slot.display_frames_dropped,
        "peak_rss_mib": round(max(rss_samples), 2),
        "ended_reason": summary.ended_reason,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", default="local", choices=("before", "after", "local"))
    parser.add_argument("--rounds", type=int, choices=range(1, 6), default=1)
    args = parser.parse_args()
    app = QApplication.instance() or QApplication(["run_ui_benchmark"])
    if app.platformName() not in ("windows", "offscreen"):
        raise RuntimeError(f"Unsupported platform: {app.platformName()}")
    app.setQuitOnLastWindowClosed(False)
    scenarios = [
        (f"{height}p_{w}x{h}_{mode}", video, f"{width}x{height}", (w, h), mode == "technical")
        for video, width, height in ((VID_480P, 640, 480), (VID_720P, 1280, 720))
        for w, h in ((1366, 768), (1920, 1080))
        for mode in ("basic", "technical")
    ]
    results = []
    # Repeat the same ordered matrix, with a new window and engine for each measurement.
    for name, vid, res_tag, wsz, tech in scenarios * args.rounds:
        print(f"[Benchmark] Running {name} ...")
        row = _run_scenario(
            app,  # type: ignore[arg-type]
            name=name,
            video_path=vid,
            resolution_tag=res_tag,
            win_size=wsz,
            technical_mode=tech,
            max_frames=180,
        )
        results.append(row)
        print(
            f"  -> inf={row['inference_throughput_fps']} FPS | disp={row['display_fps']} FPS | "
            f"e2e_med={row['end_to_end_latency_median_ms']}ms p95={row['end_to_end_latency_p95_ms']}ms | "
            f"render_med={row['ui_render_cost_median_ms']}ms | ui_lag_p95={row['ui_event_loop_lag_p95_ms']}ms | "
            f"rss={row['peak_rss_mib']}MiB | dropped={row['display_frames_dropped']}"
        )

    output = OUT_DIR / "ui_02" / f"{args.label}_{app.platformName()}.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {"platform": app.platformName(), "device_pixel_ratio": app.devicePixelRatio(),
               "rounds": args.rounds, "logical_cpus": psutil.cpu_count(),
               "latency": "read start to synchronous canvas repaint, displayed frames only",
               "scenarios": results}
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"[OK] Saved benchmark artifact -> {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
