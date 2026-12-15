"""Offscreen PySide6 Desktop Monitoring Dashboard performance & resource benchmark (DMS-UI-01).

Measures (under QT_QPA_PLATFORM=offscreen, clearly tagged MEASURED):
- 480p (Eyeblink8 Dev) & 720p (NITYMED Dev) public RGB videos (never Locked Test!)
- Window sizes 1366x768 & 1920x1080
- Basic mode vs Technical mode
- Inference throughput FPS, Display FPS, Inference latency median/p95,
  UI render cost median/p95, End-to-end latency median/p95,
  UI event-loop responsiveness lag p95, Buffer max_size=1 & dropped display frames,
  Peak RSS (MB), and 5-cycle Start/Stop/Restart leak stability check.
"""

from __future__ import annotations

import gc
import json
import os
from pathlib import Path
import threading
import time
from typing import Any

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import psutil
from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtWidgets import QApplication

from src.config import BaselineConfig, DEFAULT_CONFIG_PATH
from src.ui.main_window import MainWindow
from src.ui.preferences import UIPreferences
from src.ui.worker import LatestFrameSlot, MonitoringWorker, SessionFinishedSummary

PROJECT_ROOT = Path(__file__).resolve().parents[2]
VID_480P = PROJECT_ROOT / "data" / "external_rgb" / "eyeblink8" / "eyeblink8" / "1" / "26122013_223310_cam.avi"
VID_720P = PROJECT_ROOT / "data" / "external_rgb" / "nitymed" / "DSM_Dataset-HDTV720" / "Microsleep" / "Female" / "HDTV720" / "P1043089_720.mp4"
OUT_JSON = PROJECT_ROOT / "artifacts" / "evaluation" / "ui_runtime_benchmark.json"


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
    win.resize(win_size[0], win_size[1])
    win.show()
    app.processEvents()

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
    peak_rss_mb = proc.memory_info().rss / (1024.0 * 1024.0)
    finished_holder: list[SessionFinishedSummary] = []

    loop = QEventLoop()
    last_tick = [time.perf_counter()]

    def _on_tick() -> None:
        now = time.perf_counter()
        dt_ms = (now - last_tick[0]) * 1000.0
        last_tick[0] = now
        lag = max(0.0, dt_ms - 16.0)
        ui_tick_lags_ms.append(lag)

    t_wall0 = time.perf_counter()
    t_first_frame: list[float] = []

    def _on_frame() -> None:
        nonlocal peak_rss_mb
        pkt = slot.pop()
        if pkt is None:
            return
        if not t_first_frame:
            t_first_frame.append(time.perf_counter())
        t0 = time.perf_counter()
        win.live_view.render_packet(pkt)
        win.live_view.canvas.repaint()
        r_ms = (time.perf_counter() - t0) * 1000.0
        inf_ms_samples.append(pkt.inference_ms)
        render_ms_samples.append(r_ms)
        e2e_ms_samples.append(pkt.inference_ms + r_ms)
        rss = proc.memory_info().rss / (1024.0 * 1024.0)
        if rss > peak_rss_mb:
            peak_rss_mb = rss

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
    worker.wait(15000)
    t_end = time.perf_counter()
    t_wall = max(1e-6, t_end - t_wall0)
    cold_start_ms = round((t_first_frame[0] - t_wall0) * 1000.0, 1) if t_first_frame else 0.0
    t_steady = max(1e-6, t_end - t_first_frame[0]) if t_first_frame else t_wall
    timer.stop()

    win.close()
    app.processEvents()
    gc.collect()

    summary = finished_holder[0]
    frames_inf = summary.frames_processed
    frames_disp = len(render_ms_samples)

    return {
        "scenario": name,
        "video": video_path.name,
        "video_resolution": resolution_tag,
        "window_size": f"{win_size[0]}x{win_size[1]}",
        "ui_mode": "technical" if technical_mode else "basic",
        "evidence_status": "MEASURED_OFFSCREEN_QT",
        "frames_inferred": frames_inf,
        "frames_displayed": frames_disp,
        "cold_start_ms": cold_start_ms,
        "steady_wall_sec": round(t_steady, 3),
        "inference_throughput_fps": round(frames_inf / t_steady, 2),
        "display_fps": round(frames_disp / t_steady, 2),
        "inference_latency_median_ms": _pct(inf_ms_samples, 50),
        "inference_latency_p95_ms": _pct(inf_ms_samples, 95),
        "ui_render_cost_median_ms": _pct(render_ms_samples, 50),
        "ui_render_cost_p95_ms": _pct(render_ms_samples, 95),
        "end_to_end_latency_median_ms": _pct(e2e_ms_samples, 50),
        "end_to_end_latency_p95_ms": _pct(e2e_ms_samples, 95),
        "ui_event_loop_lag_median_ms": _pct(ui_tick_lags_ms, 50),
        "ui_event_loop_lag_p95_ms": _pct(ui_tick_lags_ms, 95),
        "buffer_max_size": slot.max_size,
        "display_frames_dropped": slot.display_frames_dropped,
        "peak_rss_mb": round(peak_rss_mb, 2),
        "ended_reason": summary.ended_reason,
    }


def _run_multicycle_leak_check(app: QApplication, video_path: Path, cycles: int = 5) -> dict[str, Any]:
    proc = psutil.Process(os.getpid())
    config = BaselineConfig.load(DEFAULT_CONFIG_PATH)
    config.enable_audio = False

    gc.collect()
    baseline_rss = round(proc.memory_info().rss / (1024.0 * 1024.0), 2)
    baseline_os_threads = proc.num_threads()
    cycle_rows: list[dict[str, Any]] = []

    for c in range(1, cycles + 1):
        slot = LatestFrameSlot()
        w = MonitoringWorker(
            source=str(video_path),
            config=config,
            mode="hybrid",
            compare_mode=True,
            run_calibration=True,
            enable_log=False,
            show_overlay=True,
            technical_mode=True,
            max_frames=35,
            frame_slot=slot,
        )
        w.start()
        assert w.wait(20000), f"Cycle {c} did not stop cooperatively"
        app.processEvents()
        del w
        del slot
        gc.collect()
        rss = round(proc.memory_info().rss / (1024.0 * 1024.0), 2)
        cycle_rows.append({
            "cycle": c,
            "rss_mb_after": rss,
            "os_threads_after": proc.num_threads(),
        })

    delta_c1_to_c5 = round(cycle_rows[-1]["rss_mb_after"] - cycle_rows[0]["rss_mb_after"], 2)
    leaked_os = max(0, cycle_rows[-1]["os_threads_after"] - cycle_rows[0]["os_threads_after"])
    return {
        "evidence_status": "MEASURED_OFFSCREEN_QT",
        "video": video_path.name,
        "cycles": cycles,
        "frames_per_cycle": 35,
        "baseline_rss_mb": baseline_rss,
        "baseline_os_threads": baseline_os_threads,
        "per_cycle": cycle_rows,
        "rss_delta_cycle1_to_last_mb": delta_c1_to_c5,
        "cycle1_os_threads": cycle_rows[0]["os_threads_after"],
        "final_os_threads": cycle_rows[-1]["os_threads_after"],
        "leaked_os_threads_cycle1_to_last": leaked_os,
    }


def main() -> int:
    app = QApplication.instance() or QApplication(["run_ui_benchmark"])
    scenarios = [
        ("480p_1366x768_basic", VID_480P, "640x480", (1366, 768), False),
        ("480p_1366x768_technical", VID_480P, "640x480", (1366, 768), True),
        ("720p_1366x768_basic", VID_720P, "1280x720", (1366, 768), False),
        ("720p_1366x768_technical", VID_720P, "1280x720", (1366, 768), True),
        ("720p_1920x1080_technical", VID_720P, "1280x720", (1920, 1080), True),
    ]
    results = []
    for name, vid, res_tag, wsz, tech in scenarios:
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
            f"rss={row['peak_rss_mb']}MB | dropped={row['display_frames_dropped']}"
        )

    print("[Benchmark] Running 5-cycle Start/Stop/Restart leak check ...")
    leak = _run_multicycle_leak_check(app, VID_720P, cycles=5)  # type: ignore[arg-type]
    print(
        f"  -> delta(C1->C5)={leak['rss_delta_cycle1_to_last_mb']} MB | "
        f"os_threads={leak['cycle1_os_threads']}->{leak['final_os_threads']} (leaked={leak['leaked_os_threads_cycle1_to_last']})"
    )

    payload = {
        "benchmark_scope": "DMS-UI-01 PySide6 Desktop Monitoring Dashboard (QT_QPA_PLATFORM=offscreen)",
        "caveat": (
            "Measured using Qt offscreen platform plugin on public Dev RGB videos (Eyeblink8 Dev 480p & "
            "NITYMED Dev 720p). Real Windows DWM/GPU compositing, physical webcam latency, and physical "
            "speaker playback are NOT_VERIFIED until Owner UAT."
        ),
        "scenarios": results,
        "multicycle_leak_check": leak,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[OK] Saved benchmark artifact -> {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
