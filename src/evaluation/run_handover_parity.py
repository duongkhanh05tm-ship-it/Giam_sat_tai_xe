"""Dev-only full-stream parity. Run from project root with python -m src.evaluation.run_handover_parity."""
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
import threading
import time
from unittest.mock import patch

import cv2
import psutil
from PySide6.QtCore import QCoreApplication, Qt

import main as cli
from src.config import BaselineConfig, DEFAULT_CONFIG_PATH
from src.evaluation.external_rgb_adapter import EXTERNAL_RGB_REGISTRY, parse_blinking_matters_tag
from src.evaluation.supplementary_rgb_adapter import NITYMED_FL3D_REGISTRY, parse_fl3d_video_annotations
from src.face_landmarker import MediaPipeFaceLandmarker
from src.ml.model_bundle import EyeStateModelBundle
from src.monitoring_engine import MonitoringEngine
from src.ui.worker import LatestFrameSlot, MonitoringWorker

ROOT = Path("data/external_rgb")
DEV = tuple(s for s in EXTERNAL_RGB_REGISTRY + NITYMED_FL3D_REGISTRY if s.split == "dev")


def state(out):
    # All dataclass fields, except wall-clock profiling. Hybrid decision is snapshot.eye_state.
    return (replace(out.snapshot, svm_infer_ms=None), out.head_snapshot, out.arbitrated_alert,
            out.calibration_profile, out.calibration_info)


def compare(path, sample, *, max_frames=None, paced=False, pause_on_closure=False,
            technical=False, overlay=True):
    """Capture CLI adapter results and compare each desktop packet before display coalescing."""
    reference = []
    summaries = []
    counts = Counter()
    paused = threading.Event()
    process = MonitoringEngine.process_frame
    detect = MediaPipeFaceLandmarker.detect_video_frame

    def cli_frame(engine, *args, **kwargs):
        result = process(engine, *args, **kwargs)
        reference.append(state(result))
        sample()
        return result

    def counted_detect(*args, **kwargs):
        counts["detect"] += 1
        return detect(*args, **kwargs)

    class Probe(LatestFrameSlot):
        def push(self, packet):
            i = self.frames_pushed
            if packet.frame_index != i + 1 or i >= len(reference):
                raise AssertionError(f"Unexpected frame {packet.frame_index} at {i}")
            actual = state(packet)
            if actual != reference[i]:
                counts["mismatch"] += 1
                if counts["mismatch"] == 1:
                    print("First mismatch", i, reference[i], actual, flush=True)
            sample()
            if pause_on_closure and not paused.is_set() and packet.snapshot.closure_evidence_sec >= .5:
                worker.set_paused(True)
                paused.set()
            return super().push(packet)

    args = ["--source", str(path), "--mode", "hybrid", "--compare", "--calibrate",
            "--enable-head-pose-exp", "--headless", "--no-log", "--no-audio"]
    if max_frames is not None:
        args.extend(["--max-frames", str(max_frames)])
    config = BaselineConfig.load(DEFAULT_CONFIG_PATH)
    config.detection_mode = "hybrid"
    config.enable_head_pose_warning = True
    config.enable_audio = False
    slot = Probe()
    worker = MonitoringWorker(source=str(path), config=config, enable_log=False, frame_slot=slot,
                              max_frames=max_frames, pace_realtime=paced,
                              technical_mode=technical, show_overlay=overlay)
    worker.session_finished.connect(summaries.append, Qt.ConnectionType.DirectConnection)
    with (patch.object(MediaPipeFaceLandmarker, "detect_video_frame", counted_detect),
          patch.object(EyeStateModelBundle, "load", wraps=EyeStateModelBundle.load) as loads):
        with patch.object(MonitoringEngine, "process_frame", cli_frame):
            if cli.main(args) != 0 or not reference:
                raise RuntimeError(f"CLI failed: {path}")
        n = len(reference)
        if counts["detect"] != n or loads.call_count != 1:
            raise AssertionError(("CLI", counts, n, loads.call_count))
        worker.start()
        deadline = time.monotonic() + 1800
        if pause_on_closure:
            while not paused.wait(.05) and worker.isRunning() and time.monotonic() < deadline:
                continue
            if paused.is_set():
                time.sleep(.1)
                count = slot.frames_pushed
                time.sleep(.75)
                worker.set_paused(False)
                if slot.frames_pushed != count:
                    worker.request_stop()
                    worker.wait()
                    raise AssertionError("Inference advanced while paused")
        if not worker.wait(max(0, int((deadline - time.monotonic()) * 1000))):
            worker.request_stop()
            worker.wait()
            raise TimeoutError(path)
        if pause_on_closure and not paused.is_set():
            raise AssertionError("No active closure for the pause test")
        if len(summaries) != 1 or summaries[0].ended_reason != "EOF":
            raise RuntimeError(summaries)
        if (counts["detect"], loads.call_count, slot.frames_pushed, summaries[0].frames_processed) != (2*n, 2, n, n):
            raise AssertionError(("Desktop", counts, n, loads.call_count, slot.frames_pushed))
    if any(b[0].timestamp_sec <= a[0].timestamp_sec for a, b in zip(reference, reference[1:])):
        raise AssertionError("Non-monotonic timestamps")
    return reference, counts["mismatch"]


def coverage(spec, rows):
    if hasattr(spec, "rel_json_path"):
        gt = parse_fl3d_video_annotations(ROOT / spec.rel_json_path)
        events = {"gt_prolonged": len(gt.prolonged_closure_events), "gt_yawns": len(gt.yawning_events)}
    else:
        gt = parse_blinking_matters_tag(ROOT / spec.rel_tag_path, txt_path=ROOT / spec.rel_txt_path)
        events = {"gt_blinks": len(gt.blink_events_all)}
    matrix = Counter()
    runtime = Counter()
    previous = None
    for i, (s, h, arb, cal, info) in enumerate(rows):
        label = gt.frame_eye_states.get(i)
        if info is None and label in ("OPEN", "CLOSED"):
            matrix[f"{label}/{s.eye_state}"] += 1
        runtime.update([s.tracking_status, h.head_orientation, f"L{s.alert_level}", f"source_{arb.active_source}"])
        if s.alert_level and h.distraction_active:
            runtime["simultaneous"] += 1
        if previous:
            if previous.tracking_status != "TRACKING_OK" and s.tracking_status == "TRACKING_OK":
                runtime["reacquired"] += 1
            if previous.alert_level and not s.alert_level and s.eye_state == "OPEN":
                runtime["alert_to_open"] += 1
        previous = s
    s, h, _, cal, _ = rows[-1]
    return dict(**events, glasses=spec.glasses, known_gt_after_calibration=matrix,
                runtime=runtime, blinks=s.blink_count, eye_episodes=s.episode_count,
                head_episodes=h.distraction_episode_count, last_sec=s.timestamp_sec,
                c1=cal.calibrated if cal else None, head_cal=h.calibration_status)


def decoded_count(path):
    # AVI headers can include empty packets. Only use this extra scan on a discrepancy.
    cap = cv2.VideoCapture(str(path))
    n = 0
    try:
        while cap.grab():
            n += 1
    finally:
        cap.release()
    return n


def run():
    app = QCoreApplication.instance() or QCoreApplication([])
    proc = psutil.Process()
    start = time.perf_counter()
    samples = []
    results = []
    output = Path("artifacts/evaluation/handover_dev.json")
    proc.cpu_percent()

    def sample():
        elapsed = time.perf_counter() - start
        if not samples or elapsed - samples[-1][0] >= 30:
            samples.append([round(elapsed, 2), round(proc.memory_info().rss / 2**20, 2),
                            proc.num_threads(), proc.num_handles(), proc.cpu_percent()])

    jobs = [(s, ROOT / s.rel_video_path) for s in DEV]
    jobs += [(None, p) for p in sorted((ROOT / "simuletic_dms").rglob("*.mp4"))]
    for spec, path in jobs:
        name = spec.session_id if spec else path.stem
        print("Running", name, flush=True)
        cap = cv2.VideoCapture(str(path))
        expected = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        pause = name == "nit_s08_2787"
        rows, mismatches = compare(path, sample, paced=pause, pause_on_closure=pause)
        result = dict(id=name, metadata_count=expected, frames=len(rows), mismatches=mismatches)
        if pause:
            result["paced_pause_min_sec"] = .75
        if expected != len(rows):
            result["decoder_count"] = decoded_count(path)
        if spec:
            result.update(coverage(spec, rows))
        results.append(result)
        del rows
        app.processEvents()
        elapsed = round(time.perf_counter() - start, 2)
        print("Completed", result, elapsed, flush=True)
        output.write_text(json.dumps(dict(seconds=elapsed, videos=results,
            sample_columns=["s", "rss_mib", "os_threads", "handles", "cpu_pct"], samples=samples),
            indent=2) + "\n", encoding="utf8")
    if any(r["mismatches"] or r.get("decoder_count", r["metadata_count"]) != r["frames"] for r in results):
        raise AssertionError("Check mismatch or decoded frame count discrepancies")


if __name__ == "__main__":
    run()
