"""Representative Dev parity for the desktop transport. No Locked or handover runs."""
from __future__ import annotations

import json
from pathlib import Path

import cv2
from PySide6.QtCore import QCoreApplication

from src.evaluation.run_handover_parity import DEV, ROOT, compare, coverage

# Exercise both display modes, the overlay switch, fallback calibration and real EOF.
CASES = (
    # id, frame limit (None for EOF), technical, contours, pause during closure
    ("eb8_s1_vid1", 600, False, True, False),
    ("nit_s08_2787", 420, True, False, False),
    ("nit_s09_2793", 600, True, True, False),
    ("nit_s11_3066", None, False, False, False),
    ("nit_s14_3086", None, True, True, True),
    ("nit_s01_2751", 600, True, True, False),
)


def main():
    app = QCoreApplication.instance() or QCoreApplication([])
    specs = {s.session_id: s for s in DEV}
    results = []
    for key, limit, technical, overlay, paced in CASES:
        spec = specs[key]
        path = ROOT / spec.rel_video_path
        print(f"Checking {key}", flush=True)
        capture = cv2.VideoCapture(str(path))
        try:
            expected = limit or int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        finally:
            capture.release()
        rows, mismatches = compare(path, lambda: None, max_frames=limit, paced=paced,
                                  pause_on_closure=paced, technical=technical, overlay=overlay)
        if len(rows) != expected or mismatches:
            raise AssertionError((key, len(rows), expected, mismatches))
        summary = dict(id=key, limit=limit, technical=technical, overlay=overlay,
                       paced_pause_on_closure=paced, frames=len(rows), mismatches=mismatches,
                       **coverage(spec, rows))
        results.append(summary)
        print(summary, flush=True)
        app.processEvents()
    if (not any(r["c1"] is False for r in results)
            or not any(r["head_cal"] == "UNRELIABLE" for r in results)
            or not any(r["runtime"]["L3"] for r in results)):
        raise AssertionError("Missing eye/head fallback or severe closure coverage")
    output = Path("artifacts/evaluation/ui_02/dev_parity.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf8")
    print(output, sum(r["frames"] for r in results), "frames")


if __name__ == "__main__":
    main()
