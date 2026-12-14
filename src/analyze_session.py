"""Post-session CSV log analysis and plotting utility.

Origin: ADAPTED from A1 (murugavel03/AI-Driver-Drowsiness-Distraction-Monitor,
commit 0863f68d29bc67cc84259d56567799db9bcac574, analyze_session.py, MIT License).
Copyright (c) 2026 Murugavel J (MIT License) - preserved per THIRD_PARTY_NOTICES.md.

Key upgrades for DMS-BASE-01:
- Reads personalized ear_threshold directly from CSV/metadata instead of hardcoding 0.25.
- Compatible with decoupled R01/R02/R03/R07 CSV columns (tracking_status,
  drowsiness_state, observed_closed_sec, closure_evidence_sec).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def find_latest_log(log_dir: str | Path = "logs") -> Path:
    logs = sorted(Path(log_dir).glob("session_*.csv"))
    if not logs:
        raise FileNotFoundError(f"No session_*.csv files found in '{log_dir}'.")
    return logs[-1]


def analyze_session(log_path: str | Path, out_dir: str | Path = "results") -> Path | None:
    """Read a baseline session CSV and export a diagnostic multi-panel plot."""
    csv_path = Path(log_path)
    df = pd.read_csv(csv_path)
    if df.empty:
        return None

    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    out_path = out_root / f"{csv_path.stem}_report.png"

    t = df["elapsed_sec"].astype(float)
    ear_avg = pd.to_numeric(df["ear_avg"], errors="coerce")
    ear_thresh = pd.to_numeric(df["ear_threshold"], errors="coerce")
    mar = pd.to_numeric(df["mar"], errors="coerce")
    obs_closed = pd.to_numeric(df["observed_closed_sec"], errors="coerce").fillna(0.0)
    evid_closed = pd.to_numeric(df["closure_evidence_sec"], errors="coerce").fillna(0.0)

    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)

    # Panel 1: EAR vs Threshold
    axes[0].plot(t, ear_avg, label="AVG EAR", color="#1f77b4", linewidth=1.2)
    axes[0].plot(t, ear_thresh, label="EAR Threshold", color="#d62728", linestyle="--")
    axes[0].set_ylabel("EAR")
    axes[0].set_title(f"Session Analysis: {csv_path.name}")
    axes[0].legend(loc="upper right")
    axes[0].grid(True, alpha=0.3)

    # Panel 2: Closure Duration & Evidence
    axes[1].plot(t, obs_closed, label="Observed Closed (s)", color="#ff7f0e", linewidth=1.2)
    axes[1].plot(t, evid_closed, label="Closure Evidence (s)", color="#d62728", linestyle=":")
    axes[1].set_ylabel("Seconds")
    axes[1].legend(loc="upper right")
    axes[1].grid(True, alpha=0.3)

    # Panel 3: MAR & Tracking availability
    axes[2].plot(t, mar, label="MAR (inner lip)", color="#9467bd", linewidth=1.1)
    lost_mask = df["tracking_status"] == "TRACKING_LOST"
    if lost_mask.any():
        axes[2].scatter(
            t[lost_mask],
            [0.0] * int(lost_mask.sum()),
            color="#7f7f7f",
            s=12,
            label="TRACKING_LOST",
        )
    axes[2].set_xlabel("Elapsed Time (s)")
    axes[2].set_ylabel("MAR")
    axes[2].legend(loc="upper right")
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=130)
    plt.close(fig)
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze Giam_Sat_Tai_Xe session CSV log.")
    parser.add_argument("--log", default=None, help="Path to session CSV (default: latest in logs/)")
    parser.add_argument("--out-dir", default="results", help="Output folder for PNG plot")
    args = parser.parse_args()

    try:
        log_path = Path(args.log) if args.log else find_latest_log()
        out_path = analyze_session(log_path, out_dir=args.out_dir)
        if out_path is None:
            print("[WARNING] CSV log is empty; no plot generated.")
        else:
            print(f"[INFO] Report saved to: {out_path}")
        return 0
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
