"""Generate publication-ready matplotlib charts for DMS-EVAL-01 (no face images).

Applies accessible colorblind-safe palettes, direct value labeling, crisp typography,
and strict modality separation (Eyeblink8 RGB daytime vs NITYMED+FL3D RGB night).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PALETTE = {
    "EAR_C1": "#2563EB",         # Blue
    "SVM_R0": "#D97706",         # Amber
    "Hybrid_H3a_C1": "#0D9488",  # Teal
}
DISPLAY_NAMES = {
    "EAR_C1": "EAR + C1",
    "SVM_R0": "Frozen SVM R0",
    "Hybrid_H3a_C1": "Hybrid H3a + C1",
}


def _style_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#94A3B8")
    ax.spines["bottom"].set_color("#94A3B8")
    ax.yaxis.grid(True, linestyle="--", alpha=0.45, color="#CBD5E1")
    ax.set_axisbelow(True)
    ax.tick_params(colors="#1E293B", labelsize=9.5)


def plot_01_method_comparison(locked: dict[str, Any], out_dir: Path) -> Path:
    """Chart 1: EAR vs SVM vs Hybrid core metrics across both Locked RGB datasets."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=180)
    fig.patch.set_facecolor("white")

    panels = [
        (
            axes[0],
            locked["eyeblink8_locked_test"]["methods"],
            "Eyeblink8 Locked Test (RGB Daytime, 2 unseen subjects)",
            [
                ("Macro F1\n(pen. UNK)", lambda m: m["frame_metrics"]["macro_f1_penalizing_unknown"] * 100),
                ("CLOSED Rec\n(incl. UNK)", lambda m: m["frame_metrics"]["closed_recall_including_unknown"] * 100),
                ("Valid\nCoverage", lambda m: m["frame_metrics"]["valid_coverage"] * 100),
                ("Blink F1\n(all)", lambda m: m["blink_metrics"]["f1_all"] * 100),
            ],
        ),
        (
            axes[1],
            locked["nitymed_fl3d_heldout_test"]["methods"],
            "NITYMED+FL3D Held-out Test (RGB Night Car, 8 unseen subjects)",
            [
                ("Macro F1\n(pen. UNK)", lambda m: m["frame_metrics"]["macro_f1_penalizing_unknown"] * 100),
                ("CLOSED Rec\n(incl. UNK)", lambda m: m["frame_metrics"]["closed_recall_including_unknown"] * 100),
                ("Valid\nCoverage", lambda m: m["frame_metrics"]["valid_coverage"] * 100),
                ("Prolonged Rec\n(>=1.2s)", lambda m: m["prolonged_metrics"]["recall"] * 100),
            ],
        ),
    ]

    for ax, methods, title, metric_defs in panels:
        _style_axes(ax)
        x = np.arange(len(metric_defs))
        width = 0.25
        for idx, m in enumerate(methods):
            key = m["method"]
            vals = [fn(m) for _, fn in metric_defs]
            bars = ax.bar(
                x + (idx - 1) * width,
                vals,
                width=width * 0.92,
                label=DISPLAY_NAMES[key],
                color=PALETTE[key],
                edgecolor="white",
                linewidth=0.6,
            )
            for b, v in zip(bars, vals):
                ax.text(
                    b.get_x() + b.get_width() / 2.0,
                    v + 1.0,
                    f"{v:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=7.8,
                    fontweight="bold",
                    color="#0F172A",
                )
        ax.set_xticks(x)
        ax.set_xticklabels([n for n, _ in metric_defs], fontsize=9)
        ax.set_ylim(0, 112)
        ax.set_ylabel("Score (%)", fontsize=10, color="#0F172A")
        ax.set_title(title, fontsize=10.8, fontweight="bold", color="#0F172A", pad=10)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=3, frameon=False, fontsize=10)
    fig.suptitle("Locked RGB Evaluation: EAR + C1 vs Frozen SVM R0 vs Hybrid H3a + C1", fontsize=12.5, fontweight="bold", y=1.04, color="#0F172A")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    out = out_dir / "01_ear_svm_hybrid_comparison.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_02_precision_recall_f1(locked: dict[str, Any], out_dir: Path) -> Path:
    """Chart 2: CLOSED-class Precision, Recall (incl. UNK), Macro F1 (pen. UNK), and OPEN FPR."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0), dpi=180)
    fig.patch.set_facecolor("white")

    for ax, ds_key, title in (
        (axes[0], "eyeblink8_locked_test", "Eyeblink8 Locked Test — Frame-Level P / R / F1 / FPR"),
        (axes[1], "nitymed_fl3d_heldout_test", "NITYMED+FL3D Held-out Test — Frame-Level P / R / F1 / FPR"),
    ):
        _style_axes(ax)
        methods = locked[ds_key]["methods"]
        metrics = [
            ("CLOSED\nPrecision", lambda m: m["frame_metrics"]["closed_precision"] * 100),
            ("CLOSED Rec\n(incl. UNK)", lambda m: m["frame_metrics"]["closed_recall_including_unknown"] * 100),
            ("CLOSED F1\n(pen. UNK)", lambda m: m["frame_metrics"]["closed_f1_penalizing_unknown"] * 100),
            ("OPEN FPR\n(lower=better)", lambda m: m["frame_metrics"]["open_fpr_on_covered"] * 100),
        ]
        x = np.arange(len(metrics))
        width = 0.25
        for idx, m in enumerate(methods):
            key = m["method"]
            vals = [fn(m) for _, fn in metrics]
            bars = ax.bar(x + (idx - 1) * width, vals, width=width * 0.92, label=DISPLAY_NAMES[key], color=PALETTE[key])
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2.0, v + 1.0, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#0F172A")
        ax.set_xticks(x)
        ax.set_xticklabels([n for n, _ in metrics], fontsize=9)
        ax.set_ylim(0, 112)
        ax.set_ylabel("Percentage (%)", fontsize=10, color="#0F172A")
        ax.set_title(title, fontsize=10.5, fontweight="bold", color="#0F172A", pad=10)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=3, frameon=False, fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    out = out_dir / "02_precision_recall_f1.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_03_confusion_matrices(locked: dict[str, Any], out_dir: Path) -> Path:
    """Chart 3: 2x3 Confusion matrices including UNKNOWN column for both Locked datasets."""
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 7.8), dpi=180)
    fig.patch.set_facecolor("white")

    datasets = [
        ("eyeblink8_locked_test", "Eyeblink8 Locked Test"),
        ("nitymed_fl3d_heldout_test", "NITYMED+FL3D Held-out Test"),
    ]
    for row_i, (ds_key, ds_title) in enumerate(datasets):
        for col_i, m in enumerate(locked[ds_key]["methods"]):
            ax = axes[row_i, col_i]
            cm = m["frame_metrics"]["confusion_matrix"]
            # Rows: GT OPEN, GT CLOSED | Cols: Pred OPEN, Pred CLOSED, Pred UNKNOWN
            raw = np.array([
                [cm["TN_open_as_open"], cm["FP_open_as_closed"], cm["UNKNOWN_on_GT_OPEN"]],
                [cm["FN_closed_as_open"], cm["TP_closed_as_closed"], cm["UNKNOWN_on_GT_CLOSED"]],
            ], dtype=np.int64)
            row_sums = np.maximum(raw.sum(axis=1, keepdims=True), 1)
            pct = raw / row_sums * 100.0

            im = ax.imshow(pct, cmap="Blues", vmin=0.0, vmax=100.0, aspect="auto")
            for r in range(2):
                for c in range(3):
                    val_p = pct[r, c]
                    txt_color = "white" if val_p >= 55.0 else "#0F172A"
                    ax.text(
                        c, r, f"{raw[r, c]:,}\n({val_p:.1f}%)",
                        ha="center", va="center", fontsize=8.8, fontweight="bold", color=txt_color,
                    )
            ax.set_xticks([0, 1, 2])
            ax.set_xticklabels(["Pred OPEN", "Pred CLOSED", "Pred UNK"], fontsize=8.5)
            ax.set_yticks([0, 1])
            ax.set_yticklabels(["GT OPEN", "GT CLOSED"], fontsize=8.5)
            ax.set_title(f"{ds_title}\n{DISPLAY_NAMES[m['method']]}", fontsize=9.8, fontweight="bold", color="#0F172A")

    fig.suptitle("Frame-Level Confusion Matrices Including UNKNOWN (Row-Normalized %)", fontsize=12.5, fontweight="bold", y=1.01, color="#0F172A")
    fig.tight_layout()
    out = out_dir / "03_confusion_matrices.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_04_prolonged_closure_and_fa(locked: dict[str, Any], out_dir: Path) -> Path:
    """Chart 4: Prolonged Closure Recall (L1/L2/L3) & Confirmed OPEN False Alarms/min."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0), dpi=180)
    fig.patch.set_facecolor("white")

    # Left: Prolonged closure recall (L1 >=1.2s, L2 >=2.0s, L3 >=4.0s) on NITYMED Test
    ax0 = axes[0]
    _style_axes(ax0)
    nit_methods = locked["nitymed_fl3d_heldout_test"]["methods"]
    tiers = [
        ("L1 (>=1.2s)\nn=70", lambda m: (m["prolonged_metrics"]["l1_recall"] or 0.0) * 100),
        ("L2 (>=2.0s)\nn=32", lambda m: (m["prolonged_metrics"]["l2_recall"] or 0.0) * 100),
        ("L3 (>=4.0s)\nn=2", lambda m: (m["prolonged_metrics"]["l3_recall"] or 0.0) * 100),
    ]
    x = np.arange(len(tiers))
    width = 0.25
    for idx, m in enumerate(nit_methods):
        key = m["method"]
        vals = [fn(m) for _, fn in tiers]
        bars = ax0.bar(x + (idx - 1) * width, vals, width=width * 0.92, label=DISPLAY_NAMES[key], color=PALETTE[key])
        for b, v in zip(bars, vals):
            ax0.text(b.get_x() + b.get_width() / 2.0, v + 1.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#0F172A")
    ax0.set_xticks(x)
    ax0.set_xticklabels([t for t, _ in tiers], fontsize=9.2)
    ax0.set_ylim(0, 114)
    ax0.set_ylabel("Event Recall (%)", fontsize=10, color="#0F172A")
    ax0.set_title("NITYMED+FL3D Held-out Test: Prolonged Recall by Tier", fontsize=10.5, fontweight="bold", color="#0F172A", pad=10)

    # Right: Confirmed OPEN False Alarms / minute on both Locked RGB datasets
    ax1 = axes[1]
    _style_axes(ax1)
    eb_methods = locked["eyeblink8_locked_test"]["methods"]
    x2 = np.arange(2)
    for idx in range(3):
        key = eb_methods[idx]["method"]
        vals = [
            eb_methods[idx]["fa_per_min"],
            nit_methods[idx]["false_alarm_metrics"]["confirmed_open_fa_per_min"],
        ]
        bars = ax1.bar(x2 + (idx - 1) * width, vals, width=width * 0.92, label=DISPLAY_NAMES[key], color=PALETTE[key])
        for b, v in zip(bars, vals):
            ax1.text(b.get_x() + b.get_width() / 2.0, v + 0.03, f"{v:.2f}/m", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#0F172A")
    ax1.set_xticks(x2)
    ax1.set_xticklabels(["Eyeblink8 Locked Test\n(RGB Daytime, 0 GT prolonged)", "NITYMED+FL3D Test\n(RGB Night, Confirmed OPEN FA)"], fontsize=9.0)
    ax1.set_ylabel("Confirmed False Alarms / Minute (lower = better)", fontsize=10, color="#0F172A")
    ax1.set_ylim(0, max(1.0, max(m["false_alarm_metrics"]["confirmed_open_fa_per_min"] for m in nit_methods) * 1.28))
    ax1.set_title("Confirmed OPEN False Alarm Rate Across Locked Tests", fontsize=10.5, fontweight="bold", color="#0F172A", pad=10)

    handles, labels = ax0.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.99), ncol=3, frameon=False, fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    out = out_dir / "04_prolonged_closure_and_fa.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_05_runtime_fps_latency(rt: dict[str, Any], out_dir: Path) -> Path:
    """Chart 5: Headless vs Runtime-with-HUD FPS & Median/p95 Latency on Real Videos."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.0), dpi=180)
    fig.patch.set_facecolor("white")

    eb_h = rt["headless_eyeblink8_640x480"]
    nit_h = rt["headless_nitymed_1280x720"]
    hud_eb = rt["runtime_with_hud_eyeblink8"]
    hud_nit = rt["runtime_with_hud_nitymed"]

    entries = [
        ("EAR+C1\nHeadless\n(480p)", eb_h["EAR_C1_headless"]["steady_fps"], eb_h["EAR_C1_headless"]["stages"]["end_to_end_ms"]["median_ms"], eb_h["EAR_C1_headless"]["stages"]["end_to_end_ms"]["p95_ms"], "#2563EB"),
        ("SVM R0\nHeadless\n(480p)", eb_h["SVM_R0_headless"]["steady_fps"], eb_h["SVM_R0_headless"]["stages"]["end_to_end_ms"]["median_ms"], eb_h["SVM_R0_headless"]["stages"]["end_to_end_ms"]["p95_ms"], "#D97706"),
        ("Hybrid+C1\nHeadless\n(480p)", eb_h["Hybrid_H3a_C1_headless"]["steady_fps"], eb_h["Hybrid_H3a_C1_headless"]["stages"]["end_to_end_ms"]["median_ms"], eb_h["Hybrid_H3a_C1_headless"]["stages"]["end_to_end_ms"]["p95_ms"], "#0D9488"),
        ("Hybrid+HUD\n+1080p LB\n(480p src)", hud_eb["steady_fps_with_hud_1080p"], hud_eb["stages"]["total_frame_with_hud_ms"]["median_ms"], hud_eb["stages"]["total_frame_with_hud_ms"]["p95_ms"], "#0F766E"),
        ("Hybrid+C1\nHeadless\n(720p)", nit_h["Hybrid_H3a_C1_headless"]["steady_fps"], nit_h["Hybrid_H3a_C1_headless"]["stages"]["end_to_end_ms"]["median_ms"], nit_h["Hybrid_H3a_C1_headless"]["stages"]["end_to_end_ms"]["p95_ms"], "#14B8A6"),
        ("Hybrid+HUD\n+1080p LB\n(720p src)", hud_nit["steady_fps_with_hud_1080p"], hud_nit["stages"]["total_frame_with_hud_ms"]["median_ms"], hud_nit["stages"]["total_frame_with_hud_ms"]["p95_ms"], "#115E59"),
    ]

    x = np.arange(len(entries))
    ax0 = axes[0]
    _style_axes(ax0)
    fps_vals = [e[1] for e in entries]
    bars = ax0.bar(x, fps_vals, color=[e[4] for e in entries], width=0.62)
    ax0.axhline(30.0, color="#DC2626", linestyle="--", linewidth=1.2, label="30 FPS Real-Time Target")
    for b, v in zip(bars, fps_vals):
        ax0.text(b.get_x() + b.get_width() / 2.0, v + 1.0, f"{v:.1f}", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#0F172A")
    ax0.set_xticks(x)
    ax0.set_xticklabels([e[0] for e in entries], fontsize=8.2)
    ax0.set_ylim(0, max(fps_vals) * 1.18)
    ax0.set_ylabel("Throughput (FPS)", fontsize=10, color="#0F172A")
    ax0.set_title("Throughput: Headless vs Runtime with Vietnamese HUD", fontsize=10.5, fontweight="bold", color="#0F172A", pad=10)
    ax0.legend(frameon=False, fontsize=8.8)

    ax1 = axes[1]
    _style_axes(ax1)
    meds = [e[2] for e in entries]
    p95s = [e[3] for e in entries]
    w = 0.36
    b1 = ax1.bar(x - w / 2, meds, width=w, label="Median (ms)", color="#2563EB")
    b2 = ax1.bar(x + w / 2, p95s, width=w, label="p95 (ms)", color="#F59E0B")
    ax1.axhline(33.33, color="#DC2626", linestyle="--", linewidth=1.2, label="33.3 ms Budget (30 FPS)")
    for b, v in zip(b1, meds):
        ax1.text(b.get_x() + b.get_width() / 2.0, v + 0.5, f"{v:.1f}", ha="center", va="bottom", fontsize=7.6, color="#0F172A")
    for b, v in zip(b2, p95s):
        ax1.text(b.get_x() + b.get_width() / 2.0, v + 0.5, f"{v:.1f}", ha="center", va="bottom", fontsize=7.6, color="#0F172A")
    ax1.set_xticks(x)
    ax1.set_xticklabels([e[0] for e in entries], fontsize=8.2)
    ax1.set_ylim(0, max(max(p95s) * 1.22, 38.0))
    ax1.set_ylabel("Per-Frame Latency (ms)", fontsize=10, color="#0F172A")
    ax1.set_title("Per-Frame Latency (Median & p95)", fontsize=10.5, fontweight="bold", color="#0F172A", pad=10)
    ax1.legend(frameon=False, fontsize=8.8)

    fig.tight_layout()
    out = out_dir / "05_runtime_fps_latency.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate DMS-EVAL-01 report charts.")
    parser.add_argument("--locked-json", default="artifacts/evaluation/locked_rgb_evaluation.json")
    parser.add_argument("--runtime-json", default="artifacts/evaluation/runtime_benchmark.json")
    parser.add_argument("--out-dir", default="artifacts/evaluation/charts")
    args = parser.parse_args()

    locked = json.loads(Path(args.locked_json).read_text(encoding="utf-8"))
    rt = json.loads(Path(args.runtime_json).read_text(encoding="utf-8"))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    outputs = [
        plot_01_method_comparison(locked, out_dir),
        plot_02_precision_recall_f1(locked, out_dir),
        plot_03_confusion_matrices(locked, out_dir),
        plot_04_prolonged_closure_and_fa(locked, out_dir),
        plot_05_runtime_fps_latency(rt, out_dir),
    ]
    for p in outputs:
        print(f"Generated chart: {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
