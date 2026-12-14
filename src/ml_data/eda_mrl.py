"""Exploratory Data Analysis (EDA) chart generator for MRL Eye Dataset.

Policy (DMS-ML-01 Section 9):
- Generates strictly data-backed charts from real manifest/split outputs (no synthetic data).
- Every figure includes title, axis labels, units, and dataset source attribution.
- Does NOT export raw eye sample images into Git because mrl.cs.vsb.cz does not grant an
  explicit open redistribution license for raw image files.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


SOURCE_NOTE = "Source: MRL Eye Dataset (VSB-TUO, mrlEyes_2018_01)"


def generate_eda_charts(
    splits_csv: str | Path,
    summary_json: str | Path,
    exclusion_json: str | Path,
    split_report_json: str | Path,
    charts_dir: str | Path,
) -> list[Path]:
    """Generate all EDA figures into charts_dir and return created file paths."""
    out_dir = Path(charts_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(splits_csv, low_memory=False)
    valid_df = df[df["valid"].astype(str).str.lower() == "true"].copy()
    summary = json.loads(Path(summary_json).read_text(encoding="utf-8"))
    exclusion = json.loads(Path(exclusion_json).read_text(encoding="utf-8"))
    split_report = json.loads(Path(split_report_json).read_text(encoding="utf-8"))

    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.25})
    created: list[Path] = []

    # 1. OPEN vs CLOSED Distribution
    fig, ax = plt.subplots(figsize=(7, 5))
    counts = valid_df["eye_state"].value_counts().reindex(["OPEN", "CLOSED"], fill_value=0)
    total_v = int(counts.sum())
    bars = ax.bar(["OPEN (label=0)", "CLOSED (label=1)"], counts.values, color=["#2a9d8f", "#e76f51"], width=0.55)
    for bar, val in zip(bars, counts.values):
        pct = 100.0 * val / max(total_v, 1)
        ax.text(bar.get_x() + bar.get_width() / 2, val + total_v * 0.012, f"{val:,}\n({pct:.2f}%)", ha="center", va="bottom", fontweight="bold")
    ax.set_title("MRL Eye Dataset — Valid OPEN vs CLOSED Class Distribution")
    ax.set_xlabel("Eye State Class")
    ax.set_ylabel("Number of Valid Images (count)")
    ax.set_ylim(0, max(counts.values) * 1.18 if total_v else 10)
    fig.text(0.5, 0.01, SOURCE_NOTE, ha="center", fontsize=8, color="#555555")
    plt.tight_layout(rect=[0, 0.03, 1, 1])
    p1 = out_dir / "01_open_closed_distribution.png"
    fig.savefig(p1, dpi=140)
    plt.close(fig)
    created.append(p1)

    # 2. Images per Subject (grouped by Train / Val / Test)
    fig, ax = plt.subplots(figsize=(14, 6))
    subj_df = (
        valid_df.groupby(["subject_id", "split"])["eye_state"]
        .value_counts()
        .unstack(fill_value=0)
        .reset_index()
    )
    for col in ("OPEN", "CLOSED"):
        if col not in subj_df.columns:
            subj_df[col] = 0
    subj_df["total"] = subj_df["OPEN"] + subj_df["CLOSED"]
    split_order = {"train": 0, "val": 1, "test": 2}
    subj_df["split_rank"] = subj_df["split"].map(split_order)
    subj_df = subj_df.sort_values(["split_rank", "total"], ascending=[True, False])

    x = np.arange(len(subj_df))
    colors = {"train": "#264653", "val": "#e9c46a", "test": "#e76f51"}
    bar_cols = [colors.get(s, "#888888") for s in subj_df["split"]]
    ax.bar(x, subj_df["total"], color=bar_cols, alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(subj_df["subject_id"], rotation=65, ha="right", fontsize=8)
    ax.set_title("Images per Subject (Grouped by Subject-Independent Split)")
    ax.set_xlabel("Subject ID")
    ax.set_ylabel("Number of Valid Images (count)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=colors[k]) for k in ("train", "val", "test")]
    ax.legend(handles, ["Train", "Validation", "Test"], title="Split")
    fig.text(0.5, 0.01, SOURCE_NOTE, ha="center", fontsize=8, color="#555555")
    plt.tight_layout(rect=[0, 0.03, 1, 1])
    p2 = out_dir / "02_images_per_subject.png"
    fig.savefig(p2, dpi=140)
    plt.close(fig)
    created.append(p2)

    # 3. Image Dimensions Distribution
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].hist(valid_df["width"], bins=30, color="#457b9d", edgecolor="white", alpha=0.9)
    axes[0].axvline(summary["width_stats"]["median"], color="#e63946", linestyle="--", label=f"Median={summary['width_stats']['median']:.0f}px")
    axes[0].set_title("Eye Crop Width Distribution")
    axes[0].set_xlabel("Image Width (pixels)")
    axes[0].set_ylabel("Image Count")
    axes[0].legend()

    axes[1].hist(valid_df["height"], bins=30, color="#2a9d8f", edgecolor="white", alpha=0.9)
    axes[1].axvline(summary["height_stats"]["median"], color="#e63946", linestyle="--", label=f"Median={summary['height_stats']['median']:.0f}px")
    axes[1].set_title("Eye Crop Height Distribution")
    axes[1].set_xlabel("Image Height (pixels)")
    axes[1].set_ylabel("Image Count")
    axes[1].legend()

    fig.suptitle("MRL Eye Dataset — Image Resolution Distribution", fontweight="bold")
    fig.text(0.5, 0.01, SOURCE_NOTE, ha="center", fontsize=8, color="#555555")
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    p3 = out_dir / "03_image_dimensions_distribution.png"
    fig.savefig(p3, dpi=140)
    plt.close(fig)
    created.append(p3)

    # 4. Metadata Distributions (Glasses, Lighting, Reflection, Sensor)
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    meta_specs = [
        ("glasses", {"0": "No Glasses (0)", "1": "Glasses (1)"}, "Glasses Distribution", "#457b9d"),
        ("illumination", {"0": "Bad Lighting (0)", "1": "Good Lighting (1)"}, "Lighting Conditions Distribution", "#2a9d8f"),
        ("reflection", {"0": "None (0)", "1": "Small (1)", "2": "Big (2)"}, "Reflection Level Distribution", "#e9c46a"),
        ("sensor_id", {"01": "RealSense (01)", "02": "IDS (02)", "03": "Aptina (03)"}, "Sensor Distribution", "#e76f51"),
    ]
    for ax, (col, label_map, title, color) in zip(axes.flat, meta_specs):
        col_str = valid_df[col].astype(str).str.zfill(2) if col == "sensor_id" else valid_df[col].astype(str)
        vc = col_str.value_counts()
        keys = list(label_map.keys())
        vals = [int(vc.get(k, 0)) for k in keys]
        labels = [label_map[k] for k in keys]
        bars = ax.bar(labels, vals, color=color, width=0.55)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + max(vals + [1]) * 0.02, f"{v:,}", ha="center", va="bottom", fontsize=9)
        ax.set_title(title)
        ax.set_ylabel("Image Count")
        ax.set_ylim(0, max(vals + [1]) * 1.18)

    fig.suptitle("MRL Eye Dataset — Official Filename Metadata Distributions", fontweight="bold")
    fig.text(0.5, 0.01, SOURCE_NOTE, ha="center", fontsize=8, color="#555555")
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    p4 = out_dir / "04_metadata_distributions.png"
    fig.savefig(p4, dpi=140)
    plt.close(fig)
    created.append(p4)

    # 5. Train / Validation / Test Split Balance
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    splits = ["train", "val", "test"]
    open_vals = [split_report["splits"][s]["eye_state_counts"].get("OPEN", 0) for s in splits]
    closed_vals = [split_report["splits"][s]["eye_state_counts"].get("CLOSED", 0) for s in splits]
    x_sp = np.arange(len(splits))
    axes[0].bar(x_sp - 0.18, open_vals, width=0.36, label="OPEN (0)", color="#2a9d8f")
    axes[0].bar(x_sp + 0.18, closed_vals, width=0.36, label="CLOSED (1)", color="#e76f51")
    axes[0].set_xticks(x_sp)
    axes[0].set_xticklabels([f"{s.upper()}\n({split_report['splits'][s]['subject_count']} subj)" for s in splits])
    axes[0].set_title("Image Counts by Split & Class")
    axes[0].set_ylabel("Valid Image Count")
    axes[0].legend()

    closed_pcts = [split_report["splits"][s]["closed_ratio"] * 100.0 for s in splits]
    img_pcts = [split_report["splits"][s]["image_ratio"] * 100.0 for s in splits]
    axes[1].bar(x_sp - 0.18, img_pcts, width=0.36, label="Share of Total Images (%)", color="#264653")
    axes[1].bar(x_sp + 0.18, closed_pcts, width=0.36, label="CLOSED Class Rate (%)", color="#f4a261")
    for idx_s, (ip, cp) in enumerate(zip(img_pcts, closed_pcts)):
        axes[1].text(idx_s - 0.18, ip + 1.2, f"{ip:.1f}%", ha="center", fontsize=8)
        axes[1].text(idx_s + 0.18, cp + 1.2, f"{cp:.1f}%", ha="center", fontsize=8)
    axes[1].set_xticks(x_sp)
    axes[1].set_xticklabels([s.upper() for s in splits])
    axes[1].set_ylim(0, 100)
    axes[1].set_title("Split Proportions & Class Balance (%)")
    axes[1].set_ylabel("Percentage (%)")
    axes[1].legend()

    fig.suptitle(f"Subject-Independent Split Summary (seed={split_report['random_seed']})", fontweight="bold")
    fig.text(0.5, 0.01, SOURCE_NOTE, ha="center", fontsize=8, color="#555555")
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    p5 = out_dir / "05_split_distribution.png"
    fig.savefig(p5, dpi=140)
    plt.close(fig)
    created.append(p5)

    # 6. Validation & Exclusions Breakdown
    fig, ax = plt.subplots(figsize=(9, 5))
    cat_labels = ["Valid Images"]
    cat_vals = [int(exclusion["valid_images"])]
    cat_colors = ["#2a9d8f"]
    for reason, cnt in sorted(exclusion["exclusion_reason_counts"].items()):
        cat_labels.append(reason)
        cat_vals.append(int(cnt))
        cat_colors.append("#e76f51")
    if len(cat_labels) == 1:
        cat_labels.append("Excluded (0)")
        cat_vals.append(0)
        cat_colors.append("#bbbbbb")

    y_pos = np.arange(len(cat_labels))
    bars = ax.barh(y_pos, cat_vals, color=cat_colors)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(cat_labels)
    ax.invert_yaxis()
    for b, v in zip(bars, cat_vals):
        ax.text(v + max(cat_vals + [1]) * 0.01, b.get_y() + b.get_height() / 2, f"{v:,}", va="center", fontsize=9)
    ax.set_title("Dataset Validation & Exclusion Summary")
    ax.set_xlabel("Number of Image Files (count)")
    ax.set_xlim(0, max(cat_vals + [1]) * 1.15)
    fig.text(0.5, 0.01, SOURCE_NOTE, ha="center", fontsize=8, color="#555555")
    plt.tight_layout(rect=[0, 0.03, 1, 1])
    p6 = out_dir / "06_validation_and_exclusions.png"
    fig.savefig(p6, dpi=140)
    plt.close(fig)
    created.append(p6)

    return created


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate EDA charts for MRL Eye Dataset.")
    parser.add_argument("--splits-csv", default="data/manifests/mrl_splits.csv")
    parser.add_argument("--summary-json", default="artifacts/dataset/dataset_summary.json")
    parser.add_argument("--exclusion-json", default="artifacts/dataset/exclusion_report.json")
    parser.add_argument("--split-report-json", default="artifacts/dataset/split_report.json")
    parser.add_argument("--charts-dir", default="artifacts/dataset/charts")
    args = parser.parse_args()

    try:
        paths = generate_eda_charts(
            splits_csv=args.splits_csv,
            summary_json=args.summary_json,
            exclusion_json=args.exclusion_json,
            split_report_json=args.split_report_json,
            charts_dir=args.charts_dir,
        )
        print(f"Generated {len(paths)} EDA charts in {args.charts_dir}")
        return 0
    except Exception as exc:
        print(f"[ERROR] EDA generation failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
