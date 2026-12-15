"""Reproducible Dev experiments for DMS-HYBRID-01 (H0..H4) on External RGB DEV split.

Scientific & Leakage Discipline:
- Evaluates STRICTLY on DEV split (EB8_S1, EB8_S2, TF_S1; 5 videos, 46,037 post-cal frames).
- LOCKED TEST split (EB8_S3, EB8_S4) is NEVER loaded or evaluated here.
- Uses the EXACT canonical DriverTemporalAnalyzer + HybridEyeStateFusion used by runtime
  (ZERO duplicated fusion logic between offline evaluation and production).
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from src.calibration import BaselineCalibrator
from src.config import BaselineConfig
from src.evaluation.external_rgb_adapter import (
    EXTERNAL_RGB_REGISTRY,
    verify_subject_disjoint_split,
)
from src.evaluation.rgb_eval import (
    BLINK_MATCH_TOLERANCE_SEC,
    TimeInterval,
    compute_frame_classification_metrics,
    match_events,
)
from src.eye_fusion import HybridEyeStateFusion, HybridFusionConfig
from src.temporal_detector import DriverTemporalAnalyzer, FrameMetricsInput


def load_dev_cached_videos(cache_dir: Path) -> list[dict[str, Any]]:
    """Load pre-extracted single-pass feature caches strictly for DEV split videos."""
    dev_specs = [s for s in EXTERNAL_RGB_REGISTRY if s.split == "dev"]
    videos: list[dict[str, Any]] = []
    for spec in dev_specs:
        matches = sorted(cache_dir.glob(f"{spec.session_id}_*_v1.json"))
        if not matches:
            raise FileNotFoundError(
                f"Missing cached Dev features for {spec.session_id} under {cache_dir}. "
                "Run src.evaluation.run_external_rgb_experiments first."
            )
        payload = json.loads(matches[0].read_text(encoding="utf-8"))
        if payload.get("split") != "dev":
            raise ValueError(f"Refusing to load non-dev cache file: {matches[0]}")
        videos.append(payload)
    return videos


def evaluate_candidate(
    cached_videos: list[dict[str, Any]],
    *,
    candidate_name: str,
    active_mode: str,
    fusion_config: HybridFusionConfig | None = None,
    hybrid_use_ear_blink: bool = True,
    roi_key: str = "R0_baseline_pad160",
    ear_baseline_preds: dict[str, list[str]] | None = None,
) -> tuple[dict[str, Any], dict[str, list[str]]]:
    """Run one candidate through canonical DriverTemporalAnalyzer across all Dev videos."""
    all_gt: list[str] = []
    all_pred: list[str] = []
    all_ear_a3: list[str] = []
    all_svm_r0: list[str] = []
    all_svm_reasons: list[str] = []

    subj_gt: dict[str, list[str]] = defaultdict(list)
    subj_pred: dict[str, list[str]] = defaultdict(list)
    subj_fa: dict[str, int] = defaultdict(int)
    subj_dur: dict[str, float] = defaultdict(float)
    subj_sticky: dict[str, int] = defaultdict(int)

    reason_counts: Counter[str] = Counter()
    worse_than_ear_by_reason: Counter[str] = Counter()
    better_than_ear_by_reason: Counter[str] = Counter()
    worse_examples_summary: Counter[str] = Counter()

    per_video: list[dict[str, Any]] = []
    preds_by_video: dict[str, list[str]] = {}
    step_latencies_ms: list[float] = []

    total_dur_min = 0.0
    total_gt_comp = total_gt_all = total_pred_blinks = total_tp_comp = total_tp_all = 0
    total_false_l1 = 0
    total_sticky = 0

    for vid in cached_videos:
        sid = str(vid["session_id"])
        subj = str(vid["subject_id"])
        cfg = BaselineConfig(enable_audio=False)  # Canonical A3: mult=0.70, hyst=0.015, blink_min=0.025
        cal = BaselineCalibrator(
            duration_sec=cfg.calibration_duration_sec,
            max_duration_sec=cfg.calibration_max_duration_sec,
            min_samples=cfg.calibration_min_samples,
            stable_frames_required=cfg.calibration_stable_frames,
            multiplier=cfg.ear_calibration_multiplier,
            default_threshold=cfg.ear_threshold_default,
        )
        fusion_engine = HybridEyeStateFusion(fusion_config) if fusion_config is not None else None
        analyzer = DriverTemporalAnalyzer(
            cfg,
            hybrid_fusion=fusion_engine,
            hybrid_use_ear_blink=hybrid_use_ear_blink,
        )

        rows = vid["rows"]
        last_ts = float(rows[-1]["ts"]) if rows else 0.0
        cal_end_ts = 0.0

        gt_v: list[str] = []
        pr_v: list[str] = []
        pred_blinks: list[TimeInterval] = []
        prev_obs = 0.0
        prev_ear_obs = 0.0
        in_ep = False
        ep_count = 0
        sticky_v = 0
        vid_reason_counts: Counter[str] = Counter()

        ear_ref = ear_baseline_preds.get(sid) if ear_baseline_preds is not None else None
        ref_idx = 0

        for r in rows:
            ts = float(r["ts"])
            if not cal.is_finished:
                hp = (
                    (r["p"], r["y"], r["r"])
                    if (r["p"] is not None and r["y"] is not None and r["r"] is not None)
                    else None
                )
                prof = cal.add_sample(ts, r["eL"], r["eR"], head_pose=hp)
                if prof is not None:
                    cal_end_ts = ts
                    analyzer.set_calibration(
                        prof.ear_threshold,
                        (prof.neutral_pitch_deg, prof.neutral_yaw_deg, prof.neutral_roll_deg),
                    )
                continue

            svm_info = r["svm"][roi_key]
            obs = FrameMetricsInput(
                timestamp_sec=ts,
                has_face=bool(r["face"]),
                ear_left=r["eL"],
                ear_right=r["eR"],
                mar=r["mar"],
                pitch_deg=r["p"],
                yaw_deg=r["y"],
                roll_deg=r["r"],
                active_mode=active_mode,
                external_eye_state=svm_info["agg"] if active_mode == "svm" else None,
                svm_agg_label=svm_info["agg"],
                svm_agg_margin=svm_info["m"],
                svm_agg_reason=svm_info["rsn"],
                roi_quality_left=svm_info["qL"],
                roi_quality_right=svm_info["qR"],
            )

            t0 = time.perf_counter()
            snap = analyzer.update(obs)
            step_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

            gt_lbl = str(r["gt"])
            gt_v.append(gt_lbl)
            pr_v.append(snap.eye_state)
            all_ear_a3.append(snap.ear_eye_state)
            all_svm_r0.append(str(svm_info["agg"]))
            all_svm_reasons.append(str(svm_info["rsn"]))

            if snap.hybrid_reason:
                reason_counts[snap.hybrid_reason] += 1
                vid_reason_counts[snap.hybrid_reason] += 1

            if gt_lbl == "OPEN" and snap.eye_state == "CLOSED" and snap.observed_closed_sec >= 0.6:
                sticky_v += 1

            if ear_ref is not None and ref_idx < len(ear_ref) and gt_lbl in ("OPEN", "CLOSED"):
                ear_p = ear_ref[ref_idx]
                hyb_p = snap.eye_state
                if ear_p == gt_lbl and hyb_p != gt_lbl:
                    worse_than_ear_by_reason[snap.hybrid_reason or active_mode] += 1
                    worse_examples_summary[f"GT={gt_lbl}|EAR={ear_p}->HYB={hyb_p}|{snap.hybrid_reason}"] += 1
                elif ear_p != gt_lbl and hyb_p == gt_lbl:
                    better_than_ear_by_reason[snap.hybrid_reason or active_mode] += 1
            ref_idx += 1

            if snap.event == "blink_detected":
                dur_src = prev_ear_obs if (active_mode == "hybrid" and hybrid_use_ear_blink) else prev_obs
                dur = max(0.025, dur_src)
                pred_blinks.append(TimeInterval(max(0.0, ts - dur), ts, "blink"))
            prev_obs = snap.observed_closed_sec
            prev_ear_obs = analyzer._ear_observed_closed_sec

            if snap.alert_level >= 1 and not in_ep:
                in_ep = True
                ep_count += 1
            elif snap.alert_level == 0:
                in_ep = False

        eval_dur_min = max((last_ts - cal_end_ts) / 60.0, 1e-6)
        gt_b_comp = [TimeInterval(b[0], b[1], b[2]) for b in vid["gt_blinks_complete"] if b[0] >= cal_end_ts]
        gt_b_all = [TimeInterval(b[0], b[1], b[2]) for b in vid["gt_blinks_all"] if b[0] >= cal_end_ts]
        mb_comp = match_events(gt_b_comp, pred_blinks, tolerance_sec=BLINK_MATCH_TOLERANCE_SEC, duration_minutes=eval_dur_min)
        mb_all = match_events(gt_b_all, pred_blinks, tolerance_sec=BLINK_MATCH_TOLERANCE_SEC, duration_minutes=eval_dur_min)
        fm = compute_frame_classification_metrics(gt_v, pr_v)

        preds_by_video[sid] = pr_v
        all_gt.extend(gt_v)
        all_pred.extend(pr_v)
        subj_gt[subj].extend(gt_v)
        subj_pred[subj].extend(pr_v)
        subj_fa[subj] += ep_count
        subj_dur[subj] += eval_dur_min
        subj_sticky[subj] += sticky_v

        total_dur_min += eval_dur_min
        total_gt_comp += len(gt_b_comp)
        total_gt_all += len(gt_b_all)
        total_pred_blinks += len(pred_blinks)
        total_tp_comp += mb_comp["matched_tp"]
        total_tp_all += mb_all["matched_tp"]
        total_false_l1 += ep_count
        total_sticky += sticky_v

        per_video.append(
            {
                "session_id": sid,
                "subject_id": subj,
                "valid_coverage": fm["valid_coverage"],
                "unknown_rate": fm["unknown_rate"],
                "macro_f1": fm["macro_f1_on_covered"],
                "closed_recall": fm["closed_recall"],
                "closed_fnr": fm["closed_fnr"],
                "open_fpr": fm["open_fpr"],
                "blink_comp_recall": mb_comp["recall"],
                "blink_all_precision": mb_all["precision"],
                "blink_all_f1": mb_all["f1"] if "f1" in mb_all else (
                    round(2 * mb_all["precision"] * mb_all["recall"] / (mb_all["precision"] + mb_all["recall"]), 4)
                    if (mb_all["precision"] + mb_all["recall"]) > 0
                    else 0.0
                ),
                "pred_blinks": len(pred_blinks),
                "gt_blinks_all": len(gt_b_all),
                "false_l1_episodes": ep_count,
                "false_alarms_per_minute": round(ep_count / eval_dur_min, 4),
                "sticky_closed_frames": sticky_v,
            }
        )

    agg_fm = compute_frame_classification_metrics(all_gt, all_pred)
    blink_prec_all = round(total_tp_all / total_pred_blinks, 4) if total_pred_blinks else 0.0
    blink_rec_comp = round(total_tp_comp / total_gt_comp, 4) if total_gt_comp else 0.0
    blink_rec_all = round(total_tp_all / total_gt_all, 4) if total_gt_all else 0.0
    blink_f1_all = (
        round(2 * blink_prec_all * blink_rec_all / (blink_prec_all + blink_rec_all), 4)
        if (blink_prec_all + blink_rec_all) > 0
        else 0.0
    )

    per_subject: list[dict[str, Any]] = []
    for subj in sorted(subj_gt.keys()):
        sfm = compute_frame_classification_metrics(subj_gt[subj], subj_pred[subj])
        per_subject.append(
            {
                "subject_id": subj,
                "valid_coverage": sfm["valid_coverage"],
                "unknown_rate": sfm["unknown_rate"],
                "macro_f1": sfm["macro_f1_on_covered"],
                "closed_recall": sfm["closed_recall"],
                "open_fpr": sfm["open_fpr"],
                "false_l1_episodes": subj_fa[subj],
                "false_alarms_per_minute": round(subj_fa[subj] / max(subj_dur[subj], 1e-6), 4),
                "sticky_closed_frames": subj_sticky[subj],
            }
        )

    disagree_a3_vs_r0: dict[str, int] = {}
    if active_mode == "ear":
        c = Counter(zip(all_ear_a3, all_svm_r0))
        disagree_a3_vs_r0 = {
            "both_open": c[("OPEN", "OPEN")],
            "both_closed": c[("CLOSED", "CLOSED")],
            "ear_a3_closed_svm_r0_open": c[("CLOSED", "OPEN")],
            "ear_a3_closed_svm_r0_unknown": c[("CLOSED", "UNKNOWN")],
            "ear_a3_open_svm_r0_closed": c[("OPEN", "CLOSED")],
            "ear_a3_open_svm_r0_unknown": c[("OPEN", "UNKNOWN")],
            "ear_a3_unknown_svm_r0_unknown": c[("UNKNOWN", "UNKNOWN")],
            "total_post_cal_frames": len(all_ear_a3),
        }

    result: dict[str, Any] = {
        "candidate": candidate_name,
        "active_mode": active_mode,
        "fusion_config": fusion_config.to_dict() if fusion_config is not None else None,
        "hybrid_use_ear_blink": hybrid_use_ear_blink if active_mode == "hybrid" else None,
        "frame_metrics": agg_fm,
        "blink_summary": {
            "gt_complete": total_gt_comp,
            "gt_all": total_gt_all,
            "pred_blinks": total_pred_blinks,
            "count_error_vs_all": total_pred_blinks - total_gt_all,
            "complete_blink_recall": blink_rec_comp,
            "all_blink_recall": blink_rec_all,
            "all_blink_precision": blink_prec_all,
            "all_blink_f1": blink_f1_all,
        },
        "false_l1_episodes_total": total_false_l1,
        "false_alarms_per_minute": round(total_false_l1 / max(total_dur_min, 1e-6), 4),
        "sticky_closed_frames_ge_0p6s": total_sticky,
        "eval_duration_minutes": round(total_dur_min, 2),
        "temporal_fusion_latency_ms": {
            "median": round(float(np.median(step_latencies_ms)), 5),
            "p95": round(float(np.percentile(step_latencies_ms, 95)), 5),
        },
        "per_subject": per_subject,
        "per_video": per_video,
    }
    if reason_counts:
        result["fusion_reason_counts"] = dict(reason_counts.most_common())
    if ear_baseline_preds is not None:
        result["vs_ear_a3_frame_diff"] = {
            "better_frames_total": int(sum(better_than_ear_by_reason.values())),
            "worse_frames_total": int(sum(worse_than_ear_by_reason.values())),
            "better_by_reason": dict(better_than_ear_by_reason.most_common()),
            "worse_by_reason": dict(worse_than_ear_by_reason.most_common()),
            "worse_breakdown": dict(worse_examples_summary.most_common()),
        }
    if disagree_a3_vs_r0:
        result["a3_vs_r0_disagreement_matrix"] = disagree_a3_vs_r0

    return result, preds_by_video


def main() -> int:
    parser = argparse.ArgumentParser(description="Run DMS-HYBRID-01 Dev experiments on Eyeblink8 + Talking Face.")
    parser.add_argument("--cache-dir", default="data/external_rgb/cache")
    parser.add_argument("--out", default="artifacts/evaluation/hybrid_dev_experiments.json")
    args = parser.parse_args()

    split_check = verify_subject_disjoint_split()
    if not split_check["disjoint_ok"]:
        raise RuntimeError(f"Subject leakage detected: {split_check}")

    cached_videos = load_dev_cached_videos(Path(args.cache_dir))

    h0_res, h0_preds = evaluate_candidate(
        cached_videos,
        candidate_name="H0_ear_a3",
        active_mode="ear",
    )
    h1_res, _ = evaluate_candidate(
        cached_videos,
        candidate_name="H1_svm_r0",
        active_mode="svm",
        ear_baseline_preds=h0_preds,
    )

    hybrid_specs: list[tuple[str, HybridFusionConfig, bool]] = [
        (
            "H2_agreement_aware",
            HybridFusionConfig(policy="agreement_aware"),
            True,
        ),
        (
            "H3a_borderline_d75_m25",
            HybridFusionConfig(
                policy="borderline_margin_aware",
                deep_ear_ratio=0.75,
                svm_open_veto_margin=0.25,
            ),
            True,
        ),
        (
            "H3b_borderline_d75_m40",
            HybridFusionConfig(
                policy="borderline_margin_aware",
                deep_ear_ratio=0.75,
                svm_open_veto_margin=0.40,
            ),
            True,
        ),
        (
            "H3c_borderline_d70_m25",
            HybridFusionConfig(
                policy="borderline_margin_aware",
                deep_ear_ratio=0.70,
                svm_open_veto_margin=0.25,
            ),
            True,
        ),
        (
            "H3a_ablation_fused_blink",
            HybridFusionConfig(
                policy="borderline_margin_aware",
                deep_ear_ratio=0.75,
                svm_open_veto_margin=0.25,
            ),
            False,
        ),
        (
            "H4_temporal_k3_d75_m25",
            HybridFusionConfig(
                policy="temporal_consistency_aware",
                deep_ear_ratio=0.75,
                svm_open_veto_margin=0.25,
                temporal_open_confirm_frames=3,
            ),
            True,
        ),
    ]

    candidates = [h0_res, h1_res]
    for cname, fcfg, use_ear_blink in hybrid_specs:
        res, _ = evaluate_candidate(
            cached_videos,
            candidate_name=cname,
            active_mode="hybrid",
            fusion_config=fcfg,
            hybrid_use_ear_blink=use_ear_blink,
            ear_baseline_preds=h0_preds,
        )
        candidates.append(res)

    report = {
        "evaluated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "split_used": "dev_only",
        "locked_test_touched": False,
        "split_verification": split_check,
        "frozen_svm_sha256": cached_videos[0]["frozen_svm_sha256"],
        "a3_vs_r0_disagreement_matrix": h0_res.pop("a3_vs_r0_disagreement_matrix"),
        "candidates": candidates,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("=== A3 vs R0 Disagreement Matrix (Dev, post-cal) ===")
    print(json.dumps(report["a3_vs_r0_disagreement_matrix"], indent=2))
    print("\n=== DMS-HYBRID-01 DEV CANDIDATE MATRIX ===")
    hdr = f"{'Candidate':26s} | {'Cov':6s} | {'UNK':6s} | {'MacF1':6s} | {'C_Rec':6s} | {'O_FPR':6s} | {'BlkF1':6s} | {'FA_L1':5s} | {'FA/m':5s} | {'Sticky':6s} | {'Bet/Wrs':10s}"
    print(hdr)
    print("-" * len(hdr))
    for c in candidates:
        fm = c["frame_metrics"]
        bs = c["blink_summary"]
        diff = c.get("vs_ear_a3_frame_diff")
        bw = f"+{diff['better_frames_total']}/-{diff['worse_frames_total']}" if diff else "baseline"
        print(
            f"{c['candidate']:26s} | "
            f"{fm['valid_coverage']*100:5.2f}% | "
            f"{fm['unknown_rate']*100:5.2f}% | "
            f"{fm['macro_f1_on_covered']:6.4f} | "
            f"{fm['closed_recall']*100:5.2f}% | "
            f"{fm['open_fpr']*100:5.2f}% | "
            f"{bs['all_blink_f1']:6.4f} | "
            f"{c['false_l1_episodes_total']:5d} | "
            f"{c['false_alarms_per_minute']:5.3f} | "
            f"{c['sticky_closed_frames_ge_0p6s']:6d} | "
            f"{bw:10s}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
