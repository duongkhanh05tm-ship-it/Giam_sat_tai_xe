"""DMS-HYBRID-02 robustness evaluation on NITYMED+FL3D (RGB_NIGHT_REAL_CAR) & Simuletic (RGB_SYNTHETIC).

Scientific & Leakage Discipline:
- Evaluates strictly separated by modality:
    1. NITYMED + FL3D DEV split (11 subjects, 25 videos, 82 prolonged >= 1.2s events, real moving cars at night).
       (NITYMED Held-Out Test & Eyeblink8 Locked Test EB8_S3/EB8_S4 are NEVER touched here.)
    2. Simuletic DMS Free Sample (6 synthetic sequences, 168 frames — supplementary ONLY).
- Uses the EXACT canonical pipeline components: MediaPipeFaceLandmarker, extract_dual_eye_rois (R0 pad=1.6),
  RealTimeSVMEyeClassifier (frozen SHA-256 verified), BaselineCalibrator (A3), DriverTemporalAnalyzer,
  and HybridEyeStateFusion (H3a frozen reference at 7d8afb1).
- Reports BOTH covered-frame metrics AND UNKNOWN-penalized metrics with explicit formulas,
  plus prolonged-closure event recall, missed events, detection delay, recovery delay,
  yawning-context false-alarm rate, glasses vs no-glasses breakdown, and disagreement failure cases.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np

from src.calibration import BaselineCalibrator
from src.config import BaselineConfig
from src.evaluation.rgb_eval import TimeInterval
from src.evaluation.supplementary_rgb_adapter import (
    NITYMED_FL3D_REGISTRY,
    SupplementaryVideoSpec,
    parse_fl3d_video_annotations,
    parse_simuletic_sequences,
    verify_nitymed_subject_disjoint_split,
)
from src.eye_fusion import HybridEyeStateFusion, HybridFusionConfig
from src.eye_roi import EyeROIConfig, extract_dual_eye_rois
from src.face_landmarker import MediaPipeFaceLandmarker
from src.face_metrics import (
    LEFT_EYE_IDX,
    RIGHT_EYE_IDX,
    eye_aspect_ratio,
    head_pose_angles,
    head_pose_from_transform_matrix,
    mouth_aspect_ratio,
)
from src.svm_eye_classifier import RealTimeSVMEyeClassifier, SVMEyeClassifierConfig
from src.temporal_detector import DriverTemporalAnalyzer, FrameMetricsInput


def compute_strict_frame_metrics(gt_labels: list[str], pred_labels: list[str]) -> dict[str, Any]:
    """Compute covered AND UNKNOWN-penalized frame metrics with explicit definitions.

    UNKNOWN-penalized formula (cannot be gamed by predicting UNKNOWN):
    - UNKNOWN on GT=CLOSED counts as FN_closed (penalizes CLOSED Recall & F1).
    - UNKNOWN on GT=OPEN   counts as FP_open_as_unknown (penalizes OPEN Recall & F1).
    - Macro F1 (penalizing UNKNOWN) = 0.5 * (F1_closed_pen + F1_open_pen), where:
        Precision_closed_pen = TP / (TP + FP)
        Recall_closed_pen    = TP / (TP + FN + UNK_on_CLOSED)
        Precision_open_pen   = TN / (TN + FN)
        Recall_open_pen      = TN / (TN + FP + UNK_on_OPEN)
    """
    tp = fp = tn = fn = unk_on_closed = unk_on_open = gt_unk = 0
    for gt, pr in zip(gt_labels, pred_labels):
        if gt not in ("OPEN", "CLOSED"):
            gt_unk += 1
            continue
        if pr not in ("OPEN", "CLOSED"):
            if gt == "CLOSED":
                unk_on_closed += 1
            else:
                unk_on_open += 1
            continue
        if gt == "CLOSED" and pr == "CLOSED":
            tp += 1
        elif gt == "OPEN" and pr == "CLOSED":
            fp += 1
        elif gt == "OPEN" and pr == "OPEN":
            tn += 1
        elif gt == "CLOSED" and pr == "OPEN":
            fn += 1

    gt_known = tp + fp + tn + fn + unk_on_closed + unk_on_open
    covered = tp + fp + tn + fn
    unk_total = unk_on_closed + unk_on_open

    def _f1(p: float, r: float) -> float:
        return (2.0 * p * r / (p + r)) if (p + r) > 0.0 else 0.0

    # Covered-only metrics
    c_prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    c_rec_cov = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    o_prec = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    o_rec_cov = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    macro_f1_cov = 0.5 * (_f1(c_prec, c_rec_cov) + _f1(o_prec, o_rec_cov))

    # UNKNOWN-penalized metrics (strict)
    c_rec_pen = tp / (tp + fn + unk_on_closed) if (tp + fn + unk_on_closed) > 0 else 0.0
    o_rec_pen = tn / (tn + fp + unk_on_open) if (tn + fp + unk_on_open) > 0 else 0.0
    macro_f1_pen = 0.5 * (_f1(c_prec, c_rec_pen) + _f1(o_prec, o_rec_pen))

    open_fpr_cov = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    open_fpr_all = fp / (fp + tn + unk_on_open) if (fp + tn + unk_on_open) > 0 else 0.0

    return {
        "gt_known_frames": gt_known,
        "gt_unknown_frames": gt_unk,
        "covered_frames": covered,
        "valid_coverage": round(covered / gt_known, 4) if gt_known else 0.0,
        "unknown_rate": round(unk_total / gt_known, 4) if gt_known else 0.0,
        "macro_f1_on_covered": round(macro_f1_cov, 4),
        "macro_f1_penalizing_unknown": round(macro_f1_pen, 4),
        "closed_recall_on_covered": round(c_rec_cov, 4),
        "closed_recall_including_unknown": round(c_rec_pen, 4),
        "closed_precision": round(c_prec, 4),
        "open_fpr_on_covered": round(open_fpr_cov, 4),
        "open_fpr_all_open_gt": round(open_fpr_all, 4),
        "confusion_matrix": {
            "TP_closed_as_closed": tp,
            "FP_open_as_closed": fp,
            "TN_open_as_open": tn,
            "FN_closed_as_open": fn,
            "UNKNOWN_on_GT_CLOSED": unk_on_closed,
            "UNKNOWN_on_GT_OPEN": unk_on_open,
        },
    }


def match_prolonged_alerts(
    gt_events: list[TimeInterval],
    pred_alerts: list[TimeInterval],
    *,
    tolerance_sec: float = 0.50,
) -> dict[str, Any]:
    """1-to-1 greedy matching of L1+ alert episodes to GT prolonged closure events (>= 1.2s).

    Also computes detection_delay = (alert_start - gt_start) and
    recovery_delay = max(0.0, alert_end - gt_end).
    """
    candidates: list[tuple[float, int, int]] = []
    for gi, g in enumerate(gt_events):
        for pi, p in enumerate(pred_alerts):
            ov = min(g.end_sec, p.end_sec) - max(g.start_sec, p.start_sec)
            if ov > 0.0:
                candidates.append((ov, gi, pi))
            else:
                gap = max(g.start_sec - p.end_sec, p.start_sec - g.end_sec)
                if gap <= tolerance_sec:
                    candidates.append((-gap, gi, pi))

    candidates.sort(key=lambda x: x[0], reverse=True)
    used_g: set[int] = set()
    used_p: set[int] = set()
    det_delays: list[float] = []
    rec_delays: list[float] = []

    for _, gi, pi in candidates:
        if gi in used_g or pi in used_p:
            continue
        used_g.add(gi)
        used_p.add(pi)
        g = gt_events[gi]
        p = pred_alerts[pi]
        det_delays.append(round(p.start_sec - g.start_sec, 4))
        rec_delays.append(round(max(0.0, p.end_sec - g.end_sec), 4))

    tp = len(used_g)
    missed = len(gt_events) - tp
    fa = len(pred_alerts) - len(used_p)
    return {
        "gt_events": len(gt_events),
        "pred_alerts": len(pred_alerts),
        "matched_tp": tp,
        "missed_events": missed,
        "unmatched_false_alerts": fa,
        "recall": round(tp / len(gt_events), 4) if gt_events else None,
        "detection_delays": det_delays,
        "recovery_delays": rec_delays,
    }


def extract_or_load_nitymed_video(
    spec: SupplementaryVideoSpec,
    *,
    ext_root: Path,
    cache_dir: Path,
    svm_clf: RealTimeSVMEyeClassifier,
    roi_cfg: EyeROIConfig,
    cfg: BaselineConfig,
) -> dict[str, Any]:
    """Single-pass feature extraction for one NITYMED+FL3D 720p video with local JSON cache."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{spec.session_id}_{svm_clf.model_sha256[:12]}_v1.json"
    if cache_path.is_file():
        return json.loads(cache_path.read_text(encoding="utf-8"))

    vid_path = ext_root / spec.rel_video_path
    ann_path = ext_root / spec.rel_json_path

    cap = cv2.VideoCapture(str(vid_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open NITYMED video: {vid_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    if fps < 5.0 or fps > 120.0:
        fps = 25.0

    gt = parse_fl3d_video_annotations(ann_path, fps=fps)
    rows: list[dict[str, Any]] = []
    fid = 0
    t0_wall = time.perf_counter()

    try:
        with MediaPipeFaceLandmarker(cfg) as landmarker:
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                ts_sec = fid / fps
                ts_ms = int(round(ts_sec * 1000.0))
                h, w = frame.shape[:2]
                face_obs = landmarker.detect_video_frame(frame, ts_ms)

                ear_l = ear_r = mar = None
                pitch = yaw = roll = None
                svm_d = {"agg": "UNKNOWN", "m": None, "rsn": "NO_FACE", "qL": "NONE", "qR": "NONE"}

                if face_obs.has_face and face_obs.landmarks is not None:
                    lm = face_obs.landmarks
                    ear_l = eye_aspect_ratio(lm, LEFT_EYE_IDX, w, h)
                    ear_r = eye_aspect_ratio(lm, RIGHT_EYE_IDX, w, h)
                    mar = mouth_aspect_ratio(lm, w, h)
                    hp = head_pose_from_transform_matrix(face_obs.transform_matrix) or head_pose_angles(lm, w, h)
                    if hp is not None:
                        pitch, yaw, roll = round(hp[0], 2), round(hp[1], 2), round(hp[2], 2)
                    dual = extract_dual_eye_rois(frame, lm, config=roi_cfg)
                    sout = svm_clf.predict_from_rois(dual)
                    svm_d = {
                        "agg": sout.aggregate_label,
                        "m": round(sout.aggregate_margin, 4) if sout.aggregate_margin is not None else None,
                        "rsn": sout.aggregation_reason,
                        "qL": sout.left.quality_status,
                        "qR": sout.right.quality_status,
                    }

                rows.append({
                    "fid": fid,
                    "ts": round(ts_sec, 4),
                    "gt": gt.frame_eye_states.get(fid, "UNKNOWN"),
                    "yw": fid in gt.yawning_frames,
                    "face": bool(face_obs.has_face),
                    "eL": round(ear_l, 5) if ear_l is not None else None,
                    "eR": round(ear_r, 5) if ear_r is not None else None,
                    "mar": round(mar, 4) if mar is not None else None,
                    "p": pitch,
                    "y": yaw,
                    "r": roll,
                    "svm": svm_d,
                })
                fid += 1
    finally:
        cap.release()

    payload = {
        "session_id": spec.session_id,
        "subject_id": spec.subject_id,
        "split": spec.split,
        "glasses": spec.glasses,
        "category": spec.category,
        "fps": round(fps, 2),
        "frames_decoded": fid,
        "extract_wall_sec": round(time.perf_counter() - t0_wall, 2),
        "frozen_svm_sha256": svm_clf.model_sha256,
        "gt_counts": gt.counts,
        "gt_prolonged": [[p.start_sec, p.end_sec, p.label] for p in gt.prolonged_closure_events],
        "gt_yawning": [[y.start_sec, y.end_sec, y.label] for y in gt.yawning_events],
        "rows": rows,
    }
    cache_path.write_text(json.dumps(payload), encoding="utf-8")
    print(f"  Cached {spec.session_id}: {fid} frames in {payload['extract_wall_sec']}s (prolonged={len(gt.prolonged_closure_events)})")
    return payload


def evaluate_method_on_nitymed(
    cached_videos: list[dict[str, Any]],
    *,
    method_name: str,
    active_mode: str,
    fusion_config: HybridFusionConfig | None = None,
) -> dict[str, Any]:
    """Evaluate EAR A3, SVM R0, or Hybrid H3a on cached NITYMED+FL3D Dev videos."""
    all_gt: list[str] = []
    all_pred: list[str] = []
    subj_gt: dict[str, list[str]] = defaultdict(list)
    subj_pred: dict[str, list[str]] = defaultdict(list)
    subj_prolonged_tp: dict[str, int] = defaultdict(int)
    subj_prolonged_gt: dict[str, int] = defaultdict(int)
    subj_fa: dict[str, int] = defaultdict(int)
    subj_dur: dict[str, float] = defaultdict(float)

    glasses_gt: dict[str, list[str]] = {"glasses": [], "no_glasses": []}
    glasses_pred: dict[str, list[str]] = {"glasses": [], "no_glasses": []}
    glasses_p_tp: dict[str, int] = {"glasses": 0, "no_glasses": 0}
    glasses_p_gt: dict[str, int] = {"glasses": 0, "no_glasses": 0}
    glasses_fa: dict[str, int] = {"glasses": 0, "no_glasses": 0}
    glasses_dur: dict[str, float] = {"glasses": 0.0, "no_glasses": 0.0}

    yawn_frames_total = 0
    yawn_pred_closed = 0
    yawn_pred_unknown = 0
    yawn_alert_frames = 0
    yawn_videos_with_l1 = 0
    yawn_videos_total = 0

    # Key diagnostic slices mandated in Section 4
    diag = Counter()
    reason_counts = Counter()

    all_det_delays: list[float] = []
    all_rec_delays: list[float] = []
    total_p_gt = total_p_tp = total_p_missed = total_fa = 0
    total_dur_min = 0.0
    per_video: list[dict[str, Any]] = []

    for vid in cached_videos:
        cfg = BaselineConfig(enable_audio=False)  # A3 canonical
        cal = BaselineCalibrator(
            duration_sec=cfg.calibration_duration_sec,
            max_duration_sec=cfg.calibration_max_duration_sec,
            min_samples=cfg.calibration_min_samples,
            stable_frames_required=cfg.calibration_stable_frames,
            multiplier=cfg.ear_calibration_multiplier,
            default_threshold=cfg.ear_threshold_default,
        )
        fus = HybridEyeStateFusion(fusion_config) if fusion_config is not None else None
        analyzer = DriverTemporalAnalyzer(cfg, hybrid_fusion=fus, hybrid_use_ear_blink=True)

        rows = vid["rows"]
        last_ts = float(rows[-1]["ts"]) if rows else 0.0
        cal_end_ts = 0.0
        cal_ok = False

        gt_v: list[str] = []
        pr_v: list[str] = []
        alert_intervals: list[TimeInterval] = []
        ep_start: float | None = None
        ep_last_alert: float | None = None
        yawn_l1_hit = False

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
                    cal_ok = prof.calibrated
                    analyzer.set_calibration(
                        prof.ear_threshold,
                        (prof.neutral_pitch_deg, prof.neutral_yaw_deg, prof.neutral_roll_deg),
                    )
                continue

            svm_info = r["svm"]
            snap = analyzer.update(
                FrameMetricsInput(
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
            )

            gt_lbl = str(r["gt"])
            gt_v.append(gt_lbl)
            pr_v.append(snap.eye_state)
            if snap.hybrid_reason:
                reason_counts[snap.hybrid_reason] += 1

            # Yawning context tracking
            if r["yw"]:
                yawn_frames_total += 1
                if snap.eye_state == "CLOSED":
                    yawn_pred_closed += 1
                elif snap.eye_state == "UNKNOWN":
                    yawn_pred_unknown += 1
                if snap.alert_level >= 1:
                    yawn_alert_frames += 1
                    yawn_l1_hit = True

            # Section 4 diagnostic failure slices
            if gt_lbl in ("OPEN", "CLOSED"):
                if snap.ear_eye_state == "OPEN" and svm_info["agg"] == "CLOSED":
                    diag[f"ear_open_svm_closed|GT={gt_lbl}"] += 1
                if snap.ear_eye_state == "CLOSED" and svm_info["agg"] == "OPEN":
                    if snap.ear_avg is not None and snap.ear_avg >= 0.75 * snap.ear_threshold:
                        diag[f"ear_borderline_svm_open|GT={gt_lbl}"] += 1
                    else:
                        diag[f"ear_deep_svm_open|GT={gt_lbl}"] += 1

            # Track canonical L1+ alert episodes aligned with DriverTemporalAnalyzer._in_alert_episode
            # (prevents 1-frame UNKNOWN/RECOVERING flickers from double-counting a single episode)
            if snap.alert_level >= 1:
                if ep_start is None:
                    ep_start = ts
                ep_last_alert = ts
            elif ep_start is not None and not analyzer._in_alert_episode:
                alert_intervals.append(TimeInterval(ep_start, ep_last_alert if ep_last_alert is not None else ts, "alert_l1+"))
                ep_start = None
                ep_last_alert = None

        if ep_start is not None:
            alert_intervals.append(TimeInterval(ep_start, ep_last_alert if ep_last_alert is not None else last_ts, "alert_l1+"))

        eval_dur_min = max((last_ts - cal_end_ts) / 60.0, 1e-6)
        gt_p = [TimeInterval(p[0], p[1], p[2]) for p in vid["gt_prolonged"] if p[1] >= cal_end_ts + 0.5]
        mp = match_prolonged_alerts(gt_p, alert_intervals, tolerance_sec=0.50)
        fm = compute_strict_frame_metrics(gt_v, pr_v)

        sid = str(vid["session_id"])
        subj = str(vid["subject_id"])
        gkey = "glasses" if vid["glasses"] else "no_glasses"

        all_gt.extend(gt_v)
        all_pred.extend(pr_v)
        subj_gt[subj].extend(gt_v)
        subj_pred[subj].extend(pr_v)
        subj_prolonged_tp[subj] += mp["matched_tp"]
        subj_prolonged_gt[subj] += mp["gt_events"]
        subj_fa[subj] += mp["unmatched_false_alerts"]
        subj_dur[subj] += eval_dur_min

        glasses_gt[gkey].extend(gt_v)
        glasses_pred[gkey].extend(pr_v)
        glasses_p_tp[gkey] += mp["matched_tp"]
        glasses_p_gt[gkey] += mp["gt_events"]
        glasses_fa[gkey] += mp["unmatched_false_alerts"]
        glasses_dur[gkey] += eval_dur_min

        if vid["category"] == "Yawning":
            yawn_videos_total += 1
            if yawn_l1_hit:
                yawn_videos_with_l1 += 1

        all_det_delays.extend(mp["detection_delays"])
        all_rec_delays.extend(mp["recovery_delays"])
        total_p_gt += mp["gt_events"]
        total_p_tp += mp["matched_tp"]
        total_p_missed += mp["missed_events"]
        total_fa += mp["unmatched_false_alerts"]
        total_dur_min += eval_dur_min

        per_video.append({
            "session_id": sid,
            "subject_id": subj,
            "glasses": vid["glasses"],
            "category": vid["category"],
            "cal_ok": cal_ok,
            "cal_thr": round(analyzer.ear_threshold, 4),
            "valid_coverage": fm["valid_coverage"],
            "macro_f1_cov": fm["macro_f1_on_covered"],
            "macro_f1_pen": fm["macro_f1_penalizing_unknown"],
            "closed_rec_incl_unk": fm["closed_recall_including_unknown"],
            "open_fpr_cov": fm["open_fpr_on_covered"],
            "prolonged_gt": mp["gt_events"],
            "prolonged_tp": mp["matched_tp"],
            "prolonged_missed": mp["missed_events"],
            "unmatched_fa": mp["unmatched_false_alerts"],
        })

    agg_fm = compute_strict_frame_metrics(all_gt, all_pred)
    per_subject = []
    for subj in sorted(subj_gt.keys()):
        sfm = compute_strict_frame_metrics(subj_gt[subj], subj_pred[subj])
        per_subject.append({
            "subject_id": subj,
            "valid_coverage": sfm["valid_coverage"],
            "macro_f1_cov": sfm["macro_f1_on_covered"],
            "macro_f1_pen": sfm["macro_f1_penalizing_unknown"],
            "closed_rec_incl_unk": sfm["closed_recall_including_unknown"],
            "open_fpr_cov": sfm["open_fpr_on_covered"],
            "prolonged_gt": subj_prolonged_gt[subj],
            "prolonged_tp": subj_prolonged_tp[subj],
            "prolonged_recall": round(subj_prolonged_tp[subj] / subj_prolonged_gt[subj], 4) if subj_prolonged_gt[subj] else None,
            "unmatched_fa": subj_fa[subj],
            "fa_per_min": round(subj_fa[subj] / max(subj_dur[subj], 1e-6), 4),
        })

    per_glasses = {}
    for gkey in ("glasses", "no_glasses"):
        gfm = compute_strict_frame_metrics(glasses_gt[gkey], glasses_pred[gkey])
        per_glasses[gkey] = {
            "frame_metrics": gfm,
            "prolonged_gt": glasses_p_gt[gkey],
            "prolonged_tp": glasses_p_tp[gkey],
            "prolonged_recall": round(glasses_p_tp[gkey] / glasses_p_gt[gkey], 4) if glasses_p_gt[gkey] else None,
            "unmatched_fa": glasses_fa[gkey],
            "fa_per_min": round(glasses_fa[gkey] / max(glasses_dur[gkey], 1e-6), 4),
        }

    return {
        "method": method_name,
        "active_mode": active_mode,
        "fusion_config": fusion_config.to_dict() if fusion_config is not None else None,
        "eval_duration_minutes": round(total_dur_min, 2),
        "frame_metrics": agg_fm,
        "prolonged_closure_events": {
            "gt_events": total_p_gt,
            "matched_tp": total_p_tp,
            "missed_events": total_p_missed,
            "recall": round(total_p_tp / total_p_gt, 4) if total_p_gt else None,
            "unmatched_false_alarms": total_fa,
            "false_alarms_per_minute": round(total_fa / max(total_dur_min, 1e-6), 4),
            "detection_delay_median_sec": round(float(np.median(all_det_delays)), 3) if all_det_delays else None,
            "detection_delay_p90_sec": round(float(np.percentile(all_det_delays, 90)), 3) if all_det_delays else None,
            "recovery_delay_median_sec": round(float(np.median(all_rec_delays)), 3) if all_rec_delays else None,
            "recovery_delay_p90_sec": round(float(np.percentile(all_rec_delays, 90)), 3) if all_rec_delays else None,
        },
        "yawning_context": {
            "yawn_frames_total": yawn_frames_total,
            "pred_closed_rate_during_yawn": round(yawn_pred_closed / yawn_frames_total, 4) if yawn_frames_total else 0.0,
            "pred_unknown_rate_during_yawn": round(yawn_pred_unknown / yawn_frames_total, 4) if yawn_frames_total else 0.0,
            "alert_l1_frames_during_yawn": yawn_alert_frames,
            "yawning_videos_triggering_l1": f"{yawn_videos_with_l1}/{yawn_videos_total}",
        },
        "glasses_breakdown": per_glasses,
        "diagnostic_disagreement_slices": dict(diag.most_common()),
        "fusion_reason_counts": dict(reason_counts.most_common()) if reason_counts else {},
        "per_subject": per_subject,
        "per_video": per_video,
    }


def evaluate_simuletic_synthetic(
    sim_root: Path,
    *,
    svm_clf: RealTimeSVMEyeClassifier,
    roi_cfg: EyeROIConfig,
    cfg: BaselineConfig,
) -> dict[str, Any]:
    """Evaluate EAR A3, SVM R0, and Hybrid H3a on synthetic Simuletic DMS sequences (separate modality)."""
    seqs = parse_simuletic_sequences(sim_root)
    # Extract features once using static IMAGE mode or sequential VIDEO mode per sequence
    extracted: dict[str, list[dict[str, Any]]] = {}
    for seq_name, recs in seqs.items():
        seq_rows = []
        with MediaPipeFaceLandmarker(cfg) as landmarker:
            prev_ms = -1
            for rec in recs:
                frame = cv2.imread(str(rec.image_path))
                if frame is None:
                    continue
                ts_ms = int(round(rec.timestamp_sec * 1000.0))
                if ts_ms <= prev_ms:
                    ts_ms = prev_ms + 1
                prev_ms = ts_ms
                h, w = frame.shape[:2]
                face_obs = landmarker.detect_video_frame(frame, ts_ms)
                ear_l = ear_r = None
                svm_d = {"agg": "UNKNOWN", "m": None, "rsn": "NO_FACE", "qL": "NONE", "qR": "NONE"}
                if face_obs.has_face and face_obs.landmarks is not None:
                    lm = face_obs.landmarks
                    ear_l = eye_aspect_ratio(lm, LEFT_EYE_IDX, w, h)
                    ear_r = eye_aspect_ratio(lm, RIGHT_EYE_IDX, w, h)
                    dual = extract_dual_eye_rois(frame, lm, config=roi_cfg)
                    sout = svm_clf.predict_from_rois(dual)
                    svm_d = {
                        "agg": sout.aggregate_label,
                        "m": round(sout.aggregate_margin, 4) if sout.aggregate_margin is not None else None,
                        "rsn": sout.aggregation_reason,
                        "qL": sout.left.quality_status,
                        "qR": sout.right.quality_status,
                    }
                seq_rows.append({
                    "ts": rec.timestamp_sec,
                    "gt": rec.gt_eye_state,
                    "raw_gt": rec.raw_eye_state,
                    "face": bool(face_obs.has_face),
                    "eL": ear_l,
                    "eR": ear_r,
                    "svm": svm_d,
                })
        extracted[seq_name] = seq_rows

    methods = [
        ("EAR_A3", "ear", None),
        ("SVM_R0", "svm", None),
        ("HYBRID_H3a", "hybrid", HybridFusionConfig()),
    ]
    results = []
    for mname, amode, fcfg in methods:
        all_gt: list[str] = []
        all_pred: list[str] = []
        drowsy_pred_dist = Counter()
        per_seq = []
        for seq_name, srows in extracted.items():
            fus = HybridEyeStateFusion(fcfg) if fcfg is not None else None
            # Note: Simuletic sequences start already closed/drowsy (e.g. full_sleep3), so use default EAR thr=0.23
            an = DriverTemporalAnalyzer(cfg, ear_threshold=cfg.ear_threshold_default, hybrid_fusion=fus)
            gt_s, pr_s = [], []
            max_lvl = 0
            for r in srows:
                snap = an.update(
                    FrameMetricsInput(
                        timestamp_sec=r["ts"],
                        has_face=r["face"],
                        ear_left=r["eL"],
                        ear_right=r["eR"],
                        active_mode=amode,
                        external_eye_state=r["svm"]["agg"] if amode == "svm" else None,
                        svm_agg_label=r["svm"]["agg"],
                        svm_agg_margin=r["svm"]["m"],
                        svm_agg_reason=r["svm"]["rsn"],
                    )
                )
                gt_s.append(r["gt"])
                pr_s.append(snap.eye_state)
                max_lvl = max(max_lvl, snap.alert_level)
                if r["raw_gt"] == "Drowsy/Microsleep":
                    drowsy_pred_dist[snap.eye_state] += 1
            all_gt.extend(gt_s)
            all_pred.extend(pr_s)
            sfm = compute_strict_frame_metrics(gt_s, pr_s)
            per_seq.append({
                "sequence": seq_name,
                "frames": len(srows),
                "max_alert_level": max_lvl,
                "macro_f1_cov": sfm["macro_f1_on_covered"],
                "macro_f1_pen": sfm["macro_f1_penalizing_unknown"],
                "closed_rec_incl_unk": sfm["closed_recall_including_unknown"],
                "open_fpr_cov": sfm["open_fpr_on_covered"],
            })
        results.append({
            "method": mname,
            "frame_metrics": compute_strict_frame_metrics(all_gt, all_pred),
            "drowsy_microsleep_ambiguous_pred_dist": dict(drowsy_pred_dist),
            "per_sequence": per_seq,
        })
    return {
        "modality": "RGB_SYNTHETIC",
        "note": "Supplementary synthetic sample (168 frames, 6 sequences, dt~0.209s, default EAR thr=0.23). Never replaces real-human data.",
        "results": results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run DMS-HYBRID-02 supplementary robustness evaluation.")
    parser.add_argument("--ext-root", default="data/external_rgb")
    parser.add_argument("--cache-dir", default="data/external_rgb/cache_fl3d")
    parser.add_argument("--out", default="artifacts/evaluation/supplementary_robustness_dev.json")
    args = parser.parse_args()

    split_check = verify_nitymed_subject_disjoint_split()
    if not split_check["disjoint_ok"]:
        raise RuntimeError(f"NITYMED subject overlap detected: {split_check}")

    ext_root = Path(args.ext_root)
    cache_dir = Path(args.cache_dir)
    cfg = BaselineConfig(enable_audio=False)
    roi_cfg = EyeROIConfig(padding_scale=cfg.roi_padding_scale, enable_roll_alignment=cfg.roi_enable_roll_alignment)
    svm_clf = RealTimeSVMEyeClassifier(svm_config=SVMEyeClassifierConfig(), roi_config=roi_cfg)
    print(f"Loaded frozen SVM once: sha256={svm_clf.model_sha256}")

    dev_specs = [s for s in NITYMED_FL3D_REGISTRY if s.split == "dev"]
    print(f"Extracting/loading {len(dev_specs)} NITYMED+FL3D DEV videos (11 subjects)...")
    cached_dev = [
        extract_or_load_nitymed_video(
            s, ext_root=ext_root, cache_dir=cache_dir, svm_clf=svm_clf, roi_cfg=roi_cfg, cfg=cfg
        )
        for s in dev_specs
    ]

    nitymed_results = [
        evaluate_method_on_nitymed(cached_dev, method_name="EAR_A3", active_mode="ear"),
        evaluate_method_on_nitymed(cached_dev, method_name="SVM_R0", active_mode="svm"),
        evaluate_method_on_nitymed(
            cached_dev,
            method_name="HYBRID_H3a_frozen_7d8afb1",
            active_mode="hybrid",
            fusion_config=HybridFusionConfig(
                policy="borderline_margin_aware",
                deep_ear_ratio=0.75,
                svm_open_veto_margin=0.25,
            ),
        ),
    ]

    sim_report = evaluate_simuletic_synthetic(
        ext_root / "simuletic_dms", svm_clf=svm_clf, roi_cfg=roi_cfg, cfg=cfg
    )

    report = {
        "evaluated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "reference_commit": "7d8afb1",
        "frozen_svm_sha256": svm_clf.model_sha256,
        "locked_eyeblink8_test_touched": False,
        "nitymed_heldout_test_touched": False,
        "nitymed_split_verification": split_check,
        "unknown_penalized_metric_formula": (
            "UNKNOWN on GT=CLOSED counts as FN_closed; UNKNOWN on GT=OPEN counts as FN_open. "
            "Macro F1 (penalizing UNKNOWN) = 0.5 * (F1_closed_pen + F1_open_pen)."
        ),
        "nitymed_fl3d_dev_real_night_rgb": nitymed_results,
        "simuletic_synthetic_rgb": sim_report,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== NITYMED+FL3D DEV (11 subjects, 25 real-car night RGB videos) ===")
    hdr = f"{'Method':26s} | {'Cov':6s} | {'F1_Cov':6s} | {'F1_Pen':6s} | {'C_Rec+U':7s} | {'O_FPR':6s} | {'P_Rec':6s} | {'Miss':4s} | {'DetD':5s} | {'RecD':5s} | {'FA/m':5s}"
    print(hdr)
    print("-" * len(hdr))
    for m in nitymed_results:
        fm = m["frame_metrics"]
        pe = m["prolonged_closure_events"]
        print(
            f"{m['method']:26s} | "
            f"{fm['valid_coverage']*100:5.2f}% | "
            f"{fm['macro_f1_on_covered']:6.4f} | "
            f"{fm['macro_f1_penalizing_unknown']:6.4f} | "
            f"{fm['closed_recall_including_unknown']*100:6.2f}% | "
            f"{fm['open_fpr_on_covered']*100:5.2f}% | "
            f"{(pe['recall'] or 0)*100:5.1f}% | "
            f"{pe['missed_events']:4d} | "
            f"{(pe['detection_delay_median_sec'] or 0):5.2f} | "
            f"{(pe['recovery_delay_median_sec'] or 0):5.2f} | "
            f"{pe['false_alarms_per_minute']:5.2f}"
        )

    print("\n=== SIMULETIC SYNTHETIC RGB (6 sequences, 168 frames — supplementary only) ===")
    for m in sim_report["results"]:
        fm = m["frame_metrics"]
        print(
            f"  {m['method']:12s} | Cov={fm['valid_coverage']*100:5.1f}% | F1_cov={fm['macro_f1_on_covered']:.4f} | "
            f"F1_pen={fm['macro_f1_penalizing_unknown']:.4f} | C_Rec+U={fm['closed_recall_including_unknown']*100:5.1f}% | "
            f"O_FPR={fm['open_fpr_on_covered']*100:5.1f}% | drowsy_dist={m['drowsy_microsleep_ambiguous_pred_dist']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
