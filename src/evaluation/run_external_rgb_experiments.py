"""Phase C-F reproducible experiments on public External RGB DEV split (Eyeblink8 + Talking Face).

Scientific & Leakage Discipline (DMS-ML-04):
- Runs STRICTLY on DEV split (EB8_S1, EB8_S2, TF_S1) during baseline comparison & candidate selection.
- LOCKED TEST split (EB8_S3, EB8_S4) is NEVER read unless explicitly invoked after freeze.
- Reuses canonical MediaPipeFaceLandmarker, extract_dual_eye_rois, RealTimeSVMEyeClassifier
  (frozen SHA-256 verified), BaselineCalibrator, DriverTemporalAnalyzer, and rgb_eval metrics.
- Caches per-frame extracted features locally under gitignored data/external_rgb/cache/ so all
  calibration, hysteresis, blink, and ROI candidates are compared on the EXACT same frames.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import time
from typing import Any

import cv2
import numpy as np

from src.calibration import BaselineCalibrator
from src.config import BaselineConfig
from src.evaluation.external_rgb_adapter import (
    EXTERNAL_RGB_REGISTRY,
    ExternalRGBVideoSpec,
    parse_blinking_matters_tag,
    verify_subject_disjoint_split,
)
from src.evaluation.rgb_eval import (
    BLINK_MATCH_TOLERANCE_SEC,
    PROLONGED_MATCH_TOLERANCE_SEC,
    TimeInterval,
    compute_ear_vs_svm_disagreement,
    compute_frame_classification_metrics,
    match_events,
)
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


ROI_CANDIDATES: dict[str, EyeROIConfig] = {
    "R0_baseline_pad160": EyeROIConfig(padding_scale=1.60, enable_roll_alignment=True),
    "R1_pad135": EyeROIConfig(padding_scale=1.35, enable_roll_alignment=True),
    "R2_pad120": EyeROIConfig(padding_scale=1.20, enable_roll_alignment=True),
    "R3_pad135_noroll": EyeROIConfig(padding_scale=1.35, enable_roll_alignment=False),
}


def extract_or_load_video_features(
    spec: ExternalRGBVideoSpec,
    *,
    ext_root: Path,
    cache_dir: Path,
    svm_clf: RealTimeSVMEyeClassifier,
    cfg: BaselineConfig,
) -> dict[str, Any]:
    """Single-pass feature extraction per video with resumable JSON cache under data/external_rgb/cache."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{spec.session_id}_{svm_clf.model_sha256[:12]}_v1.json"
    if cache_path.is_file():
        return json.loads(cache_path.read_text(encoding="utf-8"))

    vid_path = ext_root / spec.rel_video_path
    tag_path = ext_root / spec.rel_tag_path
    txt_path = ext_root / spec.rel_txt_path

    gt = parse_blinking_matters_tag(tag_path, txt_path=txt_path)
    cap = cv2.VideoCapture(str(vid_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {vid_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    rows: list[dict[str, Any]] = []
    mp_ms_list: list[float] = []
    roi0_ms_list: list[float] = []
    svm0_ms_list: list[float] = []

    t0_wall = time.perf_counter()
    prev_ts_ms = -1
    fid = 0

    try:
        with MediaPipeFaceLandmarker(cfg) as landmarker:
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                ts_sec = gt.frame_timestamps_sec.get(fid, fid / max(fps, 1.0))
                ts_ms = int(round(ts_sec * 1000.0))
                if ts_ms <= prev_ts_ms:
                    ts_ms = prev_ts_ms + 1
                    ts_sec = ts_ms / 1000.0
                prev_ts_ms = ts_ms

                h, w = frame.shape[:2]
                t_mp0 = time.perf_counter()
                face_obs = landmarker.detect_video_frame(frame, ts_ms)
                mp_ms = (time.perf_counter() - t_mp0) * 1000.0
                if fid >= 5:
                    mp_ms_list.append(mp_ms)

                ear_l = ear_r = mar = None
                pitch = yaw = roll = None
                roi_preds: dict[str, dict[str, Any]] = {}

                if face_obs.has_face and face_obs.landmarks is not None:
                    lm = face_obs.landmarks
                    ear_l = eye_aspect_ratio(lm, LEFT_EYE_IDX, w, h)
                    ear_r = eye_aspect_ratio(lm, RIGHT_EYE_IDX, w, h)
                    mar = mouth_aspect_ratio(lm, w, h)
                    hp = head_pose_from_transform_matrix(face_obs.transform_matrix) or head_pose_angles(lm, w, h)
                    if hp is not None:
                        pitch, yaw, roll = round(hp[0], 2), round(hp[1], 2), round(hp[2], 2)

                    for rname, rcfg in ROI_CANDIDATES.items():
                        dual = extract_dual_eye_rois(frame, lm, config=rcfg)
                        sout = svm_clf.predict_from_rois(dual)
                        if rname == "R0_baseline_pad160" and fid >= 5:
                            roi0_ms_list.append(sout.roi_extract_ms)
                            svm0_ms_list.append(sout.total_inference_ms)
                        roi_preds[rname] = {
                            "agg": sout.aggregate_label,
                            "m": round(sout.aggregate_margin, 4) if sout.aggregate_margin is not None else None,
                            "rsn": sout.aggregation_reason,
                            "qL": sout.left.quality_status,
                            "qR": sout.right.quality_status,
                        }
                else:
                    for rname in ROI_CANDIDATES:
                        roi_preds[rname] = {"agg": "UNKNOWN", "m": None, "rsn": "NO_FACE", "qL": "NONE", "qR": "NONE"}

                rows.append({
                    "fid": fid,
                    "ts": round(ts_sec, 4),
                    "gt": gt.frame_eye_states.get(fid, "UNKNOWN"),
                    "face": bool(face_obs.has_face),
                    "eL": round(ear_l, 5) if ear_l is not None else None,
                    "eR": round(ear_r, 5) if ear_r is not None else None,
                    "mar": round(mar, 4) if mar is not None else None,
                    "p": pitch,
                    "y": yaw,
                    "r": roll,
                    "svm": roi_preds,
                })
                fid += 1
    finally:
        cap.release()

    payload = {
        "session_id": spec.session_id,
        "dataset": spec.dataset,
        "subject_id": spec.subject_id,
        "split": spec.split,
        "glasses": spec.glasses,
        "frozen_svm_sha256": svm_clf.model_sha256,
        "frames_decoded": fid,
        "extract_wall_sec": round(time.perf_counter() - t0_wall, 2),
        "stage_latency_ms": {
            "mediapipe_med": round(float(np.median(mp_ms_list)), 3) if mp_ms_list else None,
            "mediapipe_p95": round(float(np.percentile(mp_ms_list, 95)), 3) if mp_ms_list else None,
            "roi_r0_med": round(float(np.median(roi0_ms_list)), 3) if roi0_ms_list else None,
            "svm_r0_med": round(float(np.median(svm0_ms_list)), 3) if svm0_ms_list else None,
        },
        "gt_counts": gt.counts,
        "gt_blinks_all": [[b.start_sec, b.end_sec, b.label] for b in gt.blink_events_all],
        "gt_blinks_complete": [[b.start_sec, b.end_sec, b.label] for b in gt.blink_events_complete],
        "gt_prolonged": [[p.start_sec, p.end_sec, p.label] for p in gt.prolonged_closure_events],
        "rows": rows,
    }
    cache_path.write_text(json.dumps(payload), encoding="utf-8")
    return payload


def _robust_blink_filtered_median(values: list[float]) -> float:
    """Candidate robust open-eye baseline: true median after rejecting blink dips (<0.75 * raw median)."""
    arr = np.asarray(values, dtype=np.float64)
    raw_med = float(np.median(arr))
    non_blink = arr[arr >= 0.75 * raw_med]
    if non_blink.size < max(5, int(0.3 * arr.size)):
        return raw_med
    return float(np.median(non_blink))


def simulate_ear_candidate(
    cached_videos: list[dict[str, Any]],
    *,
    name: str,
    calibration_mode: str = "upper70",  # "upper70" | "robust_median" | "per_eye_relative"
    multiplier: float = 0.75,
    hysteresis: float = 0.02,
    blink_min_sec: float = 0.025,
) -> dict[str, Any]:
    """Run one EAR calibration/hysteresis/blink candidate across cached Dev videos."""
    all_gt: list[str] = []
    all_pred: list[str] = []
    total_dur_min = 0.0
    total_gt_comp = 0
    total_gt_all = 0
    total_pred_blinks = 0
    total_tp_comp = 0
    total_tp_all = 0
    total_false_alerts_l1 = 0
    sticky_closed_frames = 0  # GT=OPEN while pred=CLOSED & obs_closed >= 0.6s
    per_video: list[dict[str, Any]] = []

    for vid in cached_videos:
        cfg = BaselineConfig(
            enable_audio=False,
            ear_calibration_multiplier=multiplier,
            ear_hysteresis_margin=hysteresis,
            blink_min_duration_sec=blink_min_sec,
        )
        cal = BaselineCalibrator(
            duration_sec=cfg.calibration_duration_sec,
            max_duration_sec=cfg.calibration_max_duration_sec,
            min_samples=cfg.calibration_min_samples,
            stable_frames_required=cfg.calibration_stable_frames,
            multiplier=multiplier,
            default_threshold=cfg.ear_threshold_default,
        )
        analyzer = DriverTemporalAnalyzer(cfg)
        rows = vid["rows"]
        last_ts = rows[-1]["ts"] if rows else 0.0
        cal_end_ts = 0.0
        cal_base_l = cal_base_r = cal_base_avg = 0.0
        cal_thr = cfg.ear_threshold_default

        gt_v: list[str] = []
        pr_v: list[str] = []
        pred_blinks: list[TimeInterval] = []
        prev_obs = 0.0
        in_ep = False
        ep_count = 0
        sticky_v = 0

        for r in rows:
            ts = float(r["ts"])
            el, er = r["eL"], r["eR"]
            has_face = bool(r["face"])
            hp = (r["p"], r["y"], r["r"]) if (r["p"] is not None and r["y"] is not None and r["r"] is not None) else None

            if not cal.is_finished:
                prof = cal.add_sample(ts, el, er, head_pose=hp)
                if prof is not None:
                    cal_end_ts = ts
                    if prof.calibrated and calibration_mode in ("robust_median", "per_eye_relative"):
                        cal_base_l = _robust_blink_filtered_median(cal._ear_left_samples)
                        cal_base_r = _robust_blink_filtered_median(cal._ear_right_samples)
                        cal_base_avg = _robust_blink_filtered_median(cal._ear_avg_samples)
                        if calibration_mode == "per_eye_relative":
                            # Normalize each eye by its own baseline -> threshold is `multiplier` in ratio space (scaled to ~0.30 scale)
                            cal_thr = float(np.clip(0.30 * multiplier, 0.10, 0.40))
                        else:
                            cal_thr = float(np.clip(cal_base_avg * multiplier, 0.10, 0.40))
                    else:
                        cal_base_l, cal_base_r, cal_base_avg = prof.ear_base_left, prof.ear_base_right, prof.ear_base_avg
                        cal_thr = prof.ear_threshold
                    analyzer.set_calibration(cal_thr, (prof.neutral_pitch_deg, prof.neutral_yaw_deg, prof.neutral_roll_deg))
                continue

            if calibration_mode == "per_eye_relative" and cal_base_l > 0.05 and cal_base_r > 0.05 and el is not None and er is not None:
                in_el = 0.30 * (el / cal_base_l)
                in_er = 0.30 * (er / cal_base_r)
            else:
                in_el, in_er = el, er

            snap = analyzer.update(
                FrameMetricsInput(
                    timestamp_sec=ts,
                    has_face=has_face,
                    ear_left=in_el,
                    ear_right=in_er,
                    mar=r["mar"],
                    pitch_deg=r["p"],
                    yaw_deg=r["y"],
                    roll_deg=r["r"],
                    active_mode="ear",
                )
            )
            gt_lbl = r["gt"]
            gt_v.append(gt_lbl)
            pr_v.append(snap.eye_state)
            if gt_lbl == "OPEN" and snap.eye_state == "CLOSED" and snap.observed_closed_sec >= 0.6:
                sticky_v += 1

            if snap.event == "blink_detected":
                dur = max(0.025, prev_obs)
                pred_blinks.append(TimeInterval(max(0.0, ts - dur), ts, "blink"))
            prev_obs = snap.observed_closed_sec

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

        all_gt.extend(gt_v)
        all_pred.extend(pr_v)
        total_dur_min += eval_dur_min
        total_gt_comp += len(gt_b_comp)
        total_gt_all += len(gt_b_all)
        total_pred_blinks += len(pred_blinks)
        total_tp_comp += mb_comp["matched_tp"]
        total_tp_all += mb_all["matched_tp"]
        total_false_alerts_l1 += ep_count
        sticky_closed_frames += sticky_v

        per_video.append({
            "session_id": vid["session_id"],
            "cal_base_avg": round(cal_base_avg, 4),
            "cal_thr": round(cal_thr, 4),
            "closed_recall": fm["closed_recall"],
            "open_fpr": fm["open_fpr"],
            "macro_f1": fm["macro_f1_on_covered"],
            "blink_comp_recall": mb_comp["recall"],
            "blink_all_precision": mb_all["precision"],
            "pred_blinks": len(pred_blinks),
            "gt_blinks_all": len(gt_b_all),
            "false_l1_episodes": ep_count,
            "sticky_closed_frames": sticky_v,
        })

    agg_fm = compute_frame_classification_metrics(all_gt, all_pred)
    blink_prec_all = round(total_tp_all / total_pred_blinks, 4) if total_pred_blinks else 0.0
    blink_rec_comp = round(total_tp_comp / total_gt_comp, 4) if total_gt_comp else 0.0
    blink_rec_all = round(total_tp_all / total_gt_all, 4) if total_gt_all else 0.0
    blink_f1_all = round(2 * blink_prec_all * blink_rec_all / (blink_prec_all + blink_rec_all), 4) if (blink_prec_all + blink_rec_all) > 0 else 0.0

    return {
        "candidate": name,
        "params": {
            "calibration_mode": calibration_mode,
            "multiplier": multiplier,
            "hysteresis": hysteresis,
            "blink_min_sec": blink_min_sec,
        },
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
        "false_l1_episodes_total": total_false_alerts_l1,
        "false_alarms_per_minute": round(total_false_alerts_l1 / max(total_dur_min, 1e-6), 4),
        "sticky_closed_frames_ge_0p6s": sticky_closed_frames,
        "eval_duration_minutes": round(total_dur_min, 2),
        "per_video": per_video,
    }


def simulate_svm_roi_candidate(
    cached_videos: list[dict[str, Any]],
    *,
    roi_name: str,
    blink_min_sec: float = 0.025,
) -> dict[str, Any]:
    """Run Method B (Frozen HOG+LinearSVC + temporal) for one ROI candidate across cached Dev videos."""
    all_gt: list[str] = []
    all_pred: list[str] = []
    all_ear_base: list[str] = []
    all_svm_reasons: list[str] = []
    total_dur_min = 0.0
    total_gt_comp = total_gt_all = total_pred_blinks = total_tp_comp = total_tp_all = total_false_l1 = 0
    per_video: list[dict[str, Any]] = []

    for vid in cached_videos:
        cfg = BaselineConfig(enable_audio=False, blink_min_duration_sec=blink_min_sec)
        analyzer_svm = DriverTemporalAnalyzer(cfg)
        # Also run baseline EAR to compute exact frame-aligned disagreement on R0
        cal_ear = BaselineCalibrator(
            duration_sec=cfg.calibration_duration_sec,
            max_duration_sec=cfg.calibration_max_duration_sec,
            min_samples=cfg.calibration_min_samples,
            stable_frames_required=cfg.calibration_stable_frames,
            multiplier=cfg.ear_calibration_multiplier,
            default_threshold=cfg.ear_threshold_default,
        )
        analyzer_ear = DriverTemporalAnalyzer(cfg)

        rows = vid["rows"]
        last_ts = rows[-1]["ts"] if rows else 0.0
        cal_end_ts = 0.0
        gt_v: list[str] = []
        pr_v: list[str] = []
        pred_blinks: list[TimeInterval] = []
        prev_obs = 0.0
        in_ep = False
        ep_count = 0

        for r in rows:
            ts = float(r["ts"])
            if not cal_ear.is_finished:
                prof = cal_ear.add_sample(ts, r["eL"], r["eR"])
                if prof is not None:
                    cal_end_ts = ts
                    analyzer_ear.set_calibration(prof.ear_threshold)
                continue

            svm_info = r["svm"][roi_name]
            snap_s = analyzer_svm.update(
                FrameMetricsInput(
                    timestamp_sec=ts,
                    has_face=bool(r["face"]),
                    ear_left=r["eL"],
                    ear_right=r["eR"],
                    active_mode="svm",
                    external_eye_state=svm_info["agg"],
                )
            )
            snap_e = analyzer_ear.update(
                FrameMetricsInput(
                    timestamp_sec=ts,
                    has_face=bool(r["face"]),
                    ear_left=r["eL"],
                    ear_right=r["eR"],
                    active_mode="ear",
                )
            )

            gt_v.append(r["gt"])
            pr_v.append(snap_s.eye_state)
            all_ear_base.append(snap_e.eye_state)
            all_svm_reasons.append(svm_info["rsn"])

            if snap_s.event == "blink_detected":
                dur = max(0.025, prev_obs)
                pred_blinks.append(TimeInterval(max(0.0, ts - dur), ts, "blink"))
            prev_obs = snap_s.observed_closed_sec
            if snap_s.alert_level >= 1 and not in_ep:
                in_ep = True
                ep_count += 1
            elif snap_s.alert_level == 0:
                in_ep = False

        eval_dur_min = max((last_ts - cal_end_ts) / 60.0, 1e-6)
        gt_b_comp = [TimeInterval(b[0], b[1], b[2]) for b in vid["gt_blinks_complete"] if b[0] >= cal_end_ts]
        gt_b_all = [TimeInterval(b[0], b[1], b[2]) for b in vid["gt_blinks_all"] if b[0] >= cal_end_ts]
        mb_comp = match_events(gt_b_comp, pred_blinks, tolerance_sec=BLINK_MATCH_TOLERANCE_SEC, duration_minutes=eval_dur_min)
        mb_all = match_events(gt_b_all, pred_blinks, tolerance_sec=BLINK_MATCH_TOLERANCE_SEC, duration_minutes=eval_dur_min)
        fm = compute_frame_classification_metrics(gt_v, pr_v)

        all_gt.extend(gt_v)
        all_pred.extend(pr_v)
        total_dur_min += eval_dur_min
        total_gt_comp += len(gt_b_comp)
        total_gt_all += len(gt_b_all)
        total_pred_blinks += len(pred_blinks)
        total_tp_comp += mb_comp["matched_tp"]
        total_tp_all += mb_all["matched_tp"]
        total_false_l1 += ep_count

        per_video.append({
            "session_id": vid["session_id"],
            "valid_coverage": fm["valid_coverage"],
            "unknown_rate": fm["unknown_rate"],
            "closed_recall": fm["closed_recall"],
            "open_fpr": fm["open_fpr"],
            "macro_f1": fm["macro_f1_on_covered"],
            "blink_comp_recall": mb_comp["recall"],
            "false_l1_episodes": ep_count,
        })

    agg_fm = compute_frame_classification_metrics(all_gt, all_pred)
    blink_prec_all = round(total_tp_all / total_pred_blinks, 4) if total_pred_blinks else 0.0
    blink_rec_comp = round(total_tp_comp / total_gt_comp, 4) if total_gt_comp else 0.0
    blink_rec_all = round(total_tp_all / total_gt_all, 4) if total_gt_all else 0.0
    blink_f1_all = round(2 * blink_prec_all * blink_rec_all / (blink_prec_all + blink_rec_all), 4) if (blink_prec_all + blink_rec_all) > 0 else 0.0

    return {
        "roi_candidate": roi_name,
        "roi_config": ROI_CANDIDATES[roi_name].to_dict(),
        "frame_metrics": agg_fm,
        "blink_summary": {
            "gt_complete": total_gt_comp,
            "gt_all": total_gt_all,
            "pred_blinks": total_pred_blinks,
            "complete_blink_recall": blink_rec_comp,
            "all_blink_recall": blink_rec_all,
            "all_blink_precision": blink_prec_all,
            "all_blink_f1": blink_f1_all,
        },
        "false_l1_episodes_total": total_false_l1,
        "false_alarms_per_minute": round(total_false_l1 / max(total_dur_min, 1e-6), 4),
        "disagreement_vs_baseline_ear": compute_ear_vs_svm_disagreement(all_ear_base, all_pred, all_svm_reasons),
        "per_video": per_video,
    }


def run_dev_experiments(
    *,
    ext_root: str | Path = "data/external_rgb",
    out_path: str | Path = "artifacts/evaluation/external_rgb_dev_experiments.json",
    only_sessions: list[str] | None = None,
) -> dict[str, Any]:
    """Run Phase C-F Dev baseline & candidate experiments (NEVER touches Locked Test)."""
    root = Path(ext_root)
    cache_dir = root / "cache"
    cfg = BaselineConfig(enable_audio=False)
    svm_clf = RealTimeSVMEyeClassifier(
        SVMEyeClassifierConfig(
            model_path=cfg.svm_model_path,
            metadata_path=cfg.svm_metadata_path,
            verify_sha256=True,
        )
    )

    dev_specs = [s for s in EXTERNAL_RGB_REGISTRY if s.split == "dev"]
    if only_sessions:
        dev_specs = [s for s in dev_specs if s.session_id in set(only_sessions)]

    cached_videos: list[dict[str, Any]] = []
    for sp in dev_specs:
        print(f"[Dev Extract/Load] {sp.session_id} ({sp.dataset}, {sp.subject_id})...", flush=True)
        cached_videos.append(
            extract_or_load_video_features(sp, ext_root=root, cache_dir=cache_dir, svm_clf=svm_clf, cfg=cfg)
        )

    ear_candidates = [
        simulate_ear_candidate(cached_videos, name="A0_baseline_upper70_m75_h020_b25", calibration_mode="upper70", multiplier=0.75, hysteresis=0.02, blink_min_sec=0.025),
        simulate_ear_candidate(cached_videos, name="A0b_ablation_blink50ms", calibration_mode="upper70", multiplier=0.75, hysteresis=0.02, blink_min_sec=0.050),
        simulate_ear_candidate(cached_videos, name="A1_robust_median_m75_h020", calibration_mode="robust_median", multiplier=0.75, hysteresis=0.02, blink_min_sec=0.025),
        simulate_ear_candidate(cached_videos, name="A2_robust_median_m75_h015", calibration_mode="robust_median", multiplier=0.75, hysteresis=0.015, blink_min_sec=0.025),
        simulate_ear_candidate(cached_videos, name="A3_robust_median_m70_h015", calibration_mode="robust_median", multiplier=0.70, hysteresis=0.015, blink_min_sec=0.025),
        simulate_ear_candidate(cached_videos, name="A4_per_eye_rel_m72_h015", calibration_mode="per_eye_relative", multiplier=0.72, hysteresis=0.015, blink_min_sec=0.025),
    ]

    svm_candidates = [
        simulate_svm_roi_candidate(cached_videos, roi_name=rname)
        for rname in ROI_CANDIDATES
    ]

    report = {
        "evaluated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "split_used": "dev_only",
        "split_verification": verify_subject_disjoint_split(),
        "frozen_svm_sha256": svm_clf.model_sha256,
        "coverage_limitations": {
            "covered": [
                "Continuous RGB eye state (OPEN vs CLOSED vs explicit UNKNOWN)",
                "Short/normal/incomplete blinks (283 blinks in Dev across 3 subjects)",
                "Natural talking, facial mimics, indoor lighting, 25 FPS & 30 FPS streams",
                "False alarm rate per minute & Sticky CLOSED measurement",
            ],
            "not_covered_by_external_rgb": [
                "Prolonged eye closure >= 1.2s (L1/L2/L3 drowsiness recall; max C duration in Eyeblink8+TalkingFace is 0.80s)",
                "Explicit ground-truth labels for yawn, squint, or head-pose distraction",
                "Glasses in Dev (glasses video eb8_s4_vid11_glasses is held out in Locked Test)",
            ],
        },
        "video_extraction_latency": {
            v["session_id"]: v["stage_latency_ms"] for v in cached_videos
        },
        "method_a_ear_candidates": ear_candidates,
        "method_b_svm_roi_candidates": svm_candidates,
    }

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Phase C-F External RGB Dev experiments.")
    parser.add_argument("--ext-root", default="data/external_rgb")
    parser.add_argument("--out", default="artifacts/evaluation/external_rgb_dev_experiments.json")
    parser.add_argument("--sessions", nargs="*", default=None)
    args = parser.parse_args(argv)

    rep = run_dev_experiments(ext_root=args.ext_root, out_path=args.out, only_sessions=args.sessions)
    print("\n=== METHOD A (EAR) CANDIDATES ON EXTERNAL RGB DEV ===")
    for c in rep["method_a_ear_candidates"]:
        fm = c["frame_metrics"]
        bs = c["blink_summary"]
        print(
            f"  {c['candidate']:32s} | MacroF1={fm['macro_f1_on_covered']} | "
            f"C_Rec={fm['closed_recall']} O_FPR={fm['open_fpr']} | "
            f"BlinkF1={bs['all_blink_f1']} (CompRec={bs['complete_blink_recall']} Prec={bs['all_blink_precision']}) | "
            f"FA_L1={c['false_l1_episodes_total']} ({c['false_alarms_per_minute']}/min) | Sticky={c['sticky_closed_frames_ge_0p6s']}"
        )
    print("\n=== METHOD B (FROZEN HOG+SVM) ROI CANDIDATES ON EXTERNAL RGB DEV ===")
    for c in rep["method_b_svm_roi_candidates"]:
        fm = c["frame_metrics"]
        bs = c["blink_summary"]
        print(
            f"  {c['roi_candidate']:24s} | Cov={fm['valid_coverage']} UNK={fm['unknown_rate']} | "
            f"MacroF1={fm['macro_f1_on_covered']} | C_Rec={fm['closed_recall']} O_FPR={fm['open_fpr']} | "
            f"BlinkF1={bs['all_blink_f1']} | FA_L1={c['false_l1_episodes_total']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
