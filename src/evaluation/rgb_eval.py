"""Offline RGB Evaluation Harness: Method A (EAR) vs Method B (Frozen HOG+SVM) (DMS-ML-04).

Evaluates both independent methods on the EXACT SAME recorded RGB video frames, timestamps,
and ground-truth annotation JSON using canonical project modules (zero duplicated logic):
- Method A: MediaPipe EAR + DriverTemporalAnalyzer
- Method B: MediaPipe Eye ROI + Frozen HOG+LinearSVC (SHA-256 verified) + DriverTemporalAnalyzer

Scientific & Leakage Rules (DMS-ML-04 Sections 5, 9, 11):
- NEVER drops UNKNOWN predictions when computing coverage or inflated accuracy.
- NEVER treats SVM raw decision margin as probability.
- NEVER tunes on RGB test split or locked MRL IR test set.
- Explicitly defines interval-based event matching (IoU / temporal overlap) for blinks and
  prolonged eye-closure episodes, computing Precision, Recall, Count Error, False Alarms/min,
  Detection Delay, and Recovery Delay.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np

from src.calibration import BaselineCalibrator
from src.config import BaselineConfig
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
from src.video_source import VideoSource, is_black_frame


VALID_GT_STATES = ("OPEN", "CLOSED", "UNKNOWN")
VALID_SPLITS = ("dev", "test")

# Single canonical context taxonomy shared by rgb_annotator, rgb_eval, template, and protocol
CANONICAL_CONTEXT_LABELS: dict[str, str] = {
    "mild_squint": "Híp mắt nhẹ",
    "strong_squint": "Híp mắt mạnh",
    "yawn": "Ngáp",
    "head_pose": "Góc đầu (ngửa/cúi/nghiêng/quay)",
    "distance_or_lighting": "Khoảng cách / Ánh sáng",
    "glasses": "Đeo kính",
}

BLINK_MATCH_TOLERANCE_SEC = 0.15
PROLONGED_MATCH_TOLERANCE_SEC = 0.35


@dataclass(frozen=True)
class TimeInterval:
    """Annotated or predicted time interval [start_sec, end_sec] with optional label/context."""

    start_sec: float
    end_sec: float
    label: str
    context: str = ""


def load_rgb_annotation(path: str | Path) -> dict[str, Any]:
    """Load and validate an RGB evaluation annotation JSON file."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"RGB annotation file not found: {p}")
    data = json.loads(p.read_text(encoding="utf-8"))
    for req in ("session_id", "split", "video_path", "eye_state_segments"):
        if req not in data:
            raise ValueError(f"Missing required field '{req}' in RGB annotation {p}")
    if data["split"] not in VALID_SPLITS:
        raise ValueError(f"Annotation split must be in {VALID_SPLITS}, got {data['split']!r}")
    for seg in data.get("eye_state_segments", []):
        if seg.get("state") not in VALID_GT_STATES:
            raise ValueError(f"Invalid eye_state segment label: {seg.get('state')!r}")
        if float(seg["end_sec"]) < float(seg["start_sec"]):
            raise ValueError(f"Segment end_sec < start_sec: {seg}")
    return data


def resolve_gt_state_at(timestamp_sec: float, segments: list[dict[str, Any]]) -> str:
    """Resolve ground-truth eye state ('OPEN'|'CLOSED'|'UNKNOWN') at timestamp_sec."""
    for seg in segments:
        if float(seg["start_sec"]) <= timestamp_sec <= float(seg["end_sec"]):
            return str(seg["state"])
    return "UNKNOWN"


def resolve_contexts_at(timestamp_sec: float, context_segments: list[dict[str, Any]]) -> list[str]:
    """Return active context tags (e.g. 'squint', 'yawn_open', 'head_pitch_up') at timestamp_sec."""
    tags: list[str] = []
    for seg in context_segments:
        if float(seg["start_sec"]) <= timestamp_sec <= float(seg["end_sec"]):
            tag = str(seg.get("context", "")).strip()
            if tag and tag not in tags:
                tags.append(tag)
    return tags


def compute_frame_classification_metrics(
    gt_labels: list[str],
    pred_labels: list[str],
) -> dict[str, Any]:
    """Compute Section 11 eye-state metrics preserving UNKNOWN rate & valid coverage honestly.

    Positive class = CLOSED (consistent with DMS-ML-02/03).
    - total_gt_open_closed: frames where GT is OPEN or CLOSED.
    - valid_coverage: fraction of GT OPEN/CLOSED frames where prediction is OPEN or CLOSED (not UNKNOWN).
    - unknown_rate: fraction of GT OPEN/CLOSED frames predicted as UNKNOWN.
    - Confusion matrix & Precision/Recall/F1/Macro F1 are computed on covered frames AND
      overall_accuracy_penalizing_unknown treats UNKNOWN on GT OPEN/CLOSED as incorrect so
      UNKNOWN can NEVER be silently dropped to beautify results.
    """
    if len(gt_labels) != len(pred_labels):
        raise ValueError("gt_labels and pred_labels must have equal length.")

    total_frames = len(gt_labels)
    tp = fp = tn = fn = 0
    pred_unknown_on_known_gt = 0
    gt_unknown_frames = 0

    for gt, pr in zip(gt_labels, pred_labels):
        if gt not in ("OPEN", "CLOSED"):
            gt_unknown_frames += 1
            continue
        if pr not in ("OPEN", "CLOSED"):
            pred_unknown_on_known_gt += 1
            continue
        if gt == "CLOSED" and pr == "CLOSED":
            tp += 1
        elif gt == "OPEN" and pr == "CLOSED":
            fp += 1
        elif gt == "OPEN" and pr == "OPEN":
            tn += 1
        elif gt == "CLOSED" and pr == "OPEN":
            fn += 1

    gt_known = tp + fp + tn + fn + pred_unknown_on_known_gt
    covered = tp + fp + tn + fn
    valid_coverage = (covered / gt_known) if gt_known > 0 else 0.0
    unknown_rate = (pred_unknown_on_known_gt / gt_known) if gt_known > 0 else 0.0

    def _safe_div(num: float, den: float) -> float | None:
        return round(num / den, 4) if den > 0 else None

    closed_prec = _safe_div(tp, tp + fp)
    closed_rec = _safe_div(tp, tp + fn)
    closed_f1 = (
        _safe_div(2 * tp, 2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else None
    )
    open_prec = _safe_div(tn, tn + fn)
    open_rec = _safe_div(tn, tn + fp)
    open_f1 = (
        _safe_div(2 * tn, 2 * tn + fp + fn) if (2 * tn + fp + fn) > 0 else None
    )
    macro_f1 = (
        round(0.5 * (closed_f1 + open_f1), 4)
        if (closed_f1 is not None and open_f1 is not None)
        else None
    )
    covered_acc = _safe_div(tp + tn, covered)
    overall_acc_penalizing_unknown = _safe_div(tp + tn, gt_known)
    closed_fnr = _safe_div(fn, tp + fn)
    open_fpr = _safe_div(fp, tn + fp)

    return {
        "total_frames": total_frames,
        "gt_known_frames": gt_known,
        "gt_unknown_frames": gt_unknown_frames,
        "covered_frames": covered,
        "pred_unknown_on_known_gt": pred_unknown_on_known_gt,
        "valid_coverage": round(valid_coverage, 4),
        "unknown_rate": round(unknown_rate, 4),
        "accuracy_on_covered": covered_acc,
        "accuracy_penalizing_unknown": overall_acc_penalizing_unknown,
        "closed_precision": closed_prec,
        "closed_recall": closed_rec,
        "closed_f1": closed_f1,
        "open_precision": open_prec,
        "open_recall": open_rec,
        "open_f1": open_f1,
        "macro_f1_on_covered": macro_f1,
        "closed_fnr": closed_fnr,
        "open_fpr": open_fpr,
        "confusion_matrix": {
            "TP_closed_as_closed": tp,
            "FP_open_as_closed": fp,
            "TN_open_as_open": tn,
            "FN_closed_as_open": fn,
            "UNKNOWN_on_known_gt": pred_unknown_on_known_gt,
        },
    }


def match_events(
    gt_events: list[TimeInterval],
    pred_events: list[TimeInterval],
    *,
    tolerance_sec: float = 0.35,
    duration_minutes: float = 1.0,
) -> dict[str, Any]:
    """Greedy 1-to-1 temporal overlap matching between annotated and predicted events.

    Matching rule (explicit & deterministic):
    - A predicted event matches an annotated event if their intervals overlap when each side
      is expanded by `tolerance_sec` (i.e., pred.start <= gt.end + tol and pred.end >= gt.start - tol).
    - Matched pairs maximize temporal overlap (tie-broken by smallest start-time delta).
    - Detection delay = pred.start_sec - gt.start_sec (for matched events).
    - Recovery delay = pred.end_sec - gt.end_sec (for matched events).
    """
    candidates: list[tuple[float, float, float, int, int]] = []
    for gi, g in enumerate(gt_events):
        g_mid = 0.5 * (g.start_sec + g.end_sec)
        for pi, p in enumerate(pred_events):
            if p.start_sec <= g.end_sec + tolerance_sec and p.end_sec >= g.start_sec - tolerance_sec:
                overlap = max(0.0, min(g.end_sec, p.end_sec) - max(g.start_sec, p.start_sec))
                p_mid = 0.5 * (p.start_sec + p.end_sec)
                mid_diff = abs(p_mid - g_mid)
                start_diff = abs(p.start_sec - g.start_sec)
                candidates.append((-overlap, mid_diff, start_diff, gi, pi))

    candidates.sort()
    matched_g: set[int] = set()
    matched_p: set[int] = set()
    det_delays: list[float] = []
    rec_delays: list[float] = []

    for _, _, _, gi, pi in candidates:
        if gi in matched_g or pi in matched_p:
            continue
        matched_g.add(gi)
        matched_p.add(pi)
        det_delays.append(round(pred_events[pi].start_sec - gt_events[gi].start_sec, 4))
        rec_delays.append(round(pred_events[pi].end_sec - gt_events[gi].end_sec, 4))

    tp = len(matched_g)
    missed = len(gt_events) - tp
    false_alarms = len(pred_events) - tp
    prec = round(tp / len(pred_events), 4) if pred_events else (1.0 if not gt_events else 0.0)
    rec = round(tp / len(gt_events), 4) if gt_events else None
    fa_per_min = round(false_alarms / max(duration_minutes, 1e-6), 4)

    return {
        "matching_rule": f"1-to-1 greedy max-overlap within +/-{tolerance_sec:.2f}s tolerance",
        "gt_count": len(gt_events),
        "pred_count": len(pred_events),
        "count_error": len(pred_events) - len(gt_events),
        "matched_tp": tp,
        "missed_events": missed,
        "false_alarms": false_alarms,
        "precision": prec,
        "recall": rec,
        "false_alarms_per_minute": fa_per_min,
        "detection_delay_sec_median": round(float(np.median(det_delays)), 4) if det_delays else None,
        "recovery_delay_sec_median": round(float(np.median(rec_delays)), 4) if rec_delays else None,
    }


def compute_ear_vs_svm_disagreement(
    ear_states: list[str],
    svm_states: list[str],
    svm_reasons: list[str],
) -> dict[str, int]:
    """Quantify Section 9 EAR vs SVM agreement/disagreement breakdown."""
    counts = {
        "both_open": 0,
        "both_closed": 0,
        "ear_closed_svm_open": 0,
        "ear_open_svm_closed": 0,
        "svm_unknown_or_invalid_roi": 0,
        "ear_unknown": 0,
        "svm_left_right_disagreement": 0,
    }
    for es, ss, sr in zip(ear_states, svm_states, svm_reasons):
        if sr in ("EYES_DISAGREE_CONFLICT", "EYES_DISAGREE_ASYMMETRY"):
            counts["svm_left_right_disagreement"] += 1
        if es == "UNKNOWN":
            counts["ear_unknown"] += 1
            continue
        if ss not in ("OPEN", "CLOSED"):
            counts["svm_unknown_or_invalid_roi"] += 1
            continue
        if es == "OPEN" and ss == "OPEN":
            counts["both_open"] += 1
        elif es == "CLOSED" and ss == "CLOSED":
            counts["both_closed"] += 1
        elif es == "CLOSED" and ss == "OPEN":
            counts["ear_closed_svm_open"] += 1
        elif es == "OPEN" and ss == "CLOSED":
            counts["ear_open_svm_closed"] += 1
    return counts


def evaluate_rgb_session(
    annotation_path: str | Path,
    *,
    config: BaselineConfig | None = None,
    roi_config: EyeROIConfig | None = None,
    run_calibration: bool = True,
) -> dict[str, Any]:
    """Run Method A (EAR) & Method B (Frozen HOG+SVM) on the exact same recorded RGB video."""
    ann = load_rgb_annotation(annotation_path)
    ann_dir = Path(annotation_path).resolve().parent
    vid_rel = Path(ann["video_path"])
    vid_path = vid_rel if vid_rel.is_absolute() else (ann_dir / vid_rel)
    if not vid_path.is_file():
        raise FileNotFoundError(f"Annotated RGB video file not found: {vid_path}")

    cfg = config if config is not None else BaselineConfig(enable_audio=False)
    cfg.validate()
    r_cfg = roi_config if roi_config is not None else EyeROIConfig(
        padding_scale=cfg.roi_padding_scale,
        enable_roll_alignment=cfg.roi_enable_roll_alignment,
        min_roi_size_px=cfg.roi_min_size_px,
        max_oob_ratio=cfg.roi_max_oob_ratio,
    )

    svm_clf = RealTimeSVMEyeClassifier(
        SVMEyeClassifierConfig(
            model_path=cfg.svm_model_path,
            metadata_path=cfg.svm_metadata_path,
            verify_sha256=cfg.svm_verify_sha256,
            batch_two_eyes=cfg.svm_batch_two_eyes,
            aggregation_policy=cfg.svm_aggregation_policy,
            single_eye_policy=cfg.svm_single_eye_policy,
            conflict_abs_margin=cfg.svm_conflict_abs_margin,
            extreme_asymmetry_gap=cfg.svm_extreme_asymmetry_gap,
        )
    )

    calibrator = (
        BaselineCalibrator(
            duration_sec=cfg.calibration_duration_sec,
            max_duration_sec=cfg.calibration_max_duration_sec,
            min_samples=cfg.calibration_min_samples,
            stable_frames_required=cfg.calibration_stable_frames,
            multiplier=cfg.ear_calibration_multiplier,
            default_threshold=cfg.ear_threshold_default,
        )
        if run_calibration
        else None
    )
    analyzer_ear = DriverTemporalAnalyzer(cfg)
    analyzer_svm = DriverTemporalAnalyzer(cfg)

    gt_states: list[str] = []
    ear_states: list[str] = []
    svm_states: list[str] = []
    svm_reasons: list[str] = []
    frame_contexts: list[list[str]] = []

    pred_blinks_ear: list[TimeInterval] = []
    pred_blinks_svm: list[TimeInterval] = []
    pred_prolonged_ear: list[TimeInterval] = []
    pred_prolonged_svm: list[TimeInterval] = []

    active_ep_ear_start: float | None = None
    active_ep_svm_start: float | None = None
    prev_obs_closed_ear = 0.0
    prev_obs_closed_svm = 0.0
    last_ts = 0.0
    t_eval0 = time.perf_counter()

    cal_profile_dict: dict[str, Any] | None = None
    cal_end_sec: float | None = None

    with VideoSource(str(vid_path)) as video, MediaPipeFaceLandmarker(cfg) as landmarker:
        while True:
            pkt = video.read()
            if pkt is None:
                break
            ts = pkt.timestamp_sec
            last_ts = ts
            frame = pkt.frame
            h, w = frame.shape[:2]
            black = is_black_frame(frame, cfg.black_frame_mean_thresh, cfg.black_frame_std_thresh)
            face_obs = landmarker.detect_video_frame(frame, pkt.timestamp_ms)

            ear_l = ear_r = mar = None
            head_pose = None
            svm_agg = "UNKNOWN"
            svm_reason = "NO_FACE"
            if face_obs.has_face and face_obs.landmarks is not None and not black:
                lm = face_obs.landmarks
                ear_l = eye_aspect_ratio(lm, LEFT_EYE_IDX, w, h)
                ear_r = eye_aspect_ratio(lm, RIGHT_EYE_IDX, w, h)
                mar = mouth_aspect_ratio(lm, w, h)
                head_pose = head_pose_from_transform_matrix(face_obs.transform_matrix) or head_pose_angles(lm, w, h)
                dual_roi = extract_dual_eye_rois(frame, lm, config=r_cfg)
                svm_out = svm_clf.predict_from_rois(dual_roi)
                svm_agg = svm_out.aggregate_label
                svm_reason = svm_out.aggregation_reason

            if calibrator is not None and not calibrator.is_finished:
                prof = calibrator.add_sample(ts, ear_l, ear_r, head_pose=head_pose)
                if prof is not None:
                    analyzer_ear.set_calibration(
                        prof.ear_threshold,
                        (prof.neutral_pitch_deg, prof.neutral_yaw_deg, prof.neutral_roll_deg),
                    )
                    cal_end_sec = round(ts, 4)
                    cal_profile_dict = {
                        "calibrated": prof.calibrated,
                        "ear_base_avg": prof.ear_base_avg,
                        "ear_base_left": prof.ear_base_left,
                        "ear_base_right": prof.ear_base_right,
                        "ear_threshold": prof.ear_threshold,
                        "sample_count": prof.sample_count,
                        "timed_out": prof.timed_out,
                    }
                continue

            snap_a = analyzer_ear.update(
                FrameMetricsInput(
                    timestamp_sec=ts,
                    has_face=face_obs.has_face,
                    ear_left=ear_l,
                    ear_right=ear_r,
                    mar=mar,
                    pitch_deg=head_pose[0] if head_pose else None,
                    yaw_deg=head_pose[1] if head_pose else None,
                    roll_deg=head_pose[2] if head_pose else None,
                    is_black_frame=black,
                    active_mode="ear",
                )
            )
            snap_b = analyzer_svm.update(
                FrameMetricsInput(
                    timestamp_sec=ts,
                    has_face=face_obs.has_face,
                    ear_left=ear_l,
                    ear_right=ear_r,
                    mar=mar,
                    pitch_deg=head_pose[0] if head_pose else None,
                    yaw_deg=head_pose[1] if head_pose else None,
                    roll_deg=head_pose[2] if head_pose else None,
                    is_black_frame=black,
                    active_mode="svm",
                    external_eye_state=svm_agg,
                )
            )

            gt_states.append(resolve_gt_state_at(ts, ann.get("eye_state_segments", [])))
            ear_states.append(snap_a.eye_state)
            svm_states.append(snap_b.eye_state)
            svm_reasons.append(svm_reason)
            frame_contexts.append(resolve_contexts_at(ts, ann.get("context_segments", [])))

            if snap_a.event == "blink_detected":
                dur_a = max(0.025, prev_obs_closed_ear)
                pred_blinks_ear.append(TimeInterval(max(0.0, ts - dur_a), ts, "blink"))
            if snap_b.event == "blink_detected":
                dur_b = max(0.025, prev_obs_closed_svm)
                pred_blinks_svm.append(TimeInterval(max(0.0, ts - dur_b), ts, "blink"))
            prev_obs_closed_ear = snap_a.observed_closed_sec
            prev_obs_closed_svm = snap_b.observed_closed_sec

            if snap_a.alert_level >= 1 and active_ep_ear_start is None:
                active_ep_ear_start = ts
            elif snap_a.alert_level == 0 and active_ep_ear_start is not None:
                pred_prolonged_ear.append(TimeInterval(active_ep_ear_start, ts, "prolonged_closure"))
                active_ep_ear_start = None

            if snap_b.alert_level >= 1 and active_ep_svm_start is None:
                active_ep_svm_start = ts
            elif snap_b.alert_level == 0 and active_ep_svm_start is not None:
                pred_prolonged_svm.append(TimeInterval(active_ep_svm_start, ts, "prolonged_closure"))
                active_ep_svm_start = None

    if active_ep_ear_start is not None:
        pred_prolonged_ear.append(TimeInterval(active_ep_ear_start, last_ts, "prolonged_closure"))
    if active_ep_svm_start is not None:
        pred_prolonged_svm.append(TimeInterval(active_ep_svm_start, last_ts, "prolonged_closure"))

    gt_blinks = [
        TimeInterval(float(e["start_sec"]), float(e["end_sec"]), "blink")
        for e in ann.get("blink_events", [])
    ]
    gt_prolonged = [
        TimeInterval(float(e["start_sec"]), float(e["end_sec"]), "prolonged_closure")
        for e in ann.get("prolonged_closure_events", [])
    ]
    dur_min = max(last_ts / 60.0, 1e-6)

    # Context-stratified breakdown
    all_ctx = sorted({c for ctxs in frame_contexts for c in ctxs})
    context_breakdown: dict[str, Any] = {}
    for ctx in all_ctx:
        idxs = [i for i, ctxs in enumerate(frame_contexts) if ctx in ctxs]
        context_breakdown[ctx] = {
            "frames": len(idxs),
            "method_a_ear": compute_frame_classification_metrics(
                [gt_states[i] for i in idxs], [ear_states[i] for i in idxs]
            ),
            "method_b_svm": compute_frame_classification_metrics(
                [gt_states[i] for i in idxs], [svm_states[i] for i in idxs]
            ),
        }

    return {
        "evaluated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "session_id": ann["session_id"],
        "split": ann["split"],
        "subject_id": ann.get("subject_id", "unknown"),
        "annotation_confirmed_by_owner": bool(ann.get("annotation_confirmed_by_owner", False)),
        "reviewed_until_sec": ann.get("reviewed_until_sec"),
        "video_path": str(vid_path),
        "frozen_svm_sha256": svm_clf.model_sha256,
        "roi_config": r_cfg.to_dict(),
        "calibration_end_sec": cal_end_sec,
        "calibration_profile": cal_profile_dict,
        "duration_sec": round(last_ts, 3),
        "eval_wall_sec": round(time.perf_counter() - t_eval0, 3),
        "method_a_ear": {
            "frame_metrics": compute_frame_classification_metrics(gt_states, ear_states),
            "blink_events": match_events(
                gt_blinks, pred_blinks_ear, tolerance_sec=BLINK_MATCH_TOLERANCE_SEC, duration_minutes=dur_min
            ),
            "prolonged_closure_events": match_events(
                gt_prolonged, pred_prolonged_ear, tolerance_sec=PROLONGED_MATCH_TOLERANCE_SEC, duration_minutes=dur_min
            ),
        },
        "method_b_frozen_svm": {
            "frame_metrics": compute_frame_classification_metrics(gt_states, svm_states),
            "blink_events": match_events(
                gt_blinks, pred_blinks_svm, tolerance_sec=BLINK_MATCH_TOLERANCE_SEC, duration_minutes=dur_min
            ),
            "prolonged_closure_events": match_events(
                gt_prolonged, pred_prolonged_svm, tolerance_sec=PROLONGED_MATCH_TOLERANCE_SEC, duration_minutes=dur_min
            ),
        },
        "ear_vs_svm_disagreement": compute_ear_vs_svm_disagreement(ear_states, svm_states, svm_reasons),
        "context_breakdown": context_breakdown,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Offline RGB evaluation comparing EAR (Method A) vs Frozen HOG+SVM (Method B)."
    )
    parser.add_argument("--annotation", required=True, help="Path to RGB session annotation JSON")
    parser.add_argument("--out", default=None, help="Optional output JSON report path")
    parser.add_argument("--no-calibrate", action="store_true", help="Use default EAR threshold without calibration")
    parser.add_argument("--roi-padding", type=float, default=None, help="Override Eye ROI padding_scale (dev experiments only)")
    args = parser.parse_args(argv)

    cfg = BaselineConfig(enable_audio=False)
    if args.roi_padding is not None:
        cfg.roi_padding_scale = float(args.roi_padding)
    report = evaluate_rgb_session(
        args.annotation,
        config=cfg,
        run_calibration=not args.no_calibrate,
    )
    text = json.dumps(report, indent=2, ensure_ascii=False)
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(text, encoding="utf-8")
        print(f"[RGB Eval] Saved report -> {out_p}")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
