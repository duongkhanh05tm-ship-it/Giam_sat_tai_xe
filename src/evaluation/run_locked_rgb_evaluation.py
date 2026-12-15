"""DMS-EVAL-01 — Final Eye Recognition Locked RGB Evaluation (One-Shot, Zero Tuning).

Evaluates the frozen eye-recognition pipeline (configs/eye_recognition_freeze.json) on
two strictly subject-disjoint, previously untouched Locked RGB Test sets:
  1. Eyeblink8 Locked Test: EB8_S3, EB8_S4 (4 videos, 29,627 annotated rows, 186 blinks).
  2. NITYMED + FL3D Held-out Test: 8 unseen subjects (19 videos, 70 prolonged >=1.2s events).

Methods evaluated identically using ONLY canonical runtime components (single owner):
  - EAR_C1        : BaselineCalibrator (C1) + EAR hysteresis + DriverTemporalAnalyzer
  - SVM_R0        : EyeROI (R0 pad=1.6) + shared HOG preprocessing + Frozen Linear SVM
  - Hybrid_H3a_C1 : BaselineCalibrator (C1) + EyeROI (R0) + Frozen SVM + HybridEyeStateFusion (H3a)

Scientific & Leakage Rules:
  - Preflight freeze gate verifies all frozen parameters, model SHA-256, and subject splits
    BEFORE running any inference, and re-verifies checksums AFTER evaluation.
  - NEVER tunes thresholds or drops difficult/calibration-overlap events on Locked Test.
  - NEVER combines RGB daytime (Eyeblink8), RGB night (NITYMED+FL3D), and IR (MRL) into one metric.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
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
from src.evaluation.rgb_eval import BLINK_MATCH_TOLERANCE_SEC, TimeInterval, match_events
from src.evaluation.supplementary_rgb_adapter import (
    NITYMED_FL3D_REGISTRY,
    SupplementaryVideoSpec,
    parse_fl3d_video_annotations,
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


FROZEN_FILES_TO_CHECK: tuple[str, ...] = (
    "configs/eye_recognition_freeze.json",
    "configs/baseline_config.json",
    "models/eye_state_svm.joblib",
    "models/eye_state_svm.metadata.json",
    "models/face_landmarker.task",
    "src/eye_roi.py",
    "src/eye_preprocessing.py",
    "src/calibration.py",
    "src/eye_fusion.py",
    "src/temporal_detector.py",
    "src/svm_eye_classifier.py",
    "src/pipeline.py",
)


def compute_file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_frozen_checksums(repo_root: Path = Path(".")) -> dict[str, str]:
    out: dict[str, str] = {}
    for rel in FROZEN_FILES_TO_CHECK:
        p = repo_root / rel
        if not p.is_file():
            raise FileNotFoundError(f"Missing frozen component file: {p}")
        out[rel] = compute_file_sha256(p)
    return out


def verify_freeze_integrity(
    freeze_path: Path = Path("configs/eye_recognition_freeze.json"),
    config_path: Path = Path("configs/baseline_config.json"),
    repo_root: Path = Path("."),
) -> dict[str, Any]:
    """Strict preflight verification gate before unlocking Locked RGB Tests."""
    freeze = json.loads((repo_root / freeze_path).read_text(encoding="utf-8"))
    cfg = BaselineConfig.load(repo_root / config_path)
    cal = BaselineCalibrator(
        duration_sec=cfg.calibration_duration_sec,
        min_samples=cfg.calibration_min_samples,
        multiplier=cfg.ear_calibration_multiplier,
        default_threshold=cfg.ear_threshold_default,
        max_duration_sec=cfg.calibration_max_duration_sec,
        stable_frames_required=cfg.calibration_stable_frames,
    )
    roi_cfg = EyeROIConfig(
        padding_scale=cfg.roi_padding_scale,
        enable_roll_alignment=cfg.roi_enable_roll_alignment,
        min_roi_size_px=cfg.roi_min_size_px,
        max_oob_ratio=cfg.roi_max_oob_ratio,
    )
    svm_cfg = SVMEyeClassifierConfig(
        model_path=str(repo_root / cfg.svm_model_path),
        metadata_path=str(repo_root / cfg.svm_metadata_path),
        verify_sha256=cfg.svm_verify_sha256,
        batch_two_eyes=cfg.svm_batch_two_eyes,
        aggregation_policy=cfg.svm_aggregation_policy,
        single_eye_policy=cfg.svm_single_eye_policy,
        conflict_abs_margin=cfg.svm_conflict_abs_margin,
        extreme_asymmetry_gap=cfg.svm_extreme_asymmetry_gap,
    )
    svm_clf = RealTimeSVMEyeClassifier(svm_config=svm_cfg, roi_config=roi_cfg)
    fus_cfg = HybridFusionConfig(
        policy=cfg.hybrid_policy,
        deep_ear_ratio=cfg.hybrid_deep_ear_ratio,
        svm_open_veto_margin=cfg.hybrid_svm_open_veto_margin,
    )

    eb_split = verify_subject_disjoint_split()
    nit_split = verify_nitymed_subject_disjoint_split()
    checksums = collect_frozen_checksums(repo_root)

    checks = {
        "svm_sha256_match": (
            svm_clf.model_sha256 == freeze["frozen_svm"]["model_sha256"]
            and svm_clf.model_sha256
            == "db0c26d84066fb596d2fc1bd28a849b31c27937d29279ab20f3a3650d5b136b5"
        ),
        "svm_aggregation_match": (
            svm_cfg.aggregation_policy == freeze["frozen_svm"]["aggregation_policy"]
            and svm_cfg.single_eye_policy == freeze["frozen_svm"]["single_eye_policy"]
            and svm_cfg.conflict_abs_margin == freeze["frozen_svm"]["conflict_abs_margin"]
            and svm_cfg.extreme_asymmetry_gap == freeze["frozen_svm"]["extreme_asymmetry_gap"]
        ),
        "eye_roi_match": (
            roi_cfg.padding_scale == freeze["eye_roi"]["padding_scale"]
            and roi_cfg.enable_roll_alignment == freeze["eye_roi"]["enable_roll_alignment"]
            and roi_cfg.min_roi_size_px == freeze["eye_roi"]["min_roi_size_px"]
            and roi_cfg.max_oob_ratio == freeze["eye_roi"]["max_oob_ratio"]
        ),
        "calibration_c1_match": (
            cal.ear_min_sample == freeze["ear_calibration"]["ear_min_sample"]
            and cal.ear_max_sample == freeze["ear_calibration"]["ear_max_sample"]
            and cal.max_eye_asym_abs == freeze["ear_calibration"]["max_eye_asym_abs"]
            and cal.min_eye_asym_ratio == freeze["ear_calibration"]["min_eye_asym_ratio"]
            and cal.max_abs_pitch_deg == freeze["ear_calibration"]["max_abs_pitch_deg"]
            and cal.max_abs_yaw_deg == freeze["ear_calibration"]["max_abs_yaw_deg"]
            and cal.max_abs_roll_deg == freeze["ear_calibration"]["max_abs_roll_deg"]
            and cal.closure_ear_cutoff == freeze["ear_calibration"]["closure_ear_cutoff"]
            and cal.closure_reset_sec == freeze["ear_calibration"]["closure_reset_sec"]
            and cal.min_reliable_base_ear == freeze["ear_calibration"]["min_reliable_base_ear"]
            and cal.max_reliable_iqr == freeze["ear_calibration"]["max_reliable_iqr"]
            and cal.min_valid_ratio_in_window == freeze["ear_calibration"]["min_valid_ratio_in_window"]
            and cfg.ear_calibration_multiplier == freeze["ear_calibration"]["ear_calibration_multiplier"]
            and cfg.ear_hysteresis_margin == freeze["ear_calibration"]["ear_hysteresis_margin"]
            and cfg.ear_threshold_default == freeze["ear_calibration"]["ear_threshold_default"]
        ),
        "hybrid_h3a_match": (
            fus_cfg.policy == freeze["hybrid_fusion"]["policy"]
            and fus_cfg.deep_ear_ratio == freeze["hybrid_fusion"]["deep_ear_ratio"]
            and fus_cfg.svm_open_veto_margin == freeze["hybrid_fusion"]["svm_open_veto_margin"]
            and cfg.hybrid_use_ear_blink == freeze["hybrid_fusion"]["hybrid_use_ear_blink"]
        ),
        "temporal_match": (
            cfg.blink_min_duration_sec == freeze["temporal_detector"]["blink_min_duration_sec"]
            and cfg.blink_max_duration_sec == freeze["temporal_detector"]["blink_max_duration_sec"]
            and cfg.prolonged_closure_sec == freeze["temporal_detector"]["prolonged_closure_sec"]
            and cfg.drowsiness_warning_sec == freeze["temporal_detector"]["drowsiness_warning_sec"]
            and cfg.severe_drowsiness_sec == freeze["temporal_detector"]["severe_drowsiness_sec"]
            and cfg.recovery_open_sec == freeze["temporal_detector"]["recovery_open_sec"]
            and cfg.evidence_cap_sec == freeze["temporal_detector"]["evidence_cap_sec"]
            and cfg.evidence_decay_open_rate == freeze["temporal_detector"]["evidence_decay_open_rate"]
            and cfg.evidence_decay_lost_rate == freeze["temporal_detector"]["evidence_decay_lost_rate"]
            and cfg.tracking_lost_grace_sec == freeze["temporal_detector"]["tracking_lost_grace_sec"]
        ),
        "eyeblink8_subject_disjoint": (
            eb_split["disjoint_ok"]
            and eb_split["test_subjects"] == freeze["subject_splits"]["eyeblink8_talking_face_rgb_daytime"]["locked_test_subjects"]
        ),
        "nitymed_subject_disjoint": (
            nit_split["disjoint_ok"]
            and nit_split["test_subjects"] == freeze["subject_splits"]["nitymed_fl3d_rgb_night_real_car"]["heldout_test_subjects"]
        ),
        "mediapipe_model_exists": (repo_root / cfg.model_path).is_file(),
    }

    if not all(checks.values()):
        failed = [k for k, v in checks.items() if not v]
        raise RuntimeError(f"PREFLIGHT FREEZE VERIFICATION FAILED: {failed}")

    return {
        "all_passed": True,
        "checks": checks,
        "freeze_version": freeze["freeze_version"],
        "svm_model_id": svm_clf.model_id,
        "svm_model_sha256": svm_clf.model_sha256,
        "checksums": checksums,
    }


def compute_comprehensive_frame_metrics(gt_labels: list[str], pred_labels: list[str]) -> dict[str, Any]:
    """Compute complete binary + UNKNOWN-penalized frame metrics (Accuracy, P, R, F1, FPR, CM)."""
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

    acc_cov = (tp + tn) / covered if covered > 0 else 0.0
    acc_pen = (tp + tn) / gt_known if gt_known > 0 else 0.0

    c_prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    c_rec_cov = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    c_f1_cov = _f1(c_prec, c_rec_cov)

    o_prec = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    o_rec_cov = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    o_f1_cov = _f1(o_prec, o_rec_cov)

    macro_f1_cov = 0.5 * (c_f1_cov + o_f1_cov)

    c_rec_pen = tp / (tp + fn + unk_on_closed) if (tp + fn + unk_on_closed) > 0 else 0.0
    o_rec_pen = tn / (tn + fp + unk_on_open) if (tn + fp + unk_on_open) > 0 else 0.0
    c_f1_pen = _f1(c_prec, c_rec_pen)
    o_f1_pen = _f1(o_prec, o_rec_pen)
    macro_f1_pen = 0.5 * (c_f1_pen + o_f1_pen)

    open_fpr_cov = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    open_fpr_all = fp / (fp + tn + unk_on_open) if (fp + tn + unk_on_open) > 0 else 0.0

    return {
        "gt_known_frames": gt_known,
        "gt_unknown_frames": gt_unk,
        "covered_frames": covered,
        "valid_coverage": round(covered / gt_known, 4) if gt_known else 0.0,
        "unknown_rate": round(unk_total / gt_known, 4) if gt_known else 0.0,
        "accuracy_on_covered": round(acc_cov, 4),
        "accuracy_penalizing_unknown": round(acc_pen, 4),
        "closed_precision": round(c_prec, 4),
        "closed_recall_on_covered": round(c_rec_cov, 4),
        "closed_recall_including_unknown": round(c_rec_pen, 4),
        "closed_f1_on_covered": round(c_f1_cov, 4),
        "closed_f1_penalizing_unknown": round(c_f1_pen, 4),
        "open_precision": round(o_prec, 4),
        "open_recall_on_covered": round(o_rec_cov, 4),
        "open_recall_including_unknown": round(o_rec_pen, 4),
        "macro_f1_on_covered": round(macro_f1_cov, 4),
        "macro_f1_penalizing_unknown": round(macro_f1_pen, 4),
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


@dataclass(frozen=True)
class AlertEpisodeRecord:
    interval: TimeInterval
    max_level: int
    l1_ts: float | None
    l2_ts: float | None
    l3_ts: float | None
    ctx_open: int
    ctx_closed: int
    ctx_yawn: int
    ctx_unk: int


def match_prolonged_episodes_with_tiers(
    gt_events: list[TimeInterval],
    pred_episodes: list[AlertEpisodeRecord],
    *,
    tolerance_sec: float = 0.50,
    cal_end_sec: float = 0.0,
) -> dict[str, Any]:
    """1-to-1 greedy overlap matching with L1 (>=1.2s), L2 (>=2.0s), L3 (>=4.0s) breakdown."""
    candidates: list[tuple[float, int, int]] = []
    for gi, g in enumerate(gt_events):
        for pi, ep in enumerate(pred_episodes):
            p = ep.interval
            ov = min(g.end_sec, p.end_sec) - max(g.start_sec, p.start_sec)
            if ov > 0.0:
                candidates.append((ov, gi, pi))
            else:
                gap = max(g.start_sec - p.end_sec, p.start_sec - g.end_sec)
                if gap <= tolerance_sec:
                    candidates.append((-gap, gi, pi))

    candidates.sort(key=lambda x: x[0], reverse=True)
    used_g: dict[int, int] = {}
    used_p: set[int] = set()
    det_delays: list[float] = []
    rec_delays: list[float] = []

    for _, gi, pi in candidates:
        if gi in used_g or pi in used_p:
            continue
        used_g[gi] = pi
        used_p.add(pi)
        g = gt_events[gi]
        p = pred_episodes[pi].interval
        det_delays.append(round(p.start_sec - g.start_sec, 4))
        rec_delays.append(round(max(0.0, p.end_sec - g.end_sec), 4))

    l1_gt = l1_tp = l2_gt = l2_tp = l3_gt = l3_tp = 0
    missed_details: list[dict[str, Any]] = []
    for gi, g in enumerate(gt_events):
        dur = round(g.end_sec - g.start_sec, 4)
        ep = pred_episodes[used_g[gi]] if gi in used_g else None
        if dur >= 1.2:
            l1_gt += 1
            if ep is not None and ep.max_level >= 1:
                l1_tp += 1
        if dur >= 2.0:
            l2_gt += 1
            if ep is not None and ep.max_level >= 2:
                l2_tp += 1
        if dur >= 4.0:
            l3_gt += 1
            if ep is not None and ep.max_level >= 3:
                l3_tp += 1
        if ep is None:
            missed_details.append({
                "gt_start_sec": g.start_sec,
                "gt_end_sec": g.end_sec,
                "duration_sec": dur,
                "overlapped_calibration": g.start_sec < cal_end_sec,
            })

    fa_open = fa_yawn = fa_unk = 0
    unmatched_details: list[dict[str, Any]] = []
    for pi, ep in enumerate(pred_episodes):
        if pi in used_p:
            continue
        if ep.ctx_yawn > 0 and ep.ctx_yawn >= ep.ctx_open:
            kind = "yawning_context"
            fa_yawn += 1
        elif ep.ctx_open > 0:
            kind = "confirmed_open_fa"
            fa_open += 1
        else:
            kind = "unlabeled_unknown"
            fa_unk += 1
        unmatched_details.append({
            "start_sec": ep.interval.start_sec,
            "end_sec": ep.interval.end_sec,
            "max_level": ep.max_level,
            "category": kind,
            "ctx_open": ep.ctx_open,
            "ctx_yawn": ep.ctx_yawn,
            "ctx_unk": ep.ctx_unk,
        })

    tp = len(used_g)
    missed = len(gt_events) - tp
    return {
        "gt_events": len(gt_events),
        "pred_episodes": len(pred_episodes),
        "matched_tp": tp,
        "missed_events": missed,
        "recall": round(tp / len(gt_events), 4) if gt_events else None,
        "l1_gt": l1_gt,
        "l1_tp": l1_tp,
        "l2_gt": l2_gt,
        "l2_tp": l2_tp,
        "l3_gt": l3_gt,
        "l3_tp": l3_tp,
        "confirmed_open_fa": fa_open,
        "yawning_context_alerts": fa_yawn,
        "unlabeled_unknown_alerts": fa_unk,
        "total_unmatched_alerts": fa_open + fa_yawn + fa_unk,
        "detection_delays": det_delays,
        "recovery_delays": rec_delays,
        "missed_details": missed_details,
        "unmatched_details": unmatched_details,
    }


def extract_or_load_eyeblink8_video(
    spec: ExternalRGBVideoSpec,
    *,
    ext_root: Path,
    cache_dir: Path,
    svm_clf: RealTimeSVMEyeClassifier,
    roi_cfg: EyeROIConfig,
    cfg: BaselineConfig,
) -> dict[str, Any]:
    """Single-pass canonical feature extraction for one Eyeblink8 Locked Test video."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{spec.session_id}_{svm_clf.model_sha256[:12]}_locked_v1.json"
    if cache_path.is_file():
        return json.loads(cache_path.read_text(encoding="utf-8"))

    vid_path = ext_root / spec.rel_video_path
    tag_path = ext_root / spec.rel_tag_path
    txt_path = ext_root / spec.rel_txt_path

    cap = cv2.VideoCapture(str(vid_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open Eyeblink8 video: {vid_path}")
    fps_header = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    gt = parse_blinking_matters_tag(tag_path, txt_path=txt_path, fallback_fps=fps_header)

    rows: list[dict[str, Any]] = []
    fid = 0
    t0 = time.perf_counter()
    try:
        with MediaPipeFaceLandmarker(cfg) as landmarker:
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                ts_sec = gt.frame_timestamps_sec.get(fid, fid / max(fps_header, 1.0))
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
                    "ts": round(float(ts_sec), 4),
                    "gt": gt.frame_eye_states.get(fid, "UNKNOWN"),
                    "face": bool(face_obs.has_face),
                    "eL": round(float(ear_l), 5) if ear_l is not None else None,
                    "eR": round(float(ear_r), 5) if ear_r is not None else None,
                    "mar": round(float(mar), 5) if mar is not None else None,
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
        "dataset": spec.dataset,
        "subject_id": spec.subject_id,
        "split": spec.split,
        "glasses": spec.glasses,
        "frame_count": len(rows),
        "tag_rows": gt.counts["tag_rows"],
        "extract_wall_sec": round(time.perf_counter() - t0, 2),
        "gt_blinks_all": [(b.start_sec, b.end_sec, b.label) for b in gt.blink_events_all],
        "gt_blinks_complete": [(b.start_sec, b.end_sec, b.label) for b in gt.blink_events_complete],
        "gt_blinks_incomplete": [(b.start_sec, b.end_sec, b.label) for b in gt.blink_events_incomplete],
        "rows": rows,
    }
    cache_path.write_text(json.dumps(payload), encoding="utf-8")
    return payload


def extract_or_load_nitymed_video(
    spec: SupplementaryVideoSpec,
    *,
    ext_root: Path,
    cache_dir: Path,
    svm_clf: RealTimeSVMEyeClassifier,
    roi_cfg: EyeROIConfig,
    cfg: BaselineConfig,
) -> dict[str, Any]:
    """Single-pass canonical feature extraction for one NITYMED+FL3D Held-out Test video."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{spec.session_id}_{svm_clf.model_sha256[:12]}_locked_v1.json"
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
    t0 = time.perf_counter()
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
                    "eL": round(float(ear_l), 5) if ear_l is not None else None,
                    "eR": round(float(ear_r), 5) if ear_r is not None else None,
                    "mar": round(float(mar), 5) if mar is not None else None,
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
        "dataset": spec.dataset,
        "modality": spec.modality,
        "subject_id": spec.subject_id,
        "split": spec.split,
        "glasses": spec.glasses,
        "category": spec.category,
        "fps": round(fps, 3),
        "frame_count": len(rows),
        "extract_wall_sec": round(time.perf_counter() - t0, 2),
        "gt_prolonged": [(e.start_sec, e.end_sec, e.label) for e in gt.prolonged_closure_events],
        "gt_yawning": [(e.start_sec, e.end_sec, e.label) for e in gt.yawning_events],
        "rows": rows,
    }
    cache_path.write_text(json.dumps(payload), encoding="utf-8")
    return payload


def _make_canonical_analyzer(cfg: BaselineConfig, mode: str) -> DriverTemporalAnalyzer:
    fus = (
        HybridEyeStateFusion(
            HybridFusionConfig(
                policy=cfg.hybrid_policy,
                deep_ear_ratio=cfg.hybrid_deep_ear_ratio,
                svm_open_veto_margin=cfg.hybrid_svm_open_veto_margin,
            )
        )
        if mode == "hybrid"
        else None
    )
    return DriverTemporalAnalyzer(cfg, hybrid_fusion=fus, hybrid_use_ear_blink=cfg.hybrid_use_ear_blink)


def _make_canonical_calibrator(cfg: BaselineConfig) -> BaselineCalibrator:
    return BaselineCalibrator(
        duration_sec=cfg.calibration_duration_sec,
        min_samples=cfg.calibration_min_samples,
        multiplier=cfg.ear_calibration_multiplier,
        default_threshold=cfg.ear_threshold_default,
        max_duration_sec=cfg.calibration_max_duration_sec,
        stable_frames_required=cfg.calibration_stable_frames,
    )


def evaluate_method_on_eyeblink8(
    method_name: str,
    mode: str,
    use_calibration: bool,
    videos: list[dict[str, Any]],
    cfg: BaselineConfig,
) -> dict[str, Any]:
    """Evaluate one frozen method on Eyeblink8 Locked Test (EB8_S3, EB8_S4)."""
    all_gt: list[str] = []
    all_pr: list[str] = []
    cal_ok_gt: list[str] = []
    cal_ok_pr: list[str] = []
    cal_fb_gt: list[str] = []
    cal_fb_pr: list[str] = []

    subj_gt: dict[str, list[str]] = {}
    subj_pr: dict[str, list[str]] = {}
    subj_b_stats: dict[str, dict[str, int]] = {}
    subj_fa: dict[str, int] = {}
    subj_dur: dict[str, float] = {}

    cal_ok_count = 0
    cal_fb_count = 0
    cal_durs: list[float] = []
    avail_frames = 0
    total_frames = 0

    gt_b_all = gt_b_comp = gt_b_inc = pred_b_total = 0
    tp_b_all = tp_b_comp = tp_b_inc = 0
    fa_total = sticky_total = 0
    dur_min_total = 0.0
    per_video: list[dict[str, Any]] = []

    for vid in videos:
        cal = _make_canonical_calibrator(cfg) if use_calibration else None
        an = _make_canonical_analyzer(cfg, mode)
        rows = vid["rows"]
        t0 = float(rows[0]["ts"])
        last_ts = float(rows[-1]["ts"])
        cal_end = t0

        gt_v: list[str] = []
        pr_v: list[str] = []
        pred_blinks: list[TimeInterval] = []
        prev_obs = 0.0
        in_ep = False
        ep_count = 0
        sticky_v = 0

        for r in rows:
            total_frames += 1
            ts = float(r["ts"])
            sv = r["svm"]
            hp = (r["p"], r["y"], r["r"]) if (r["p"] is not None and r["y"] is not None and r["r"] is not None) else None

            if cal is not None and not cal.is_finished:
                prof = cal.add_sample(ts, r["eL"], r["eR"], hp)
                if prof is not None:
                    cal_end = ts
                    cal_durs.append(ts - t0)
                    if prof.calibrated:
                        cal_ok_count += 1
                    else:
                        cal_fb_count += 1
                    an.set_calibration(prof.ear_threshold, (prof.neutral_pitch_deg, prof.neutral_yaw_deg, prof.neutral_roll_deg))
                continue

            avail_frames += 1
            snap = an.update(
                FrameMetricsInput(
                    timestamp_sec=ts,
                    has_face=bool(r["face"]),
                    ear_left=r["eL"],
                    ear_right=r["eR"],
                    mar=r["mar"],
                    pitch_deg=r["p"],
                    yaw_deg=r["y"],
                    roll_deg=r["r"],
                    active_mode=mode,
                    external_eye_state=sv["agg"] if mode == "svm" else None,
                    svm_agg_label=sv["agg"],
                    svm_agg_margin=sv["m"],
                )
            )
            gt_v.append(r["gt"])
            pr_v.append(snap.eye_state)
            if r["gt"] == "OPEN" and snap.eye_state == "CLOSED" and snap.observed_closed_sec >= 0.6:
                sticky_v += 1
            if snap.event == "blink_detected":
                pred_blinks.append(TimeInterval(max(0.0, ts - max(0.025, prev_obs)), ts, "blink"))
            prev_obs = an._ear_observed_closed_sec if mode == "hybrid" else snap.observed_closed_sec
            if snap.alert_level >= 1 and not in_ep:
                in_ep = True
                ep_count += 1
            elif not an._in_alert_episode:
                in_ep = False

        if cal is not None and not cal.is_finished:
            prof = cal.finalize(timed_out=True)
            cal_end = last_ts
            cal_durs.append(last_ts - t0)
            cal_fb_count += 1

        cal_is_ok = True if cal is None else bool(cal.profile and cal.profile.calibrated)
        if cal is not None:
            if cal_is_ok:
                cal_ok_gt.extend(gt_v)
                cal_ok_pr.extend(pr_v)
            else:
                cal_fb_gt.extend(gt_v)
                cal_fb_pr.extend(pr_v)

        dur_m = max((last_ts - cal_end) / 60.0, 1e-6)
        # Fixed denominator: evaluate against ALL annotated blinks (blinks during calibration count as missed if missed)
        gt_ba = [TimeInterval(b[0], b[1], b[2]) for b in vid["gt_blinks_all"]]
        gt_bc = [TimeInterval(b[0], b[1], b[2]) for b in vid["gt_blinks_complete"]]
        gt_bi = [TimeInterval(b[0], b[1], b[2]) for b in vid["gt_blinks_incomplete"]]
        mb_a = match_events(gt_ba, pred_blinks, tolerance_sec=BLINK_MATCH_TOLERANCE_SEC, duration_minutes=dur_m)
        mb_c = match_events(gt_bc, pred_blinks, tolerance_sec=BLINK_MATCH_TOLERANCE_SEC, duration_minutes=dur_m)
        mb_i = match_events(gt_bi, pred_blinks, tolerance_sec=BLINK_MATCH_TOLERANCE_SEC, duration_minutes=dur_m)

        all_gt.extend(gt_v)
        all_pr.extend(pr_v)
        dur_min_total += dur_m
        gt_b_all += len(gt_ba)
        gt_b_comp += len(gt_bc)
        gt_b_inc += len(gt_bi)
        pred_b_total += len(pred_blinks)
        tp_b_all += mb_a["matched_tp"]
        tp_b_comp += mb_c["matched_tp"]
        tp_b_inc += mb_i["matched_tp"]
        fa_total += ep_count
        sticky_total += sticky_v

        sid = vid["subject_id"]
        subj_gt.setdefault(sid, []).extend(gt_v)
        subj_pr.setdefault(sid, []).extend(pr_v)
        sb = subj_b_stats.setdefault(sid, {"gt_all": 0, "gt_comp": 0, "pred": 0, "tp_all": 0, "tp_comp": 0})
        sb["gt_all"] += len(gt_ba)
        sb["gt_comp"] += len(gt_bc)
        sb["pred"] += len(pred_blinks)
        sb["tp_all"] += mb_a["matched_tp"]
        sb["tp_comp"] += mb_c["matched_tp"]
        subj_fa[sid] = subj_fa.get(sid, 0) + ep_count
        subj_dur[sid] = subj_dur.get(sid, 0.0) + dur_m

        vfm = compute_comprehensive_frame_metrics(gt_v, pr_v)
        per_video.append({
            "session_id": vid["session_id"],
            "subject_id": sid,
            "glasses": vid["glasses"],
            "cal_used": use_calibration,
            "cal_ok": cal_is_ok if use_calibration else None,
            "cal_dur_s": round(cal_end - t0, 2) if use_calibration else 0.0,
            "cal_base": cal.profile.ear_base_avg if (cal and cal.profile) else None,
            "cal_thr": cal.profile.ear_threshold if (cal and cal.profile) else None,
            "cal_failure_reason": cal.profile.failure_reason if (cal and cal.profile) else "",
            "frame_metrics": vfm,
            "blink_gt_all": len(gt_ba),
            "blink_gt_complete": len(gt_bc),
            "blink_pred": len(pred_blinks),
            "blink_tp_all": mb_a["matched_tp"],
            "blink_tp_complete": mb_c["matched_tp"],
            "blink_f1": round(
                (2.0 * mb_a["precision"] * (mb_a["recall"] or 0.0) / (mb_a["precision"] + (mb_a["recall"] or 0.0)))
                if (mb_a["precision"] + (mb_a["recall"] or 0.0)) > 0.0
                else 0.0,
                4,
            ),
            "false_l1_alerts": ep_count,
            "fa_per_min": round(ep_count / dur_m, 4),
            "sticky_closed_frames": sticky_v,
        })

    fm = compute_comprehensive_frame_metrics(all_gt, all_pr)
    bp = tp_b_all / pred_b_total if pred_b_total else 0.0
    br = tp_b_all / gt_b_all if gt_b_all else 0.0
    bf1 = (2.0 * bp * br / (bp + br)) if (bp + br) else 0.0

    per_subject: list[dict[str, Any]] = []
    for sid in sorted(subj_gt.keys()):
        sfm = compute_comprehensive_frame_metrics(subj_gt[sid], subj_pr[sid])
        sb = subj_b_stats[sid]
        s_bp = sb["tp_all"] / sb["pred"] if sb["pred"] else 0.0
        s_br = sb["tp_all"] / sb["gt_all"] if sb["gt_all"] else 0.0
        s_bf1 = (2.0 * s_bp * s_br / (s_bp + s_br)) if (s_bp + s_br) else 0.0
        per_subject.append({
            "subject_id": sid,
            "frame_metrics": sfm,
            "blink_precision": round(s_bp, 4),
            "blink_recall_all": round(s_br, 4),
            "blink_f1_all": round(s_bf1, 4),
            "complete_blink_recall": round(sb["tp_comp"] / sb["gt_comp"], 4) if sb["gt_comp"] else 0.0,
            "false_l1_alerts": subj_fa[sid],
            "fa_per_min": round(subj_fa[sid] / max(subj_dur[sid], 1e-6), 4),
        })

    return {
        "method": method_name,
        "mode": mode,
        "uses_calibration": use_calibration,
        "cal_success_rate": round(cal_ok_count / len(videos), 4) if use_calibration else None,
        "cal_ok_videos": cal_ok_count if use_calibration else None,
        "cal_fallback_videos": cal_fb_count if use_calibration else None,
        "cal_dur_median_s": round(float(np.median(cal_durs)), 2) if cal_durs else 0.0,
        "cal_dur_max_s": round(float(max(cal_durs)), 2) if cal_durs else 0.0,
        "monitoring_availability": round(avail_frames / max(total_frames, 1), 4),
        "frame_metrics": fm,
        "calibration_stratified": {
            "cal_ok": compute_comprehensive_frame_metrics(cal_ok_gt, cal_ok_pr) if cal_ok_gt else None,
            "cal_unreliable_fallback": compute_comprehensive_frame_metrics(cal_fb_gt, cal_fb_pr) if cal_fb_gt else None,
        } if use_calibration else None,
        "blink_metrics": {
            "gt_all": gt_b_all,
            "gt_complete": gt_b_comp,
            "gt_incomplete": gt_b_inc,
            "pred_blinks": pred_b_total,
            "tp_all": tp_b_all,
            "tp_complete": tp_b_comp,
            "tp_incomplete": tp_b_inc,
            "precision": round(bp, 4),
            "recall_all": round(br, 4),
            "f1_all": round(bf1, 4),
            "complete_blink_recall": round(tp_b_comp / gt_b_comp, 4) if gt_b_comp else 0.0,
            "incomplete_blink_recall": round(tp_b_inc / gt_b_inc, 4) if gt_b_inc else 0.0,
        },
        "false_l1_total": fa_total,
        "fa_per_min": round(fa_total / max(dur_min_total, 1e-6), 4),
        "sticky_closed_frames": sticky_total,
        "monitored_minutes": round(dur_min_total, 2),
        "per_subject": per_subject,
        "per_video": per_video,
    }


def evaluate_method_on_nitymed(
    method_name: str,
    mode: str,
    use_calibration: bool,
    videos: list[dict[str, Any]],
    cfg: BaselineConfig,
) -> dict[str, Any]:
    """Evaluate one frozen method on NITYMED + FL3D Held-out Test (8 unseen subjects, 70 events)."""
    all_gt: list[str] = []
    all_pr: list[str] = []
    cal_ok_gt: list[str] = []
    cal_ok_pr: list[str] = []
    cal_fb_gt: list[str] = []
    cal_fb_pr: list[str] = []
    cal_ok_p = [0, 0]
    cal_fb_p = [0, 0]

    subj_gt: dict[str, list[str]] = {}
    subj_pr: dict[str, list[str]] = {}
    subj_p: dict[str, dict[str, int]] = {}
    subj_dur: dict[str, float] = {}

    cal_ok_count = 0
    cal_fb_count = 0
    cal_durs: list[float] = []
    avail_frames = 0
    total_frames = 0

    p_gt = p_tp = p_miss = 0
    l1_gt = l1_tp = l2_gt = l2_tp = l3_gt = l3_tp = 0
    fa_open = fa_yawn = fa_unk = 0
    det_delays: list[float] = []
    rec_delays: list[float] = []
    dur_min_total = 0.0
    per_video: list[dict[str, Any]] = []
    failure_cases: list[dict[str, Any]] = []

    for vid in videos:
        cal = _make_canonical_calibrator(cfg) if use_calibration else None
        an = _make_canonical_analyzer(cfg, mode)
        rows = vid["rows"]
        t0 = float(rows[0]["ts"])
        last_ts = float(rows[-1]["ts"])
        cal_end = t0

        gt_v: list[str] = []
        pr_v: list[str] = []
        episodes: list[AlertEpisodeRecord] = []

        ep_start: float | None = None
        ep_last: float | None = None
        ep_max_lvl = 0
        ep_l1_ts = ep_l2_ts = ep_l3_ts = None
        ep_ctx = {"open": 0, "closed": 0, "yawn": 0, "unk": 0}

        for r in rows:
            total_frames += 1
            ts = float(r["ts"])
            sv = r["svm"]
            hp = (r["p"], r["y"], r["r"]) if (r["p"] is not None and r["y"] is not None and r["r"] is not None) else None

            if cal is not None and not cal.is_finished:
                prof = cal.add_sample(ts, r["eL"], r["eR"], hp)
                if prof is not None:
                    cal_end = ts
                    cal_durs.append(ts - t0)
                    if prof.calibrated:
                        cal_ok_count += 1
                    else:
                        cal_fb_count += 1
                    an.set_calibration(prof.ear_threshold, (prof.neutral_pitch_deg, prof.neutral_yaw_deg, prof.neutral_roll_deg))
                continue

            avail_frames += 1
            snap = an.update(
                FrameMetricsInput(
                    timestamp_sec=ts,
                    has_face=bool(r["face"]),
                    ear_left=r["eL"],
                    ear_right=r["eR"],
                    mar=r["mar"],
                    pitch_deg=r["p"],
                    yaw_deg=r["y"],
                    roll_deg=r["r"],
                    active_mode=mode,
                    external_eye_state=sv["agg"] if mode == "svm" else None,
                    svm_agg_label=sv["agg"],
                    svm_agg_margin=sv["m"],
                )
            )
            gt_v.append(r["gt"])
            pr_v.append(snap.eye_state)

            if snap.alert_level >= 1:
                if ep_start is None:
                    ep_start = ts
                    ep_max_lvl = snap.alert_level
                    ep_l1_ts = ts
                    ep_l2_ts = ts if snap.alert_level >= 2 else None
                    ep_l3_ts = ts if snap.alert_level >= 3 else None
                    ep_ctx = {"open": 0, "closed": 0, "yawn": 0, "unk": 0}
                else:
                    if snap.alert_level > ep_max_lvl:
                        ep_max_lvl = snap.alert_level
                    if snap.alert_level >= 2 and ep_l2_ts is None:
                        ep_l2_ts = ts
                    if snap.alert_level >= 3 and ep_l3_ts is None:
                        ep_l3_ts = ts
                ep_last = ts
                if r["yw"]:
                    ep_ctx["yawn"] += 1
                elif r["gt"] == "OPEN":
                    ep_ctx["open"] += 1
                elif r["gt"] == "CLOSED":
                    ep_ctx["closed"] += 1
                else:
                    ep_ctx["unk"] += 1
            elif ep_start is not None and not an._in_alert_episode:
                episodes.append(
                    AlertEpisodeRecord(
                        interval=TimeInterval(ep_start, ep_last or ts, "alert"),
                        max_level=ep_max_lvl,
                        l1_ts=ep_l1_ts,
                        l2_ts=ep_l2_ts,
                        l3_ts=ep_l3_ts,
                        ctx_open=ep_ctx["open"],
                        ctx_closed=ep_ctx["closed"],
                        ctx_yawn=ep_ctx["yawn"],
                        ctx_unk=ep_ctx["unk"],
                    )
                )
                ep_start = ep_last = None

        if ep_start is not None:
            episodes.append(
                AlertEpisodeRecord(
                    interval=TimeInterval(ep_start, ep_last or last_ts, "alert"),
                    max_level=ep_max_lvl,
                    l1_ts=ep_l1_ts,
                    l2_ts=ep_l2_ts,
                    l3_ts=ep_l3_ts,
                    ctx_open=ep_ctx["open"],
                    ctx_closed=ep_ctx["closed"],
                    ctx_yawn=ep_ctx["yawn"],
                    ctx_unk=ep_ctx["unk"],
                )
            )

        if cal is not None and not cal.is_finished:
            prof = cal.finalize(timed_out=True)
            cal_end = last_ts
            cal_durs.append(last_ts - t0)
            cal_fb_count += 1

        cal_is_ok = True if cal is None else bool(cal.profile and cal.profile.calibrated)
        dur_m = max((last_ts - cal_end) / 60.0, 1e-6)
        gt_p_all = [TimeInterval(p[0], p[1], p[2]) for p in vid["gt_prolonged"]]
        mp = match_prolonged_episodes_with_tiers(gt_p_all, episodes, tolerance_sec=0.50, cal_end_sec=cal_end)

        if cal is not None:
            if cal_is_ok:
                cal_ok_gt.extend(gt_v)
                cal_ok_pr.extend(pr_v)
                cal_ok_p[0] += mp["matched_tp"]
                cal_ok_p[1] += mp["gt_events"]
            else:
                cal_fb_gt.extend(gt_v)
                cal_fb_pr.extend(pr_v)
                cal_fb_p[0] += mp["matched_tp"]
                cal_fb_p[1] += mp["gt_events"]

        all_gt.extend(gt_v)
        all_pr.extend(pr_v)
        dur_min_total += dur_m
        p_gt += mp["gt_events"]
        p_tp += mp["matched_tp"]
        p_miss += mp["missed_events"]
        l1_gt += mp["l1_gt"]
        l1_tp += mp["l1_tp"]
        l2_gt += mp["l2_gt"]
        l2_tp += mp["l2_tp"]
        l3_gt += mp["l3_gt"]
        l3_tp += mp["l3_tp"]
        fa_open += mp["confirmed_open_fa"]
        fa_yawn += mp["yawning_context_alerts"]
        fa_unk += mp["unlabeled_unknown_alerts"]
        det_delays.extend(mp["detection_delays"])
        rec_delays.extend(mp["recovery_delays"])

        sid = vid["subject_id"]
        subj_gt.setdefault(sid, []).extend(gt_v)
        subj_pr.setdefault(sid, []).extend(pr_v)
        sp = subj_p.setdefault(sid, {"gt": 0, "tp": 0, "miss": 0, "fa_open": 0, "fa_yawn": 0, "fa_unk": 0})
        sp["gt"] += mp["gt_events"]
        sp["tp"] += mp["matched_tp"]
        sp["miss"] += mp["missed_events"]
        sp["fa_open"] += mp["confirmed_open_fa"]
        sp["fa_yawn"] += mp["yawning_context_alerts"]
        sp["fa_unk"] += mp["unlabeled_unknown_alerts"]
        subj_dur[sid] = subj_dur.get(sid, 0.0) + dur_m

        for md in mp["missed_details"]:
            failure_cases.append({
                "type": "MISSED_PROLONGED",
                "session_id": vid["session_id"],
                "subject_id": sid,
                "glasses": vid["glasses"],
                "cal_ok": cal_is_ok if use_calibration else None,
                "cal_thr": cal.profile.ear_threshold if (cal and cal.profile) else None,
                **md,
            })
        for ud in mp["unmatched_details"]:
            if ud["category"] == "confirmed_open_fa":
                failure_cases.append({
                    "type": "CONFIRMED_OPEN_FA",
                    "session_id": vid["session_id"],
                    "subject_id": sid,
                    "glasses": vid["glasses"],
                    "cal_ok": cal_is_ok if use_calibration else None,
                    "cal_thr": cal.profile.ear_threshold if (cal and cal.profile) else None,
                    **ud,
                })

        vfm = compute_comprehensive_frame_metrics(gt_v, pr_v)
        per_video.append({
            "session_id": vid["session_id"],
            "subject_id": sid,
            "glasses": vid["glasses"],
            "category": vid["category"],
            "cal_used": use_calibration,
            "cal_ok": cal_is_ok if use_calibration else None,
            "cal_dur_s": round(cal_end - t0, 2) if use_calibration else 0.0,
            "cal_base": cal.profile.ear_base_avg if (cal and cal.profile) else None,
            "cal_thr": cal.profile.ear_threshold if (cal and cal.profile) else None,
            "cal_resets": cal.profile.resets_triggered if (cal and cal.profile) else 0,
            "cal_failure_reason": cal.profile.failure_reason if (cal and cal.profile) else "",
            "frame_metrics": vfm,
            "prolonged_gt": mp["gt_events"],
            "prolonged_tp": mp["matched_tp"],
            "prolonged_missed": mp["missed_events"],
            "confirmed_open_fa": mp["confirmed_open_fa"],
            "yawning_context_alerts": mp["yawning_context_alerts"],
            "unlabeled_unknown_alerts": mp["unlabeled_unknown_alerts"],
        })

    fm = compute_comprehensive_frame_metrics(all_gt, all_pr)
    per_subject: list[dict[str, Any]] = []
    for sid in sorted(subj_gt.keys()):
        sfm = compute_comprehensive_frame_metrics(subj_gt[sid], subj_pr[sid])
        sp = subj_p[sid]
        per_subject.append({
            "subject_id": sid,
            "glasses": any(v["glasses"] for v in videos if v["subject_id"] == sid),
            "frame_metrics": sfm,
            "prolonged_gt": sp["gt"],
            "prolonged_tp": sp["tp"],
            "prolonged_missed": sp["miss"],
            "prolonged_recall": round(sp["tp"] / sp["gt"], 4) if sp["gt"] else None,
            "confirmed_open_fa": sp["fa_open"],
            "confirmed_open_fa_per_min": round(sp["fa_open"] / max(subj_dur[sid], 1e-6), 4),
            "yawning_context_alerts": sp["fa_yawn"],
            "unlabeled_unknown_alerts": sp["fa_unk"],
        })

    return {
        "method": method_name,
        "mode": mode,
        "uses_calibration": use_calibration,
        "cal_success_rate": round(cal_ok_count / len(videos), 4) if use_calibration else None,
        "cal_ok_videos": cal_ok_count if use_calibration else None,
        "cal_fallback_videos": cal_fb_count if use_calibration else None,
        "cal_dur_median_s": round(float(np.median(cal_durs)), 2) if cal_durs else 0.0,
        "cal_dur_max_s": round(float(max(cal_durs)), 2) if cal_durs else 0.0,
        "monitoring_availability": round(avail_frames / max(total_frames, 1), 4),
        "frame_metrics": fm,
        "calibration_stratified": {
            "cal_ok": {
                "videos": cal_ok_count,
                "frame_metrics": compute_comprehensive_frame_metrics(cal_ok_gt, cal_ok_pr) if cal_ok_gt else None,
                "prolonged_tp": cal_ok_p[0],
                "prolonged_gt": cal_ok_p[1],
                "prolonged_recall": round(cal_ok_p[0] / cal_ok_p[1], 4) if cal_ok_p[1] else None,
            },
            "cal_unreliable_fallback": {
                "videos": cal_fb_count,
                "frame_metrics": compute_comprehensive_frame_metrics(cal_fb_gt, cal_fb_pr) if cal_fb_gt else None,
                "prolonged_tp": cal_fb_p[0],
                "prolonged_gt": cal_fb_p[1],
                "prolonged_recall": round(cal_fb_p[0] / cal_fb_p[1], 4) if cal_fb_p[1] else None,
            },
        } if use_calibration else None,
        "prolonged_metrics": {
            "gt_fixed_all": p_gt,
            "tp": p_tp,
            "missed": p_miss,
            "recall": round(p_tp / p_gt, 4) if p_gt else None,
            "l1_ge1p2_gt": l1_gt,
            "l1_ge1p2_tp": l1_tp,
            "l1_recall": round(l1_tp / l1_gt, 4) if l1_gt else None,
            "l2_ge2p0_gt": l2_gt,
            "l2_ge2p0_tp": l2_tp,
            "l2_recall": round(l2_tp / l2_gt, 4) if l2_gt else None,
            "l3_ge4p0_gt": l3_gt,
            "l3_ge4p0_tp": l3_tp,
            "l3_recall": round(l3_tp / l3_gt, 4) if l3_gt else None,
            "det_delay_med_s": round(float(np.median(det_delays)), 3) if det_delays else None,
            "det_delay_p95_s": round(float(np.percentile(det_delays, 95)), 3) if det_delays else None,
            "rec_delay_med_s": round(float(np.median(rec_delays)), 3) if rec_delays else None,
            "rec_delay_p95_s": round(float(np.percentile(rec_delays, 95)), 3) if rec_delays else None,
        },
        "false_alarm_metrics": {
            "confirmed_open_fa": fa_open,
            "confirmed_open_fa_per_min": round(fa_open / max(dur_min_total, 1e-6), 4),
            "yawning_context_alerts": fa_yawn,
            "unlabeled_unknown_alerts": fa_unk,
            "total_unmatched_alerts": fa_open + fa_yawn + fa_unk,
            "total_unmatched_per_min": round((fa_open + fa_yawn + fa_unk) / max(dur_min_total, 1e-6), 4),
        },
        "monitored_minutes": round(dur_min_total, 2),
        "per_subject": per_subject,
        "per_video": per_video,
        "failure_cases": failure_cases,
    }


def export_summary_csvs(report: dict[str, Any], out_dir: Path) -> None:
    """Export clean flat CSV tables for academic report integration."""
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_rows: list[dict[str, Any]] = []
    subj_rows: list[dict[str, Any]] = []

    for ds_key, ds_label, modality in (
        ("eyeblink8_locked_test", "Eyeblink8_Locked_Test", "RGB_DAYTIME_INDOOR"),
        ("nitymed_fl3d_heldout_test", "NITYMED_FL3D_Heldout_Test", "RGB_NIGHT_REAL_CAR"),
    ):
        for m in report[ds_key]["methods"]:
            fm = m["frame_metrics"]
            cm = fm["confusion_matrix"]
            row = {
                "dataset": ds_label,
                "modality": modality,
                "method": m["method"],
                "cal_success_rate": m["cal_success_rate"],
                "cal_dur_median_s": m["cal_dur_median_s"],
                "monitoring_availability": m["monitoring_availability"],
                "valid_coverage": fm["valid_coverage"],
                "unknown_rate": fm["unknown_rate"],
                "accuracy_on_covered": fm["accuracy_on_covered"],
                "accuracy_penalizing_unknown": fm["accuracy_penalizing_unknown"],
                "closed_precision": fm["closed_precision"],
                "closed_recall_on_covered": fm["closed_recall_on_covered"],
                "closed_recall_including_unknown": fm["closed_recall_including_unknown"],
                "macro_f1_on_covered": fm["macro_f1_on_covered"],
                "macro_f1_penalizing_unknown": fm["macro_f1_penalizing_unknown"],
                "open_fpr_on_covered": fm["open_fpr_on_covered"],
                "TP": cm["TP_closed_as_closed"],
                "FP": cm["FP_open_as_closed"],
                "TN": cm["TN_open_as_open"],
                "FN": cm["FN_closed_as_open"],
                "UNK_on_CLOSED": cm["UNKNOWN_on_GT_CLOSED"],
                "UNK_on_OPEN": cm["UNKNOWN_on_GT_OPEN"],
                "blink_precision": m["blink_metrics"]["precision"] if "blink_metrics" in m else "",
                "blink_recall_all": m["blink_metrics"]["recall_all"] if "blink_metrics" in m else "",
                "blink_f1_all": m["blink_metrics"]["f1_all"] if "blink_metrics" in m else "",
                "complete_blink_recall": m["blink_metrics"]["complete_blink_recall"] if "blink_metrics" in m else "",
                "prolonged_gt": m["prolonged_metrics"]["gt_fixed_all"] if "prolonged_metrics" in m else "",
                "prolonged_tp": m["prolonged_metrics"]["tp"] if "prolonged_metrics" in m else "",
                "prolonged_recall": m["prolonged_metrics"]["recall"] if "prolonged_metrics" in m else "",
                "l2_recall": m["prolonged_metrics"]["l2_recall"] if "prolonged_metrics" in m else "",
                "l3_recall": m["prolonged_metrics"]["l3_recall"] if "prolonged_metrics" in m else "",
                "confirmed_open_fa": (
                    m["false_l1_total"] if "false_l1_total" in m else m["false_alarm_metrics"]["confirmed_open_fa"]
                ),
                "confirmed_open_fa_per_min": (
                    m["fa_per_min"] if "fa_per_min" in m else m["false_alarm_metrics"]["confirmed_open_fa_per_min"]
                ),
                "yawning_context_alerts": m["false_alarm_metrics"]["yawning_context_alerts"] if "false_alarm_metrics" in m else "",
                "det_delay_med_s": m["prolonged_metrics"]["det_delay_med_s"] if "prolonged_metrics" in m else "",
                "rec_delay_med_s": m["prolonged_metrics"]["rec_delay_med_s"] if "prolonged_metrics" in m else "",
            }
            summary_rows.append(row)

            for s in m["per_subject"]:
                sfm = s["frame_metrics"]
                subj_rows.append({
                    "dataset": ds_label,
                    "modality": modality,
                    "method": m["method"],
                    "subject_id": s["subject_id"],
                    "valid_coverage": sfm["valid_coverage"],
                    "accuracy_on_covered": sfm["accuracy_on_covered"],
                    "closed_precision": sfm["closed_precision"],
                    "closed_recall_including_unknown": sfm["closed_recall_including_unknown"],
                    "macro_f1_on_covered": sfm["macro_f1_on_covered"],
                    "macro_f1_penalizing_unknown": sfm["macro_f1_penalizing_unknown"],
                    "open_fpr_on_covered": sfm["open_fpr_on_covered"],
                    "blink_f1_all": s.get("blink_f1_all", ""),
                    "prolonged_tp": s.get("prolonged_tp", ""),
                    "prolonged_gt": s.get("prolonged_gt", ""),
                    "prolonged_recall": s.get("prolonged_recall", ""),
                    "confirmed_open_fa": s.get("false_l1_alerts", s.get("confirmed_open_fa", "")),
                    "confirmed_open_fa_per_min": s.get("fa_per_min", s.get("confirmed_open_fa_per_min", "")),
                })

    with (out_dir / "locked_rgb_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    with (out_dir / "locked_rgb_per_subject.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(subj_rows[0].keys()))
        w.writeheader()
        w.writerows(subj_rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="DMS-EVAL-01 Final Locked RGB Evaluation (Zero Tuning).")
    parser.add_argument("--out", default="artifacts/evaluation/locked_rgb_evaluation.json")
    parser.add_argument("--ext-root", default="data/external_rgb")
    args = parser.parse_args()

    print("=== [1/4] PREFLIGHT FREEZE INTEGRITY VERIFICATION ===")
    preflight = verify_freeze_integrity()
    print(f"PREFLIGHT PASSED | freeze={preflight['freeze_version']} | svm_sha256={preflight['svm_model_sha256'][:16]}...")

    cfg = BaselineConfig.load("configs/baseline_config.json")
    cfg.enable_audio = False
    roi_cfg = EyeROIConfig(
        padding_scale=cfg.roi_padding_scale,
        enable_roll_alignment=cfg.roi_enable_roll_alignment,
        min_roi_size_px=cfg.roi_min_size_px,
        max_oob_ratio=cfg.roi_max_oob_ratio,
    )
    svm_clf = RealTimeSVMEyeClassifier(
        svm_config=SVMEyeClassifierConfig(
            model_path=cfg.svm_model_path,
            metadata_path=cfg.svm_metadata_path,
            verify_sha256=cfg.svm_verify_sha256,
            batch_two_eyes=cfg.svm_batch_two_eyes,
            aggregation_policy=cfg.svm_aggregation_policy,
            single_eye_policy=cfg.svm_single_eye_policy,
            conflict_abs_margin=cfg.svm_conflict_abs_margin,
            extreme_asymmetry_gap=cfg.svm_extreme_asymmetry_gap,
        ),
        roi_config=roi_cfg,
    )

    ext_root = Path(args.ext_root)
    cache_dir = ext_root / "cache_locked"

    print("\n=== [2/4] EXTRACTING & EVALUATING EYEBLINK8 LOCKED TEST (EB8_S3, EB8_S4) ===")
    eb_specs = [s for s in EXTERNAL_RGB_REGISTRY if s.split == "test"]
    eb_vids = []
    for sp in eb_specs:
        v = extract_or_load_eyeblink8_video(sp, ext_root=ext_root, cache_dir=cache_dir, svm_clf=svm_clf, roi_cfg=roi_cfg, cfg=cfg)
        print(f"  Loaded {sp.session_id} ({sp.subject_id}, glasses={sp.glasses}): frames={v['frame_count']} tag_rows={v['tag_rows']} blinks={len(v['gt_blinks_all'])}")
        eb_vids.append(v)

    methods_spec = (
        ("EAR_C1", "ear", True),
        ("SVM_R0", "svm", False),
        ("Hybrid_H3a_C1", "hybrid", True),
    )
    eb_results = [evaluate_method_on_eyeblink8(n, m, c, eb_vids, cfg) for n, m, c in methods_spec]

    print("\n=== [3/4] EXTRACTING & EVALUATING NITYMED+FL3D HELD-OUT TEST (8 SUBJECTS, 19 VIDEOS) ===")
    nit_specs = [s for s in NITYMED_FL3D_REGISTRY if s.split == "test"]
    nit_vids = []
    for sp in nit_specs:
        v = extract_or_load_nitymed_video(sp, ext_root=ext_root, cache_dir=cache_dir, svm_clf=svm_clf, roi_cfg=roi_cfg, cfg=cfg)
        print(f"  Loaded {sp.session_id} ({sp.subject_id}, {sp.category}, glasses={sp.glasses}): frames={v['frame_count']} prolonged={len(v['gt_prolonged'])}")
        nit_vids.append(v)

    nit_results = [evaluate_method_on_nitymed(n, m, c, nit_vids, cfg) for n, m, c in methods_spec]

    print("\n=== [4/4] POST-EVALUATION CHECKSUM INTEGRITY CHECK ===")
    post_checksums = collect_frozen_checksums()
    checksums_unchanged = post_checksums == preflight["checksums"]
    if not checksums_unchanged:
        raise RuntimeError("POST-EVAL CHECKSUM MISMATCH DETECTED!")
    print("POST-EVAL CHECKSUMS MATCH 100% (ZERO FROZEN ARTIFACTS MODIFIED).")

    report = {
        "evaluation_id": "DMS_EVAL_01_LOCKED_RGB_ONE_SHOT",
        "evaluated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "preflight_verification": preflight,
        "post_eval_checksums_unchanged": checksums_unchanged,
        "note_on_modalities": (
            "Eyeblink8 (RGB_DAYTIME_INDOOR), NITYMED+FL3D (RGB_NIGHT_REAL_CAR), and "
            "MRL Locked Test (IR_EYE_PATCHES, preserved from DMS-ML-02) are NEVER merged into a single aggregate score."
        ),
        "eyeblink8_locked_test": {
            "modality": "RGB_DAYTIME_INDOOR",
            "subjects": sorted({v["subject_id"] for v in eb_vids}),
            "video_count": len(eb_vids),
            "annotated_tag_rows": sum(v["tag_rows"] for v in eb_vids),
            "blink_events_total": sum(len(v["gt_blinks_all"]) for v in eb_vids),
            "blink_events_complete": sum(len(v["gt_blinks_complete"]) for v in eb_vids),
            "blink_events_incomplete": sum(len(v["gt_blinks_incomplete"]) for v in eb_vids),
            "methods": eb_results,
        },
        "nitymed_fl3d_heldout_test": {
            "modality": "RGB_NIGHT_REAL_CAR",
            "subjects": sorted({v["subject_id"] for v in nit_vids}),
            "video_count": len(nit_vids),
            "prolonged_events_ge_1p2s": sum(len(v["gt_prolonged"]) for v in nit_vids),
            "yawning_events": sum(len(v["gt_yawning"]) for v in nit_vids),
            "methods": nit_results,
        },
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    export_summary_csvs(report, out_path.parent)

    print("\n================= LOCKED RGB EVALUATION SUMMARY =================")
    print("[Dataset A] Eyeblink8 Locked Test (EB8_S3, EB8_S4 | 4 videos | 29,627 tag rows | 186 blinks)")
    for m in eb_results:
        fm = m["frame_metrics"]
        bm = m["blink_metrics"]
        print(
            f"  {m['method']:14s} | CalOK={str(m['cal_success_rate']):>5s} Avail={m['monitoring_availability']*100:5.2f}% "
            f"Cov={fm['valid_coverage']*100:5.2f}% AccCov={fm['accuracy_on_covered']*100:5.2f}% "
            f"F1cov={fm['macro_f1_on_covered']:.4f} F1pen={fm['macro_f1_penalizing_unknown']:.4f} "
            f"C_Rec+U={fm['closed_recall_including_unknown']*100:5.2f}% FPR={fm['open_fpr_on_covered']*100:4.2f}% "
            f"BlkF1={bm['f1_all']:.4f}(P={bm['precision']:.3f}/R={bm['recall_all']:.3f}) FA={m['false_l1_total']}({m['fa_per_min']:.2f}/m)"
        )

    print("\n[Dataset B] NITYMED + FL3D Held-out Test (8 unseen subjects | 19 videos | 70 prolonged >=1.2s events)")
    for m in nit_results:
        fm = m["frame_metrics"]
        pm = m["prolonged_metrics"]
        fa = m["false_alarm_metrics"]
        print(
            f"  {m['method']:14s} | CalOK={str(m['cal_success_rate']):>6s} Avail={m['monitoring_availability']*100:5.2f}% "
            f"Cov={fm['valid_coverage']*100:5.2f}% AccCov={fm['accuracy_on_covered']*100:5.2f}% "
            f"F1cov={fm['macro_f1_on_covered']:.4f} F1pen={fm['macro_f1_penalizing_unknown']:.4f} "
            f"C_Rec+U={fm['closed_recall_including_unknown']*100:5.2f}% FPR={fm['open_fpr_on_covered']*100:4.2f}% "
            f"P_Rec={pm['tp']}/{pm['gt_fixed_all']}({pm['recall']*100:5.1f}%) L2={pm['l2_ge2p0_tp']}/{pm['l2_ge2p0_gt']} L3={pm['l3_ge4p0_tp']}/{pm['l3_ge4p0_gt']} "
            f"OpenFA={fa['confirmed_open_fa']}({fa['confirmed_open_fa_per_min']:.2f}/m) YawnA={fa['yawning_context_alerts']} DetD={pm['det_delay_med_s']}s"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
