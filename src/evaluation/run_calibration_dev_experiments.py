"""Cross-dataset Dev benchmark of robust EAR calibration candidates (C0..C3) with frozen H3a.

Evaluates STRICTLY on DEV splits ONLY:
- Eyeblink8 + Talking Face DEV (3 subjects, 5 videos, 283 blinks)
- NITYMED + FL3D DEV (11 subjects, 25 videos, 64 prolonged >= 1.2s events)

NEVER reads Eyeblink8 Locked Test (EB8_S3/EB8_S4) or NITYMED Held-out Test (8 subjects).
Keeps Hybrid H3a strictly frozen (deep_ear_ratio=0.75, svm_open_veto_margin=0.25, EAR blinks).
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from src.calibration import CalibrationProfile
from src.config import BaselineConfig
from src.evaluation.external_rgb_adapter import EXTERNAL_RGB_REGISTRY, verify_subject_disjoint_split
from src.evaluation.rgb_eval import BLINK_MATCH_TOLERANCE_SEC, TimeInterval, match_events
from src.evaluation.run_supplementary_robustness import (
    compute_strict_frame_metrics,
    match_prolonged_alerts,
)
from src.evaluation.supplementary_rgb_adapter import (
    NITYMED_FL3D_REGISTRY,
    verify_nitymed_subject_disjoint_split,
)
from src.eye_fusion import HybridEyeStateFusion, HybridFusionConfig
from src.temporal_detector import DriverTemporalAnalyzer, FrameMetricsInput


@dataclass(frozen=True)
class CalCandidateConfig:
    name: str
    ear_min_sample: float = 0.08
    enable_symmetry_and_pose_gate: bool = False
    max_eye_asym_abs: float = 0.10
    min_eye_asym_ratio: float = 0.60
    max_abs_yaw_deg: float = 25.0
    max_abs_pitch_deg: float = 25.0
    max_abs_roll_deg: float = 22.0
    enable_closure_interruption_reset: bool = False
    closure_ear_cutoff: float = 0.12
    closure_reset_sec: float = 0.45
    enable_svm_soft_guard: bool = False
    svm_closed_veto_margin: float = 0.40
    svm_closed_ear_ceiling: float = 0.22
    enable_reliability_check: bool = False
    min_reliable_base_ear: float = 0.14
    max_reliable_iqr: float = 0.12
    min_valid_ratio_in_window: float = 0.60
    enable_bimodal_upper_mode: bool = False


class CandidateCalibrator:
    """Self-contained prototype calibrator for C0..C3 Dev comparison (no GT ever used)."""

    def __init__(self, base_cfg: BaselineConfig, cand: CalCandidateConfig) -> None:
        self.base_cfg = base_cfg
        self.cand = cand
        self.duration_sec = float(base_cfg.calibration_duration_sec)
        self.max_duration_sec = float(base_cfg.calibration_max_duration_sec)
        self.min_samples = int(base_cfg.calibration_min_samples)
        self.multiplier = float(base_cfg.ear_calibration_multiplier)
        self.default_threshold = float(base_cfg.ear_threshold_default)
        self.stable_frames_required = int(base_cfg.calibration_stable_frames)

        self._created_ts: float | None = None
        self._collect_start_ts: float | None = None
        self._consecutive_valid: int = 0
        self._closure_start_ts: float | None = None
        self._window_frames: int = 0
        self._ear_l: list[float] = []
        self._ear_r: list[float] = []
        self._ear_avg: list[float] = []
        self._pitch: list[float] = []
        self._yaw: list[float] = []
        self._roll: list[float] = []
        self._profile: CalibrationProfile | None = None
        self.unreliable: bool = False
        self.unreliable_reason: str = ""
        self.resets_triggered: int = 0

    @property
    def is_finished(self) -> bool:
        return self._profile is not None

    def _clear_window(self) -> None:
        self._collect_start_ts = None
        self._consecutive_valid = 0
        self._window_frames = 0
        self._ear_l.clear()
        self._ear_r.clear()
        self._ear_avg.clear()
        self._pitch.clear()
        self._yaw.clear()
        self._roll.clear()

    def add_sample(
        self,
        ts: float,
        ear_l: float | None,
        ear_r: float | None,
        head_pose: tuple[float, float, float] | None = None,
        svm_label: str = "UNKNOWN",
        svm_margin: float | None = None,
    ) -> CalibrationProfile | None:
        if self._profile is not None:
            return self._profile
        if self._created_ts is None:
            self._created_ts = ts

        has_ears = (
            ear_l is not None
            and ear_r is not None
            and math.isfinite(ear_l)
            and math.isfinite(ear_r)
        )
        ear_avg = 0.5 * (float(ear_l) + float(ear_r)) if has_ears else None

        # Detect clear eye-closure frames during calibration (never requires SVM=OPEN)
        is_closed_like = False
        if has_ears and ear_avg is not None:
            if ear_avg < self.cand.closure_ear_cutoff:
                is_closed_like = True
            elif (
                self.cand.enable_svm_soft_guard
                and svm_label == "CLOSED"
                and svm_margin is not None
                and math.isfinite(svm_margin)
                and svm_margin >= self.cand.svm_closed_veto_margin
                and ear_avg < self.cand.svm_closed_ear_ceiling
            ):
                is_closed_like = True

        # Prolonged closure guard: if eyes stay closed >= closure_reset_sec during calibration,
        # discard the drowsy/contaminated pre-closure window and wait for fresh open eyes.
        if self.cand.enable_closure_interruption_reset:
            if is_closed_like:
                if self._closure_start_ts is None:
                    self._closure_start_ts = ts
                elif (ts - self._closure_start_ts) >= self.cand.closure_reset_sec:
                    if self._collect_start_ts is not None or self._ear_avg:
                        self._clear_window()
                        self.resets_triggered += 1
            else:
                self._closure_start_ts = None

        # Frame validity gate
        valid = (
            has_ears
            and self.cand.ear_min_sample <= float(ear_l) <= 0.65
            and self.cand.ear_min_sample <= float(ear_r) <= 0.65
            and not (self.cand.enable_svm_soft_guard and is_closed_like)
        )
        if valid and self.cand.enable_symmetry_and_pose_gate:
            assert ear_l is not None and ear_r is not None
            hi = max(float(ear_l), float(ear_r))
            lo = min(float(ear_l), float(ear_r))
            if abs(float(ear_l) - float(ear_r)) > self.cand.max_eye_asym_abs or (hi > 0 and lo / hi < self.cand.min_eye_asym_ratio):
                valid = False
            if valid and head_pose is not None and all(math.isfinite(v) for v in head_pose):
                p, y, r = head_pose
                if abs(p) > self.cand.max_abs_pitch_deg or abs(y) > self.cand.max_abs_yaw_deg or abs(r) > self.cand.max_abs_roll_deg:
                    valid = False

        if self._collect_start_ts is not None:
            self._window_frames += 1

        if valid:
            self._consecutive_valid += 1
            if self._collect_start_ts is None and self._consecutive_valid >= self.stable_frames_required:
                self._collect_start_ts = ts
                self._window_frames = 1
            if self._collect_start_ts is not None:
                self._ear_l.append(float(ear_l))
                self._ear_r.append(float(ear_r))
                self._ear_avg.append(float(ear_avg))
                if head_pose is not None and all(math.isfinite(v) for v in head_pose):
                    self._pitch.append(float(head_pose[0]))
                    self._yaw.append(float(head_pose[1]))
                    self._roll.append(float(head_pose[2]))
        else:
            if self._collect_start_ts is None:
                self._consecutive_valid = 0

        if (
            self._collect_start_ts is not None
            and (ts - self._collect_start_ts) >= self.duration_sec
            and len(self._ear_avg) >= self.min_samples
        ):
            # If reliability check enabled and valid_ratio is currently poor (e.g. heavy dropout),
            # extend collection up to max_duration_sec instead of prematurely finalizing bad samples!
            if self.cand.enable_reliability_check:
                v_ratio = len(self._ear_avg) / max(self._window_frames, 1)
                if v_ratio < self.cand.min_valid_ratio_in_window and (ts - self._created_ts) < self.max_duration_sec:
                    return None
            self._profile = self.finalize(timed_out=False)
            return self._profile

        if (ts - self._created_ts) >= self.max_duration_sec:
            self._profile = self.finalize(timed_out=True)
            return self._profile
        return None

    def _estimate_base(self, values: list[float]) -> float:
        arr = np.asarray(values, dtype=np.float64)
        raw_med = float(np.median(arr))
        non_blink = arr[arr >= 0.75 * raw_med]
        if non_blink.size < max(5, int(0.30 * arr.size)):
            non_blink = arr
        if self.cand.enable_bimodal_upper_mode and non_blink.size >= 15:
            p10, p50, p75, p90 = np.percentile(non_blink, [10, 50, 75, 90])
            if (p90 - p10) > 0.08 and p50 > 1e-6 and (p75 / p50) > 1.15:
                upper = non_blink[non_blink >= 0.80 * p75]
                if upper.size >= max(5, int(0.25 * non_blink.size)):
                    return float(np.median(upper))
        return float(np.median(non_blink))

    def finalize(self, timed_out: bool = False) -> CalibrationProfile:
        count = len(self._ear_avg)
        default_base = self.default_threshold / self.multiplier
        if count < self.min_samples:
            self.unreliable = True
            self.unreliable_reason = "INSUFFICIENT_SAMPLES"
            self._profile = CalibrationProfile(
                calibrated=False,
                ear_base_avg=round(default_base, 4),
                ear_base_left=round(default_base, 4),
                ear_base_right=round(default_base, 4),
                ear_threshold=round(self.default_threshold, 4),
                sample_count=count,
                timed_out=timed_out,
                status_message=f"INSUFFICIENT_SAMPLES ({count}/{self.min_samples})",
            )
            return self._profile

        base_l = self._estimate_base(self._ear_l)
        base_r = self._estimate_base(self._ear_r)
        base_avg = self._estimate_base(self._ear_avg)

        if self.cand.enable_reliability_check:
            arr = np.asarray(self._ear_avg, dtype=np.float64)
            iqr = float(np.percentile(arr, 75) - np.percentile(arr, 25))
            v_ratio = count / max(self._window_frames, 1)
            reasons = []
            if base_avg < self.cand.min_reliable_base_ear:
                reasons.append(f"LOW_BASE_EAR({base_avg:.3f})")
            if iqr > self.cand.max_reliable_iqr:
                reasons.append(f"UNSTABLE_IQR({iqr:.3f})")
            if v_ratio < self.cand.min_valid_ratio_in_window:
                reasons.append(f"LOW_VALID_RATIO({v_ratio:.2f})")
            if reasons:
                self.unreliable = True
                self.unreliable_reason = "|".join(reasons)
                self._profile = CalibrationProfile(
                    calibrated=False,
                    ear_base_avg=round(default_base, 4),
                    ear_base_left=round(default_base, 4),
                    ear_base_right=round(default_base, 4),
                    ear_threshold=round(self.default_threshold, 4),
                    sample_count=count,
                    timed_out=timed_out,
                    status_message=f"UNRELIABLE:{self.unreliable_reason}",
                )
                return self._profile

        thr = float(np.clip(base_avg * self.multiplier, 0.10, 0.40))
        self._profile = CalibrationProfile(
            calibrated=True,
            ear_base_avg=round(base_avg, 4),
            ear_base_left=round(base_l, 4),
            ear_base_right=round(base_r, 4),
            ear_threshold=round(thr, 4),
            sample_count=count,
            neutral_pitch_deg=round(float(np.median(self._pitch)), 2) if self._pitch else 0.0,
            neutral_yaw_deg=round(float(np.median(self._yaw)), 2) if self._yaw else 0.0,
            neutral_roll_deg=round(float(np.median(self._roll)), 2) if self._roll else 0.0,
            timed_out=False,
            status_message=f"OK base={base_avg:.3f} thr={thr:.3f}",
        )
        return self._profile


def eval_candidate_cross_dataset(
    cand: CalCandidateConfig,
    eb_vids: list[dict[str, Any]],
    nit_vids: list[dict[str, Any]],
) -> dict[str, Any]:
    cfg = BaselineConfig(enable_audio=False)
    h3a_cfg = HybridFusionConfig(
        policy="borderline_margin_aware",
        deep_ear_ratio=0.75,
        svm_open_veto_margin=0.25,
    )

    # --- 1. Eyeblink8 + Talking Face DEV ---
    eb_gt, eb_pr = [], []
    eb_cal_ok = 0
    eb_cal_durs = []
    eb_avail_frames = 0
    eb_total_frames = 0
    eb_gt_all = eb_gt_comp = eb_pred_b = eb_tp_all = eb_tp_comp = eb_fa = eb_sticky = 0
    eb_dur_min = 0.0
    eb_per_vid = []

    for vid in eb_vids:
        cal = CandidateCalibrator(cfg, cand)
        an = DriverTemporalAnalyzer(cfg, hybrid_fusion=HybridEyeStateFusion(h3a_cfg), hybrid_use_ear_blink=True)
        rows = vid["rows"]
        last_ts = float(rows[-1]["ts"])
        cal_end = 0.0
        gt_v, pr_v = [], []
        pred_blinks = []
        prev_ear_obs = 0.0
        in_ep = False
        ep_c = 0
        sticky_v = 0
        for r in rows:
            eb_total_frames += 1
            ts = float(r["ts"])
            sv = r["svm"]["R0_baseline_pad160"]
            hp = (r["p"], r["y"], r["r"]) if (r["p"] is not None and r["y"] is not None and r["r"] is not None) else None
            if not cal.is_finished:
                prof = cal.add_sample(ts, r["eL"], r["eR"], hp, sv["agg"], sv["m"])
                if prof is not None:
                    cal_end = ts
                    eb_cal_durs.append(ts - float(rows[0]["ts"]))
                    if prof.calibrated:
                        eb_cal_ok += 1
                    an.set_calibration(prof.ear_threshold, (prof.neutral_pitch_deg, prof.neutral_yaw_deg, prof.neutral_roll_deg))
                continue
            eb_avail_frames += 1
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
                    active_mode="hybrid",
                    svm_agg_label=sv["agg"],
                    svm_agg_margin=sv["m"],
                )
            )
            gt_v.append(r["gt"])
            pr_v.append(snap.eye_state)
            if r["gt"] == "OPEN" and snap.eye_state == "CLOSED" and snap.observed_closed_sec >= 0.6:
                sticky_v += 1
            if snap.event == "blink_detected":
                pred_blinks.append(TimeInterval(max(0.0, ts - max(0.025, prev_ear_obs)), ts, "blink"))
            prev_ear_obs = an._ear_observed_closed_sec
            if snap.alert_level >= 1 and not in_ep:
                in_ep = True
                ep_c += 1
            elif not an._in_alert_episode:
                in_ep = False
        dur_m = max((last_ts - cal_end) / 60.0, 1e-6)
        gt_bc = [TimeInterval(b[0], b[1], b[2]) for b in vid["gt_blinks_complete"] if b[0] >= cal_end]
        gt_ba = [TimeInterval(b[0], b[1], b[2]) for b in vid["gt_blinks_all"] if b[0] >= cal_end]
        mb_c = match_events(gt_bc, pred_blinks, tolerance_sec=BLINK_MATCH_TOLERANCE_SEC, duration_minutes=dur_m)
        mb_a = match_events(gt_ba, pred_blinks, tolerance_sec=BLINK_MATCH_TOLERANCE_SEC, duration_minutes=dur_m)
        eb_gt.extend(gt_v)
        eb_pr.extend(pr_v)
        eb_dur_min += dur_m
        eb_gt_comp += len(gt_bc)
        eb_gt_all += len(gt_ba)
        eb_pred_b += len(pred_blinks)
        eb_tp_comp += mb_c["matched_tp"]
        eb_tp_all += mb_a["matched_tp"]
        eb_fa += ep_c
        eb_sticky += sticky_v
        eb_per_vid.append({
            "session_id": vid["session_id"],
            "cal_ok": bool(cal._profile and cal._profile.calibrated),
            "cal_dur_s": round(cal_end - float(rows[0]["ts"]), 2),
            "cal_base": cal._profile.ear_base_avg if cal._profile else 0.0,
            "cal_thr": cal._profile.ear_threshold if cal._profile else 0.0,
            "resets": cal.resets_triggered,
            "unreliable_reason": cal.unreliable_reason,
            "fa_l1": ep_c,
        })

    eb_fm = compute_strict_frame_metrics(eb_gt, eb_pr)
    bp = eb_tp_all / eb_pred_b if eb_pred_b else 0.0
    br = eb_tp_all / eb_gt_all if eb_gt_all else 0.0
    bf1 = (2 * bp * br / (bp + br)) if (bp + br) else 0.0

    # --- 2. NITYMED + FL3D DEV ---
    nit_gt, nit_pr = [], []
    nit_cal_ok = 0
    nit_cal_durs = []
    nit_avail_frames = 0
    nit_total_frames = 0
    nit_p_gt = nit_p_tp = nit_p_miss = 0
    nit_fa_open = nit_fa_yawn = nit_fa_unk = 0
    nit_det_d, nit_rec_d = [], []
    nit_dur_min = 0.0
    nit_subj_gt: dict[str, list[str]] = {}
    nit_subj_pr: dict[str, list[str]] = {}
    nit_subj_p: dict[str, list[int]] = {}
    nit_per_vid = []

    for vid in nit_vids:
        cal = CandidateCalibrator(cfg, cand)
        an = DriverTemporalAnalyzer(cfg, hybrid_fusion=HybridEyeStateFusion(h3a_cfg), hybrid_use_ear_blink=True)
        rows = vid["rows"]
        last_ts = float(rows[-1]["ts"])
        cal_end = 0.0
        gt_v, pr_v = [], []
        alert_eps: list[tuple[TimeInterval, dict[str, int]]] = []
        ep_start = ep_last = None
        ep_ctx = {"open": 0, "closed": 0, "yawn": 0, "unk": 0}

        for r in rows:
            nit_total_frames += 1
            ts = float(r["ts"])
            sv = r["svm"]
            hp = (r["p"], r["y"], r["r"]) if (r["p"] is not None and r["y"] is not None and r["r"] is not None) else None
            if not cal.is_finished:
                prof = cal.add_sample(ts, r["eL"], r["eR"], hp, sv["agg"], sv["m"])
                if prof is not None:
                    cal_end = ts
                    nit_cal_durs.append(ts - float(rows[0]["ts"]))
                    if prof.calibrated:
                        nit_cal_ok += 1
                    an.set_calibration(prof.ear_threshold, (prof.neutral_pitch_deg, prof.neutral_yaw_deg, prof.neutral_roll_deg))
                continue
            nit_avail_frames += 1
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
                    active_mode="hybrid",
                    svm_agg_label=sv["agg"],
                    svm_agg_margin=sv["m"],
                )
            )
            gt_v.append(r["gt"])
            pr_v.append(snap.eye_state)
            if snap.alert_level >= 1:
                if ep_start is None:
                    ep_start = ts
                    ep_ctx = {"open": 0, "closed": 0, "yawn": 0, "unk": 0}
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
                alert_eps.append((TimeInterval(ep_start, ep_last or ts, "alert"), ep_ctx))
                ep_start = ep_last = None
        if ep_start is not None:
            alert_eps.append((TimeInterval(ep_start, ep_last or last_ts, "alert"), ep_ctx))

        if not cal.is_finished:
            prof = cal.finalize(timed_out=True)
            cal_end = last_ts
            nit_cal_durs.append(last_ts - float(rows[0]["ts"]))

        dur_m = max((last_ts - cal_end) / 60.0, 1e-6)
        # Note: evaluate against ALL 64 Dev events (events occurring during calibration count as missed
        # if calibration was still running! Keeps prolonged recall 100% honest with fixed denominator=64!)
        gt_p_all = [TimeInterval(p[0], p[1], p[2]) for p in vid["gt_prolonged"]]
        mp = match_prolonged_alerts(gt_p_all, [a[0] for a in alert_eps], tolerance_sec=0.50)

        fa_o = fa_y = fa_u = 0
        for a_int, ctx in alert_eps:
            if any((min(g.end_sec, a_int.end_sec) - max(g.start_sec, a_int.start_sec) > -0.50) for g in gt_p_all):
                continue
            if ctx["yawn"] > 0 and ctx["yawn"] >= ctx["open"]:
                fa_y += 1
            elif ctx["open"] > 0:
                fa_o += 1
            else:
                fa_u += 1

        subj = vid["subject_id"]
        nit_subj_gt.setdefault(subj, []).extend(gt_v)
        nit_subj_pr.setdefault(subj, []).extend(pr_v)
        nit_subj_p.setdefault(subj, [0, 0])
        nit_subj_p[subj][0] += mp["matched_tp"]
        nit_subj_p[subj][1] += mp["gt_events"]

        nit_gt.extend(gt_v)
        nit_pr.extend(pr_v)
        nit_dur_min += dur_m
        nit_p_gt += mp["gt_events"]
        nit_p_tp += mp["matched_tp"]
        nit_p_miss += mp["missed_events"]
        nit_fa_open += fa_o
        nit_fa_yawn += fa_y
        nit_fa_unk += fa_u
        nit_det_d.extend(mp["detection_delays"])
        nit_rec_d.extend(mp["recovery_delays"])

        vfm = compute_strict_frame_metrics(gt_v, pr_v)
        nit_per_vid.append({
            "session_id": vid["session_id"],
            "subject_id": subj,
            "cal_ok": bool(cal._profile and cal._profile.calibrated),
            "cal_dur_s": round(cal_end - float(rows[0]["ts"]), 2),
            "cal_base": cal._profile.ear_base_avg if cal._profile else 0.0,
            "cal_thr": cal._profile.ear_threshold if cal._profile else 0.0,
            "resets": cal.resets_triggered,
            "unreliable_reason": cal.unreliable_reason,
            "f1_pen": vfm["macro_f1_penalizing_unknown"],
            "p_tp": mp["matched_tp"],
            "p_gt": mp["gt_events"],
            "fa_open": fa_o,
            "fa_yawn": fa_y,
        })

    nit_fm = compute_strict_frame_metrics(nit_gt, nit_pr)
    nit_per_subj = []
    for subj in sorted(nit_subj_gt.keys()):
        sfm = compute_strict_frame_metrics(nit_subj_gt[subj], nit_subj_pr[subj])
        tp_s, gt_s = nit_subj_p[subj]
        nit_per_subj.append({
            "subject_id": subj,
            "f1_pen": sfm["macro_f1_penalizing_unknown"],
            "closed_rec_incl_unk": sfm["closed_recall_including_unknown"],
            "open_fpr": sfm["open_fpr_on_covered"],
            "p_tp": tp_s,
            "p_gt": gt_s,
        })

    return {
        "candidate": cand.name,
        "eyeblink8_tf_dev": {
            "cal_success_rate": round(eb_cal_ok / len(eb_vids), 4),
            "cal_dur_median_s": round(float(np.median(eb_cal_durs)), 2),
            "monitoring_availability": round(eb_avail_frames / max(eb_total_frames, 1), 4),
            "frame_metrics": eb_fm,
            "blink_f1": round(bf1, 4),
            "false_l1_total": eb_fa,
            "fa_per_min": round(eb_fa / max(eb_dur_min, 1e-6), 4),
            "sticky_closed": eb_sticky,
            "per_video": eb_per_vid,
        },
        "nitymed_fl3d_dev": {
            "cal_success_rate": round(nit_cal_ok / len(nit_vids), 4),
            "cal_dur_median_s": round(float(np.median(nit_cal_durs)), 2),
            "cal_dur_max_s": round(float(max(nit_cal_durs)), 2),
            "monitoring_availability": round(nit_avail_frames / max(nit_total_frames, 1), 4),
            "frame_metrics": nit_fm,
            "prolonged_gt_fixed_all": nit_p_gt,
            "prolonged_tp": nit_p_tp,
            "prolonged_missed": nit_p_miss,
            "prolonged_recall": round(nit_p_tp / max(nit_p_gt, 1), 4),
            "confirmed_open_fa": nit_fa_open,
            "confirmed_open_fa_per_min": round(nit_fa_open / max(nit_dur_min, 1e-6), 4),
            "yawning_context_alerts": nit_fa_yawn,
            "unlabeled_unknown_alerts": nit_fa_unk,
            "total_unmatched_alerts": nit_fa_open + nit_fa_yawn + nit_fa_unk,
            "det_delay_med_s": round(float(np.median(nit_det_d)), 3) if nit_det_d else None,
            "rec_delay_med_s": round(float(np.median(nit_rec_d)), 3) if nit_rec_d else None,
            "per_subject": nit_per_subj,
            "per_video": nit_per_vid,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark C0..C3 calibration candidates with frozen H3a on Dev.")
    parser.add_argument("--out", default="artifacts/evaluation/calibration_dev_experiments.json")
    args = parser.parse_args()

    assert verify_subject_disjoint_split()["disjoint_ok"]
    assert verify_nitymed_subject_disjoint_split()["disjoint_ok"]

    eb_cache = Path("data/external_rgb/cache")
    nit_cache = Path("data/external_rgb/cache_fl3d")
    eb_vids = [json.loads(sorted(eb_cache.glob(f"{s.session_id}_*_v1.json"))[0].read_text(encoding="utf-8")) for s in EXTERNAL_RGB_REGISTRY if s.split == "dev"]
    nit_vids = [json.loads(sorted(nit_cache.glob(f"{s.session_id}_*_v1.json"))[0].read_text(encoding="utf-8")) for s in NITYMED_FL3D_REGISTRY if s.split == "dev"]

    candidates = [
        CalCandidateConfig(name="C0_baseline_A3"),
        CalCandidateConfig(
            name="C1_geom_closure_reset_rel",
            ear_min_sample=0.10,
            enable_symmetry_and_pose_gate=True,
            enable_closure_interruption_reset=True,
            enable_reliability_check=True,
        ),
        CalCandidateConfig(
            name="C2_c1_plus_svm_soft_guard",
            ear_min_sample=0.10,
            enable_symmetry_and_pose_gate=True,
            enable_closure_interruption_reset=True,
            enable_svm_soft_guard=True,
            enable_reliability_check=True,
        ),
        CalCandidateConfig(
            name="C3_c2_plus_bimodal_upper",
            ear_min_sample=0.10,
            enable_symmetry_and_pose_gate=True,
            enable_closure_interruption_reset=True,
            enable_svm_soft_guard=True,
            enable_reliability_check=True,
            enable_bimodal_upper_mode=True,
        ),
    ]

    results = [eval_candidate_cross_dataset(c, eb_vids, nit_vids) for c in candidates]
    report = {
        "evaluated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "frozen_h3a_reference": "7d8afb1",
        "locked_tests_touched": False,
        "results": results,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("=== CROSS-DATASET DEV CALIBRATION BENCHMARK (WITH FROZEN H3a) ===")
    for r in results:
        eb = r["eyeblink8_tf_dev"]
        ni = r["nitymed_fl3d_dev"]
        s09 = [v for v in ni["per_video"] if v["session_id"] == "nit_s09_2793"][0]
        print(
            f"\n[{r['candidate']}]\n"
            f"  EB8+TF Dev  : cal_ok={eb['cal_success_rate']*100:5.1f}% dur={eb['cal_dur_median_s']}s avail={eb['monitoring_availability']*100:5.2f}% | "
            f"F1_pen={eb['frame_metrics']['macro_f1_penalizing_unknown']:.4f} C_Rec+U={eb['frame_metrics']['closed_recall_including_unknown']*100:5.2f}% "
            f"FPR={eb['frame_metrics']['open_fpr_on_covered']*100:4.2f}% BlkF1={eb['blink_f1']:.4f} FA={eb['false_l1_total']} Sticky={eb['sticky_closed']}\n"
            f"  NITYMED Dev : cal_ok={ni['cal_success_rate']*100:5.1f}% dur_med={ni['cal_dur_median_s']}s max={ni['cal_dur_max_s']}s avail={ni['monitoring_availability']*100:5.2f}% | "
            f"F1_pen={ni['frame_metrics']['macro_f1_penalizing_unknown']:.4f} C_Rec+U={ni['frame_metrics']['closed_recall_including_unknown']*100:5.2f}% "
            f"FPR={ni['frame_metrics']['open_fpr_on_covered']*100:4.2f}% P_Rec={ni['prolonged_tp']}/{ni['prolonged_gt_fixed_all']}({ni['prolonged_recall']*100:5.1f}%) "
            f"Miss={ni['prolonged_missed']} OpenFA={ni['confirmed_open_fa']}({ni['confirmed_open_fa_per_min']:.2f}/m) YawnA={ni['yawning_context_alerts']}\n"
            f"  nit_s09_2793: cal_ok={s09['cal_ok']} dur={s09['cal_dur_s']}s base={s09['cal_base']:.4f} thr={s09['cal_thr']:.4f} resets={s09['resets']} "
            f"F1_pen={s09['f1_pen']:.4f} P_Rec={s09['p_tp']}/{s09['p_gt']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
