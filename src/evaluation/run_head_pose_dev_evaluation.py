"""DMS-POSE-01 — Head Pose Angle Accuracy (AFLW2000-3D) & Dev Temporal Stability Evaluation.

Strictly separates:
1. Angle Error Evaluation on AFLW2000-3D (1,969 standard +/-99 deg real human faces):
   - Deterministic disjoint split (seed=42): 60% DEV (1,181 images) for Method A vs B
     comparison & selection; 40% HELD-OUT TEST (788 images) evaluated one-shot ONLY
     after selecting Method A (NEVER used for tuning).
   - Metrics: MAE, Median AE, p95 AE (pitch, yaw, roll, mean), Valid coverage,
     driving-range (|angle|<=35 deg) vs large-pose breakdown, and top failure cases.
2. Continuous Video Temporal Stability & Calibration Audit on Dev videos
   (Eyeblink8+Talking Face Dev 5 videos + NITYMED+FL3D Dev 25 videos):
   - Measures HeadPoseCalibrator reliability & candidate Yaw/Pitch/Duration stability
     on real talking/driving videos.
   - Because these videos lack head-pose event ground truth, Precision/Recall/F1 for
     distraction events are explicitly reported as NOT_VERIFIED (no fabricated GT!).
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import random
from typing import Any

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np
import scipy.io

from src.evaluation.external_rgb_adapter import EXTERNAL_RGB_REGISTRY
from src.evaluation.supplementary_rgb_adapter import NITYMED_FL3D_REGISTRY
from src.face_metrics import head_pose_angles as legacy_solvepnp
from src.head_pose import (
    HeadDistractionAnalyzer,
    HeadPoseCalibrator,
    HeadPoseConfig,
    HeadPoseMeasurement,
    extract_head_pose_from_matrix,
    extract_head_pose_solvepnp,
)


def _angle_stats(gt: np.ndarray, pred: np.ndarray, valid_mask: np.ndarray) -> dict[str, Any]:
    total = int(len(gt))
    n_valid = int(np.sum(valid_mask))
    if n_valid == 0:
        return {"total": total, "valid": 0, "valid_coverage": 0.0}
    err = np.abs(gt[valid_mask] - pred[valid_mask])  # (N, 3) -> pitch, yaw, roll
    out: dict[str, Any] = {
        "total": total,
        "valid": n_valid,
        "valid_coverage": round(n_valid / max(total, 1), 4),
    }
    maes = []
    for idx, axis in enumerate(("pitch", "yaw", "roll")):
        e = err[:, idx]
        mae = float(np.mean(e))
        maes.append(mae)
        out[f"{axis}_mae_deg"] = round(mae, 3)
        out[f"{axis}_median_ae_deg"] = round(float(np.median(e)), 3)
        out[f"{axis}_p95_ae_deg"] = round(float(np.percentile(e, 95)), 3)
    out["mean_mae_deg"] = round(float(np.mean(maes)), 3)
    return out


def run_aflw2000_benchmark(
    aflw_dir: Path,
    model_path: Path = Path("models/face_landmarker.task"),
    seed: int = 42,
) -> dict[str, Any]:
    """Evaluate Method A (transform_matrix) vs Method B (solvePnP) on AFLW2000-3D Dev & Test."""
    jpgs = sorted(aflw_dir.glob("*.jpg"))
    samples: list[tuple[Path, float, float, float]] = []
    excluded_extreme = 0
    for jp in jpgs:
        mp_file = jp.with_suffix(".mat")
        if not mp_file.is_file():
            continue
        mat = scipy.io.loadmat(str(mp_file))
        pp = mat["Pose_Para"][0]
        gp, gy, gr = math.degrees(float(pp[0])), math.degrees(float(pp[1])), math.degrees(float(pp[2]))
        if abs(gp) <= 99.0 and abs(gy) <= 99.0 and abs(gr) <= 99.0:
            samples.append((jp, gp, gy, gr))
        else:
            excluded_extreme += 1

    # Deterministic 60% Dev / 40% Held-out Test split
    idx = list(range(len(samples)))
    rng = random.Random(seed)
    rng.shuffle(idx)
    n_dev = int(round(0.60 * len(samples)))
    dev_set = set(idx[:n_dev])

    opts = mp_vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=mp_vision.RunningMode.IMAGE,
        num_faces=1,
        min_face_detection_confidence=0.5,
        output_facial_transformation_matrixes=True,
    )

    splits: dict[str, dict[str, Any]] = {
        "dev": {"gt": [], "a": [], "a_ok": [], "b": [], "b_ok": [], "b_leg": [], "b_leg_ok": [], "names": [], "driving_mask": []},
        "test": {"gt": [], "a": [], "a_ok": [], "b": [], "b_ok": [], "b_leg": [], "b_leg_ok": [], "names": [], "driving_mask": []},
    }

    with mp_vision.FaceLandmarker.create_from_options(opts) as fl:
        for i, (jp, gp, gy, gr) in enumerate(samples):
            sp = splits["dev" if i in dev_set else "test"]
            sp["gt"].append((gp, gy, gr))
            sp["names"].append(jp.name)
            sp["driving_mask"].append(abs(gp) <= 35.0 and abs(gy) <= 35.0 and abs(gr) <= 35.0)

            bgr = cv2.imread(str(jp))
            if bgr is None:
                for k, okk in (("a", "a_ok"), ("b", "b_ok"), ("b_leg", "b_leg_ok")):
                    sp[k].append((0.0, 0.0, 0.0))
                    sp[okk].append(False)
                continue

            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            res = fl.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
            if not res.face_landmarks or not res.facial_transformation_matrixes:
                for k, okk in (("a", "a_ok"), ("b", "b_ok"), ("b_leg", "b_leg_ok")):
                    sp[k].append((0.0, 0.0, 0.0))
                    sp[okk].append(False)
                continue

            lm = res.face_landmarks[0]
            tmat = np.asarray(res.facial_transformation_matrixes[0], dtype=np.float64)
            ma = extract_head_pose_from_matrix(tmat)
            mb = extract_head_pose_solvepnp(lm, bgr.shape[1], bgr.shape[0])
            mleg = legacy_solvepnp(lm, bgr.shape[1], bgr.shape[0])

            sp["a"].append((ma.pitch_deg, ma.yaw_deg, ma.roll_deg) if ma.valid else (0.0, 0.0, 0.0))
            sp["a_ok"].append(bool(ma.valid))
            sp["b"].append((mb.pitch_deg, mb.yaw_deg, mb.roll_deg) if mb.valid else (0.0, 0.0, 0.0))
            sp["b_ok"].append(bool(mb.valid))
            sp["b_leg"].append(mleg if mleg is not None else (0.0, 0.0, 0.0))
            sp["b_leg_ok"].append(mleg is not None)

    out: dict[str, Any] = {
        "dataset": "AFLW2000-3D (Zhu et al., CVPR 2016)",
        "total_images": len(jpgs),
        "standard_pm99_images": len(samples),
        "excluded_gt_outside_pm99": excluded_extreme,
        "split_seed": seed,
        "dev_count": len(splits["dev"]["gt"]),
        "test_count": len(splits["test"]["gt"]),
    }

    for sp_name, sp in splits.items():
        gt = np.asarray(sp["gt"], dtype=np.float64)
        drv = np.asarray(sp["driving_mask"], dtype=bool)
        ma = np.asarray(sp["a"], dtype=np.float64)
        ma_ok = np.asarray(sp["a_ok"], dtype=bool)
        mb = np.asarray(sp["b"], dtype=np.float64)
        mb_ok = np.asarray(sp["b_ok"], dtype=bool)
        mleg = np.asarray(sp["b_leg"], dtype=np.float64)
        mleg_ok = np.asarray(sp["b_leg_ok"], dtype=bool)

        # Top failure cases for Method A
        valid_idx = np.where(ma_ok)[0]
        mean_errs = np.mean(np.abs(gt[valid_idx] - ma[valid_idx]), axis=1)
        worst_order = valid_idx[np.argsort(mean_errs)[::-1][:8]]
        failures = [
            {
                "image": sp["names"][int(wi)],
                "gt_deg": [round(float(v), 1) for v in gt[wi]],
                "pred_a_deg": [round(float(v), 1) for v in ma[wi]],
                "abs_err_deg": [round(float(v), 1) for v in np.abs(gt[wi] - ma[wi])],
            }
            for wi in worst_order
        ]

        out[sp_name] = {
            "method_A_transform_matrix_all": _angle_stats(gt, ma, ma_ok),
            "method_A_transform_matrix_driving_pm35": _angle_stats(gt[drv], ma[drv], ma_ok[drv]),
            "method_B_solvepnp_fixed_all": _angle_stats(gt, mb, mb_ok),
            "method_B_solvepnp_fixed_driving_pm35": _angle_stats(gt[drv], mb[drv], mb_ok[drv]),
            "method_B_legacy_solvepnp_all": _angle_stats(gt, mleg, mleg_ok),
            "method_A_top_failure_cases": failures,
        }
    return out


def run_dev_video_stability_sweep(ext_root: Path = Path("data/external_rgb")) -> dict[str, Any]:
    """Evaluate HeadPoseCalibrator & distraction candidate thresholds on 30 Dev videos (unlabeled)."""
    eb_cache = ext_root / "cache"
    nit_cache = ext_root / "cache_fl3d"
    eb_vids = [json.loads(sorted(eb_cache.glob(f"{s.session_id}_*_v1.json"))[0].read_text(encoding="utf-8")) for s in EXTERNAL_RGB_REGISTRY if s.split == "dev"]
    nit_vids = [json.loads(sorted(nit_cache.glob(f"{s.session_id}_*_v1.json"))[0].read_text(encoding="utf-8")) for s in NITYMED_FL3D_REGISTRY if s.split == "dev"]

    candidates = [
        ("P0_strict_y20_p15_d1p5", HeadPoseConfig(enable_warning=True, yaw_threshold_deg=20.0, pitch_down_threshold_deg=15.0, pitch_up_threshold_deg=20.0, distraction_duration_sec=1.5)),
        ("P1_balanced_y25_p18_d2p0", HeadPoseConfig(enable_warning=True, yaw_threshold_deg=25.0, pitch_down_threshold_deg=18.0, pitch_up_threshold_deg=22.0, distraction_duration_sec=2.0)),
        ("P2_moderate_y30_p20_d2p0", HeadPoseConfig(enable_warning=True, yaw_threshold_deg=30.0, pitch_down_threshold_deg=20.0, pitch_up_threshold_deg=24.0, distraction_duration_sec=2.0)),
        ("P3_conservative_y35_p25_d2p5", HeadPoseConfig(enable_warning=True, yaw_threshold_deg=35.0, pitch_down_threshold_deg=25.0, pitch_up_threshold_deg=25.0, distraction_duration_sec=2.5)),
    ]

    sweep_results = []
    for cname, cfg in candidates:
        res_entry: dict[str, Any] = {"candidate": cname, "yaw_thr": cfg.yaw_threshold_deg, "pitch_down_thr": cfg.pitch_down_threshold_deg, "dur_sec": cfg.distraction_duration_sec}
        for grp_name, vids in (("eyeblink8_tf_dev", eb_vids), ("nitymed_fl3d_dev", nit_vids)):
            cal_ok = 0
            cal_unrel = 0
            episodes = 0
            dist_frames = 0
            tilt_frames = 0
            mon_frames = 0
            dur_min = 0.0
            for v in vids:
                cal = HeadPoseCalibrator(cfg)
                an = HeadDistractionAnalyzer(cfg)
                rows = v["rows"]
                cal_end = float(rows[0]["ts"])
                for r in rows:
                    ts = float(r["ts"])
                    # Cached p, y, r came from old face_metrics.head_pose_from_transform_matrix (= -canonical)
                    if r["face"] and r["p"] is not None and r["y"] is not None and r["r"] is not None:
                        meas = HeadPoseMeasurement(
                            pitch_deg=-float(r["p"]),
                            yaw_deg=-float(r["y"]),
                            roll_deg=-float(r["r"]),
                            valid=True,
                            source="transform_matrix",
                            reason_code="OK",
                        )
                    else:
                        meas = HeadPoseMeasurement(None, None, None, False, "none", "NO_FACE")
                    if not cal.is_finished:
                        prof = cal.add_sample(ts, meas)
                        an.update(ts, meas, calibrating=True)
                        if prof is not None:
                            cal_end = ts
                            an.set_calibration(prof)
                            if prof.calibrated:
                                cal_ok += 1
                            else:
                                cal_unrel += 1
                        continue
                    snap = an.update(ts, meas, calibrating=False)
                    mon_frames += 1
                    if snap.distraction_active:
                        dist_frames += 1
                    if snap.head_orientation == "HEAD_TILT":
                        tilt_frames += 1
                if not cal.is_finished:
                    prof = cal.finalize(timed_out=True)
                    an.set_calibration(prof)
                    cal_unrel += 1
                episodes += an._episode_count
                dur_min += max((float(rows[-1]["ts"]) - cal_end) / 60.0, 1e-6)
            res_entry[grp_name] = {
                "videos": len(vids),
                "cal_ok_rate": round(cal_ok / len(vids), 4),
                "cal_unreliable_or_insuff": cal_unrel,
                "distraction_episodes": episodes,
                "episodes_per_min": round(episodes / max(dur_min, 1e-6), 4),
                "distraction_frame_pct": round(dist_frames / max(mon_frames, 1) * 100.0, 2),
                "head_tilt_frame_pct": round(tilt_frames / max(mon_frames, 1) * 100.0, 2),
                "monitored_minutes": round(dur_min, 2),
            }
        sweep_results.append(res_entry)
    return {
        "note": "Unlabeled for head-pose events; measures neutral calibration reliability and alert rate on normal driving/talking Dev videos. Event Precision/Recall/F1 = NOT_VERIFIED.",
        "candidates": sweep_results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="DMS-POSE-01 Head Pose Dev & Held-Out Angle Evaluation.")
    parser.add_argument("--out", default="artifacts/evaluation/head_pose_evaluation.json")
    args = parser.parse_args()

    print("=== [1/2] AFLW2000-3D ANGLE ACCURACY BENCHMARK (METHOD A vs METHOD B) ===")
    aflw_res = run_aflw2000_benchmark(Path("data/external_rgb/aflw2000_3d/AFLW2000"))
    for sp in ("dev", "test"):
        d = aflw_res[sp]
        print(f"\n[{sp.upper()} SPLIT | n={aflw_res[sp + '_count']}]")
        for key in ("method_A_transform_matrix_all", "method_A_transform_matrix_driving_pm35", "method_B_solvepnp_fixed_all", "method_B_solvepnp_fixed_driving_pm35", "method_B_legacy_solvepnp_all"):
            s = d[key]
            if s.get("valid", 0) == 0:
                print(f"  {key:40s} | Cov=  0.0% (no valid samples)")
                continue
            print(
                f"  {key:40s} | Cov={s['valid_coverage']*100:5.1f}% | "
                f"MAE(P/Y/R)={s['pitch_mae_deg']:5.2f}/{s['yaw_mae_deg']:5.2f}/{s['roll_mae_deg']:5.2f} "
                f"Mean={s['mean_mae_deg']:5.2f} | Med(P/Y/R)={s['pitch_median_ae_deg']:4.2f}/{s['yaw_median_ae_deg']:4.2f}/{s['roll_median_ae_deg']:4.2f} "
                f"| p95(P/Y/R)={s['pitch_p95_ae_deg']:5.1f}/{s['yaw_p95_ae_deg']:5.1f}/{s['roll_p95_ae_deg']:5.1f}"
            )

    print("\n=== [2/2] DEV VIDEO TEMPORAL STABILITY & CALIBRATION SWEEP (30 DEV VIDEOS) ===")
    stab_res = run_dev_video_stability_sweep()
    for c in stab_res["candidates"]:
        eb = c["eyeblink8_tf_dev"]
        ni = c["nitymed_fl3d_dev"]
        print(
            f"  {c['candidate']:28s} | EB8+TF: CalOK={eb['cal_ok_rate']*100:5.1f}% Ep={eb['distraction_episodes']:2d}({eb['episodes_per_min']:.2f}/m) Tilt={eb['head_tilt_frame_pct']:.2f}% "
            f"| NITYMED: CalOK={ni['cal_ok_rate']*100:5.1f}% Ep={ni['distraction_episodes']:2d}({ni['episodes_per_min']:.2f}/m) Tilt={ni['head_tilt_frame_pct']:.2f}%"
        )

    payload = {
        "evaluated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "aflw2000_3d_angle_benchmark": aflw_res,
        "dev_video_temporal_stability": stab_res,
        "event_level_metrics_status": {
            "precision_recall_f1_on_real_video": "NOT_VERIFIED (no public continuous RGB video dataset with verified head-pose distraction event GT accessible without gated academic registration)",
            "synthetic_temporal_logic": "VERIFIED via deterministic regression tests in tests/test_dms_pose_01.py",
        },
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
