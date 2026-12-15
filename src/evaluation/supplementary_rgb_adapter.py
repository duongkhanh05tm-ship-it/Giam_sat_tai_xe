"""Adapters & subject-disjoint registries for supplementary RGB datasets (DMS-HYBRID-02).

Datasets covered (stored locally under gitignored data/external_rgb/, NEVER redistributed):
1. NITYMED (Nikos Petrellis, CC BY / CC BY-ND 4.0) + FL3D frame labels (Matjaz Muc, CC BY-SA 4.0):
   - Modality: RGB_NIGHT_REAL_CAR (1280x720 @ 25 FPS continuous real moving-car dashboard videos).
   - Verified 0-based frame alignment (template match 0.99914 at exact frame_id).
   - Verified label semantics:
       * 'alert'      -> OPEN (normal driving, eyes open; blink frames excluded from FL3D JSON)
       * 'microsleep' -> CLOSED (eyes closed during microsleep episodes; 134 runs >= 1.2s across 44 videos)
       * 'yawning'    -> UNKNOWN for binary eye-state + explicit 'yawning' context slice (visually verified
                         that some drivers keep eyes open and some close eyes while yawning)
       * unlabeled    -> UNKNOWN
   - Visually verified 19 distinct drivers (NIT_S01..NIT_S19), split strictly subject-disjoint into
     DEV (11 subjects, 25 videos, 82 prolonged >=1.2s events, incl. 2 glasses subjects) and
     HELD-OUT TEST (8 unseen subjects, 19 videos, 52 prolonged >=1.2s events, incl. 1 glasses subject).

2. Simuletic DMS Free Sample (CC BY-NC-SA 4.0):
   - Modality: RGB_SYNTHETIC (6 short sequences, 168 frames, dt ~ 0.209s).
   - Supplementary synthetic evaluation ONLY; NEVER merged with real human metrics.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Any

from src.evaluation.rgb_eval import TimeInterval


@dataclass(frozen=True)
class SupplementaryVideoSpec:
    session_id: str
    dataset: str
    modality: str          # "RGB_NIGHT_REAL_CAR"
    subject_id: str
    split: str             # "dev" | "test"
    glasses: bool
    category: str          # "Microsleep" | "Yawning"
    rel_video_path: str    # Relative to data/external_rgb/
    rel_json_path: str     # Relative to data/external_rgb/


# Visually verified 19-subject grouping across all 44 FL3D-annotated NITYMED 720p videos.
# ZERO subject overlap between dev (11 subjects) and test (8 unseen subjects).
NITYMED_FL3D_REGISTRY: tuple[SupplementaryVideoSpec, ...] = (
    # --- DEV SPLIT (11 subjects, 25 videos, 82 prolonged >=1.2s events) ---
    SupplementaryVideoSpec("nit_s01_2751", "NITYMED_FL3D", "RGB_NIGHT_REAL_CAR", "NIT_S01", "dev", False, "Microsleep", "nitymed/DSM_Dataset-HDTV720/Microsleep/Male/HDTV720/P1042751_720.mp4", "fl3d/classification_frames/P1042751_720/annotations_final.json"),
    SupplementaryVideoSpec("nit_s02_2756", "NITYMED_FL3D", "RGB_NIGHT_REAL_CAR", "NIT_S02", "dev", False, "Microsleep", "nitymed/DSM_Dataset-HDTV720/Microsleep/Male/HDTV720/P1042756_720.mp4", "fl3d/classification_frames/P1042756_720/annotations_final.json"),
    SupplementaryVideoSpec("nit_s03_2757", "NITYMED_FL3D", "RGB_NIGHT_REAL_CAR", "NIT_S03", "dev", False, "Microsleep", "nitymed/DSM_Dataset-HDTV720/Microsleep/Male/HDTV720/P1042757_720.mp4", "fl3d/classification_frames/P1042757_720/annotations_final.json"),
    SupplementaryVideoSpec("nit_s05_2767", "NITYMED_FL3D", "RGB_NIGHT_REAL_CAR", "NIT_S05", "dev", True, "Microsleep", "nitymed/DSM_Dataset-HDTV720/Microsleep/Male/HDTV720/P1042767_720.mp4", "fl3d/classification_frames/P1042767_720/annotations_final.json"),
    SupplementaryVideoSpec("nit_s07_2777", "NITYMED_FL3D", "RGB_NIGHT_REAL_CAR", "NIT_S07", "dev", False, "Microsleep", "nitymed/DSM_Dataset-HDTV720/Yawning/Female/HDTV720/P1042777_720.mp4", "fl3d/classification_frames/P1042777_720/annotations_final.json"),
    SupplementaryVideoSpec("nit_s07_2780", "NITYMED_FL3D", "RGB_NIGHT_REAL_CAR", "NIT_S07", "dev", False, "Yawning", "nitymed/DSM_Dataset-HDTV720/Yawning/Female/HDTV720/P1042780_720.mp4", "fl3d/classification_frames/P1042780_720/annotations_final.json"),
    SupplementaryVideoSpec("nit_s08_2787", "NITYMED_FL3D", "RGB_NIGHT_REAL_CAR", "NIT_S08", "dev", False, "Microsleep", "nitymed/DSM_Dataset-HDTV720/Microsleep/Female/HDTV720/P1042787_720.mp4", "fl3d/classification_frames/P1042787_720/annotations_final.json"),
    SupplementaryVideoSpec("nit_s09_2793", "NITYMED_FL3D", "RGB_NIGHT_REAL_CAR", "NIT_S09", "dev", False, "Microsleep", "nitymed/DSM_Dataset-HDTV720/Microsleep/Male/HDTV720/P1042793_720.mp4", "fl3d/classification_frames/P1042793_720/annotations_final.json"),
    SupplementaryVideoSpec("nit_s11_3066", "NITYMED_FL3D", "RGB_NIGHT_REAL_CAR", "NIT_S11", "dev", False, "Yawning", "nitymed/DSM_Dataset-HDTV720/Yawning/Female/HDTV720/P1043066_720.mp4", "fl3d/classification_frames/P1043066_720/annotations_final.json"),
    SupplementaryVideoSpec("nit_s11_3067", "NITYMED_FL3D", "RGB_NIGHT_REAL_CAR", "NIT_S11", "dev", False, "Microsleep", "nitymed/DSM_Dataset-HDTV720/Microsleep/Female/HDTV720/P1043067_720.mp4", "fl3d/classification_frames/P1043067_720/annotations_final.json"),
    SupplementaryVideoSpec("nit_s13_3075", "NITYMED_FL3D", "RGB_NIGHT_REAL_CAR", "NIT_S13", "dev", True, "Microsleep", "nitymed/DSM_Dataset-HDTV720/Microsleep/Male/HDTV720/P1043075_720.mp4", "fl3d/classification_frames/P1043075_720/annotations_final.json"),
    SupplementaryVideoSpec("nit_s13_3076", "NITYMED_FL3D", "RGB_NIGHT_REAL_CAR", "NIT_S13", "dev", True, "Yawning", "nitymed/DSM_Dataset-HDTV720/Yawning/Male/HDTV720/P1043076_720.mp4", "fl3d/classification_frames/P1043076_720/annotations_final.json"),
    SupplementaryVideoSpec("nit_s13_3078", "NITYMED_FL3D", "RGB_NIGHT_REAL_CAR", "NIT_S13", "dev", True, "Yawning", "nitymed/DSM_Dataset-HDTV720/Yawning/Male/HDTV720/P1043078_720.mp4", "fl3d/classification_frames/P1043078_720/annotations_final.json"),
    SupplementaryVideoSpec("nit_s13_3079", "NITYMED_FL3D", "RGB_NIGHT_REAL_CAR", "NIT_S13", "dev", True, "Yawning", "nitymed/DSM_Dataset-HDTV720/Yawning/Male/HDTV720/P1043079_720.mp4", "fl3d/classification_frames/P1043079_720/annotations_final.json"),
    SupplementaryVideoSpec("nit_s13_3080", "NITYMED_FL3D", "RGB_NIGHT_REAL_CAR", "NIT_S13", "dev", True, "Yawning", "nitymed/DSM_Dataset-HDTV720/Yawning/Male/HDTV720/P1043080_720.mp4", "fl3d/classification_frames/P1043080_720/annotations_final.json"),
    SupplementaryVideoSpec("nit_s13_3081", "NITYMED_FL3D", "RGB_NIGHT_REAL_CAR", "NIT_S13", "dev", True, "Yawning", "nitymed/DSM_Dataset-HDTV720/Yawning/Male/HDTV720/P1043081_720.mp4", "fl3d/classification_frames/P1043081_720/annotations_final.json"),
    SupplementaryVideoSpec("nit_s14_3086", "NITYMED_FL3D", "RGB_NIGHT_REAL_CAR", "NIT_S14", "dev", False, "Yawning", "nitymed/DSM_Dataset-HDTV720/Yawning/Female/HDTV720/P1043086_720.mp4", "fl3d/classification_frames/P1043086_720/annotations_final.json"),
    SupplementaryVideoSpec("nit_s14_3087", "NITYMED_FL3D", "RGB_NIGHT_REAL_CAR", "NIT_S14", "dev", False, "Yawning", "nitymed/DSM_Dataset-HDTV720/Yawning/Female/HDTV720/P1043087_720.mp4", "fl3d/classification_frames/P1043087_720/annotations_final.json"),
    SupplementaryVideoSpec("nit_s17_3115", "NITYMED_FL3D", "RGB_NIGHT_REAL_CAR", "NIT_S17", "dev", False, "Microsleep", "nitymed/DSM_Dataset-HDTV720/Microsleep/Female/HDTV720/P1043115_720.mp4", "fl3d/classification_frames/P1043115_720/annotations_final.json"),
    SupplementaryVideoSpec("nit_s17_3116", "NITYMED_FL3D", "RGB_NIGHT_REAL_CAR", "NIT_S17", "dev", False, "Yawning", "nitymed/DSM_Dataset-HDTV720/Yawning/Female/HDTV720/P1043116_720.mp4", "fl3d/classification_frames/P1043116_720/annotations_final.json"),
    SupplementaryVideoSpec("nit_s17_3117", "NITYMED_FL3D", "RGB_NIGHT_REAL_CAR", "NIT_S17", "dev", False, "Yawning", "nitymed/DSM_Dataset-HDTV720/Yawning/Female/HDTV720/P1043117_720.mp4", "fl3d/classification_frames/P1043117_720/annotations_final.json"),
    SupplementaryVideoSpec("nit_s17_3118", "NITYMED_FL3D", "RGB_NIGHT_REAL_CAR", "NIT_S17", "dev", False, "Yawning", "nitymed/DSM_Dataset-HDTV720/Yawning/Female/HDTV720/P1043118_720.mp4", "fl3d/classification_frames/P1043118_720/annotations_final.json"),
    SupplementaryVideoSpec("nit_s17_3119", "NITYMED_FL3D", "RGB_NIGHT_REAL_CAR", "NIT_S17", "dev", False, "Yawning", "nitymed/DSM_Dataset-HDTV720/Yawning/Female/HDTV720/P1043119_720.mp4", "fl3d/classification_frames/P1043119_720/annotations_final.json"),
    SupplementaryVideoSpec("nit_s17_3120", "NITYMED_FL3D", "RGB_NIGHT_REAL_CAR", "NIT_S17", "dev", False, "Yawning", "nitymed/DSM_Dataset-HDTV720/Yawning/Female/HDTV720/P1043120_720.mp4", "fl3d/classification_frames/P1043120_720/annotations_final.json"),
    SupplementaryVideoSpec("nit_s17_3121", "NITYMED_FL3D", "RGB_NIGHT_REAL_CAR", "NIT_S17", "dev", False, "Yawning", "nitymed/DSM_Dataset-HDTV720/Yawning/Female/HDTV720/P1043121_720.mp4", "fl3d/classification_frames/P1043121_720/annotations_final.json"),
    # --- HELD-OUT TEST SPLIT (8 unseen subjects, 19 videos, 52 prolonged >=1.2s events) ---
    SupplementaryVideoSpec("nit_s04_2762", "NITYMED_FL3D", "RGB_NIGHT_REAL_CAR", "NIT_S04", "test", False, "Microsleep", "nitymed/DSM_Dataset-HDTV720/Microsleep/Male/HDTV720/P1042762_720.mp4", "fl3d/classification_frames/P1042762_720/annotations_final.json"),
    SupplementaryVideoSpec("nit_s06_2772", "NITYMED_FL3D", "RGB_NIGHT_REAL_CAR", "NIT_S06", "test", True, "Microsleep", "nitymed/DSM_Dataset-HDTV720/Microsleep/Male/HDTV720/P1042772_720.mp4", "fl3d/classification_frames/P1042772_720/annotations_final.json"),
    SupplementaryVideoSpec("nit_s10_2797", "NITYMED_FL3D", "RGB_NIGHT_REAL_CAR", "NIT_S10", "test", False, "Microsleep", "nitymed/DSM_Dataset-HDTV720/Microsleep/Male/HDTV720/P1042797_720.mp4", "fl3d/classification_frames/P1042797_720/annotations_final.json"),
    SupplementaryVideoSpec("nit_s12_3068", "NITYMED_FL3D", "RGB_NIGHT_REAL_CAR", "NIT_S12", "test", False, "Microsleep", "nitymed/DSM_Dataset-HDTV720/Microsleep/Female/HDTV720/P1043068_720.mp4", "fl3d/classification_frames/P1043068_720/annotations_final.json"),
    SupplementaryVideoSpec("nit_s15_3089", "NITYMED_FL3D", "RGB_NIGHT_REAL_CAR", "NIT_S15", "test", False, "Microsleep", "nitymed/DSM_Dataset-HDTV720/Microsleep/Female/HDTV720/P1043089_720.mp4", "fl3d/classification_frames/P1043089_720/annotations_final.json"),
    SupplementaryVideoSpec("nit_s16_3106", "NITYMED_FL3D", "RGB_NIGHT_REAL_CAR", "NIT_S16", "test", False, "Microsleep", "nitymed/DSM_Dataset-HDTV720/Microsleep/Female/HDTV720/P1043106_720.mp4", "fl3d/classification_frames/P1043106_720/annotations_final.json"),
    SupplementaryVideoSpec("nit_s18_3122", "NITYMED_FL3D", "RGB_NIGHT_REAL_CAR", "NIT_S18", "test", False, "Microsleep", "nitymed/DSM_Dataset-HDTV720/Microsleep/Male/HDTV720/P1043122_720.mp4", "fl3d/classification_frames/P1043122_720/annotations_final.json"),
    SupplementaryVideoSpec("nit_s18_3123", "NITYMED_FL3D", "RGB_NIGHT_REAL_CAR", "NIT_S18", "test", False, "Yawning", "nitymed/DSM_Dataset-HDTV720/Yawning/Male/HDTV720/P1043123_720.mp4", "fl3d/classification_frames/P1043123_720/annotations_final.json"),
    SupplementaryVideoSpec("nit_s18_3124", "NITYMED_FL3D", "RGB_NIGHT_REAL_CAR", "NIT_S18", "test", False, "Yawning", "nitymed/DSM_Dataset-HDTV720/Yawning/Male/HDTV720/P1043124_720.mp4", "fl3d/classification_frames/P1043124_720/annotations_final.json"),
    SupplementaryVideoSpec("nit_s18_3125", "NITYMED_FL3D", "RGB_NIGHT_REAL_CAR", "NIT_S18", "test", False, "Yawning", "nitymed/DSM_Dataset-HDTV720/Yawning/Male/HDTV720/P1043125_720.mp4", "fl3d/classification_frames/P1043125_720/annotations_final.json"),
    SupplementaryVideoSpec("nit_s18_3126", "NITYMED_FL3D", "RGB_NIGHT_REAL_CAR", "NIT_S18", "test", False, "Yawning", "nitymed/DSM_Dataset-HDTV720/Yawning/Male/HDTV720/P1043126_720.mp4", "fl3d/classification_frames/P1043126_720/annotations_final.json"),
    SupplementaryVideoSpec("nit_s18_3127", "NITYMED_FL3D", "RGB_NIGHT_REAL_CAR", "NIT_S18", "test", False, "Yawning", "nitymed/DSM_Dataset-HDTV720/Yawning/Male/HDTV720/P1043127_720.mp4", "fl3d/classification_frames/P1043127_720/annotations_final.json"),
    SupplementaryVideoSpec("nit_s18_3128", "NITYMED_FL3D", "RGB_NIGHT_REAL_CAR", "NIT_S18", "test", False, "Yawning", "nitymed/DSM_Dataset-HDTV720/Yawning/Male/HDTV720/P1043128_720.mp4", "fl3d/classification_frames/P1043128_720/annotations_final.json"),
    SupplementaryVideoSpec("nit_s19_3130", "NITYMED_FL3D", "RGB_NIGHT_REAL_CAR", "NIT_S19", "test", False, "Yawning", "nitymed/DSM_Dataset-HDTV720/Yawning/Female/HDTV720/P1043130_720.mp4", "fl3d/classification_frames/P1043130_720/annotations_final.json"),
    SupplementaryVideoSpec("nit_s19_3131", "NITYMED_FL3D", "RGB_NIGHT_REAL_CAR", "NIT_S19", "test", False, "Yawning", "nitymed/DSM_Dataset-HDTV720/Yawning/Female/HDTV720/P1043131_720.mp4", "fl3d/classification_frames/P1043131_720/annotations_final.json"),
    SupplementaryVideoSpec("nit_s19_3132", "NITYMED_FL3D", "RGB_NIGHT_REAL_CAR", "NIT_S19", "test", False, "Yawning", "nitymed/DSM_Dataset-HDTV720/Yawning/Female/HDTV720/P1043132_720.mp4", "fl3d/classification_frames/P1043132_720/annotations_final.json"),
    SupplementaryVideoSpec("nit_s19_3133", "NITYMED_FL3D", "RGB_NIGHT_REAL_CAR", "NIT_S19", "test", False, "Yawning", "nitymed/DSM_Dataset-HDTV720/Yawning/Female/HDTV720/P1043133_720.mp4", "fl3d/classification_frames/P1043133_720/annotations_final.json"),
    SupplementaryVideoSpec("nit_s19_3134", "NITYMED_FL3D", "RGB_NIGHT_REAL_CAR", "NIT_S19", "test", False, "Yawning", "nitymed/DSM_Dataset-HDTV720/Yawning/Female/HDTV720/P1043134_720.mp4", "fl3d/classification_frames/P1043134_720/annotations_final.json"),
    SupplementaryVideoSpec("nit_s19_3135", "NITYMED_FL3D", "RGB_NIGHT_REAL_CAR", "NIT_S19", "test", False, "Yawning", "nitymed/DSM_Dataset-HDTV720/Yawning/Female/HDTV720/P1043135_720.mp4", "fl3d/classification_frames/P1043135_720/annotations_final.json"),
)


def verify_nitymed_subject_disjoint_split() -> dict[str, Any]:
    dev_subjs = sorted({s.subject_id for s in NITYMED_FL3D_REGISTRY if s.split == "dev"})
    test_subjs = sorted({s.subject_id for s in NITYMED_FL3D_REGISTRY if s.split == "test"})
    overlap = sorted(set(dev_subjs) & set(test_subjs))
    return {
        "dev_subjects": dev_subjs,
        "test_subjects": test_subjs,
        "dev_video_count": sum(1 for s in NITYMED_FL3D_REGISTRY if s.split == "dev"),
        "test_video_count": sum(1 for s in NITYMED_FL3D_REGISTRY if s.split == "test"),
        "subject_overlap": overlap,
        "disjoint_ok": len(overlap) == 0,
    }


@dataclass
class ParsedFL3DAnnotations:
    frame_eye_states: dict[int, str]        # fid -> "OPEN" | "CLOSED" | "UNKNOWN"
    yawning_frames: set[int]                # fid set labeled "yawning" (context slice)
    prolonged_closure_events: list[TimeInterval]  # contiguous microsleep runs >= 1.2s
    yawning_events: list[TimeInterval]
    counts: dict[str, int]


def parse_fl3d_video_annotations(
    json_path: Path,
    *,
    fps: float = 25.0,
    prolonged_min_sec: float = 1.2,
    max_frame_gap: int = 2,
) -> ParsedFL3DAnnotations:
    """Parse one FL3D annotations_final.json into eye-state GT, yawning context, and >=1.2s events."""
    raw = json.loads(json_path.read_text(encoding="utf-8"))
    frame_eye_states: dict[int, str] = {}
    yawning_frames: set[int] = set()
    ms_fids: list[int] = []
    yw_fids: list[int] = []
    counts = {"alert_open": 0, "microsleep_closed": 0, "yawning_context": 0, "other_unknown": 0}

    for k, v in raw.items():
        m = re.search(r"frame(\d+)", str(k))
        if not m:
            continue
        fid = int(m.group(1))
        st = str(v.get("driver_state", "")).strip().lower() if isinstance(v, dict) else ""
        if st == "alert":
            frame_eye_states[fid] = "OPEN"
            counts["alert_open"] += 1
        elif st == "microsleep":
            frame_eye_states[fid] = "CLOSED"
            ms_fids.append(fid)
            counts["microsleep_closed"] += 1
        elif st == "yawning":
            # Do NOT assume yawning is OPEN or CLOSED; keep as explicit context slice
            frame_eye_states[fid] = "UNKNOWN"
            yawning_frames.add(fid)
            yw_fids.append(fid)
            counts["yawning_context"] += 1
        else:
            frame_eye_states[fid] = "UNKNOWN"
            counts["other_unknown"] += 1

    def _to_intervals(fids: list[int], label: str, min_sec: float) -> list[TimeInterval]:
        if not fids:
            return []
        fids_sorted = sorted(set(fids))
        out: list[TimeInterval] = []
        s_f = p_f = fids_sorted[0]
        for f in fids_sorted[1:]:
            if f <= p_f + max_frame_gap:
                p_f = f
            else:
                dur = (p_f - s_f + 1) / fps
                if dur >= min_sec:
                    out.append(TimeInterval(round(s_f / fps, 4), round((p_f + 1) / fps, 4), label))
                s_f = p_f = f
        dur = (p_f - s_f + 1) / fps
        if dur >= min_sec:
            out.append(TimeInterval(round(s_f / fps, 4), round((p_f + 1) / fps, 4), label))
        return out

    prolonged = _to_intervals(ms_fids, "prolonged_closure", prolonged_min_sec)
    yawning_ev = _to_intervals(yw_fids, "yawning", 0.4)
    counts["prolonged_events_ge_1p2s"] = len(prolonged)
    counts["yawning_events"] = len(yawning_ev)

    return ParsedFL3DAnnotations(
        frame_eye_states=frame_eye_states,
        yawning_frames=yawning_frames,
        prolonged_closure_events=prolonged,
        yawning_events=yawning_ev,
        counts=counts,
    )


@dataclass(frozen=True)
class SimuleticFrameRecord:
    image_path: Path
    timestamp_sec: float
    gt_eye_state: str          # "OPEN" | "CLOSED" | "UNKNOWN" (Drowsy/Microsleep -> UNKNOWN + raw tag)
    raw_eye_state: str
    head_pitch_deg: float
    head_yaw_deg: float
    head_roll_deg: float
    perclos: float


def parse_simuletic_sequences(sim_root: Path) -> dict[str, list[SimuleticFrameRecord]]:
    """Parse all 6 synthetic Simuletic DMS sequences (RGB_SYNTHETIC)."""
    base = sim_root / "Simuletic_DMS_Dataset"
    lbl_dir = base / "labels"
    img_dir = base / "images"
    out: dict[str, list[SimuleticFrameRecord]] = {}
    for jp in sorted(lbl_dir.glob("*.json")):
        d = json.loads(jp.read_text(encoding="utf-8"))
        recs: list[SimuleticFrameRecord] = []
        for s in d.get("samples", []):
            attrs = s.get("attributes", {})
            raw_es = str(attrs.get("eye_state", "")).strip()
            if raw_es == "Open":
                gt_es = "OPEN"
            elif raw_es == "Closed":
                gt_es = "CLOSED"
            else:
                # 'Drowsy/Microsleep' is ambiguous between partially open and closed -> UNKNOWN for binary
                gt_es = "UNKNOWN"
            hp = attrs.get("head_pose", {})
            recs.append(
                SimuleticFrameRecord(
                    image_path=img_dir / str(s["image"]),
                    timestamp_sec=float(s["timestamp"]),
                    gt_eye_state=gt_es,
                    raw_eye_state=raw_es,
                    head_pitch_deg=float(hp.get("p", 0.0)),
                    head_yaw_deg=float(hp.get("y", 0.0)),
                    head_roll_deg=float(hp.get("r", 0.0)),
                    perclos=float(attrs.get("perclos", 0.0)),
                )
            )
        recs.sort(key=lambda r: r.timestamp_sec)
        out[jp.stem] = recs
    return out
