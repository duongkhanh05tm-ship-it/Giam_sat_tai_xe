"""Minimal adapter for Blinking Matters public RGB datasets (Eyeblink8 & Talking Face).

License / Provenance:
- Source: https://www.blinkingmatters.com/research (Drutarovsky & Fogelton 2014 / Fogelton & Benesova 2016, 2018)
- License: GPL-3.0 (data stored locally under gitignored data/external_rgb/).
- Raw .tag and .txt files are NEVER modified.

Exact Label Semantics (strictly verified on real .tag v1.1 files):
- Line format: frame_id:blink_id:non_frontal:left_closed:left_unclear:right_closed:right_unclear:...
- Frame-level eye_state GT (never conflating blink transition frames with OPEN or CLOSED):
    * CLOSED  : left_closed == 'C' AND right_closed == 'C'
    * OPEN    : blink_id == -1 AND left_closed != 'C' AND right_closed != 'C'
                AND left_unclear == 'X' AND right_unclear == 'X' AND non_frontal == 'X'
    * UNKNOWN : unannotated frames (outside .tag IDs), unclear/occluded ('U'), non-frontal ('NF'),
                asymmetric single-eye 'C', OR blink transition frames (blink_id >= 0 without both 'C').
- Blink event GT:
    * Every contiguous blink_id >= 0 group produces one TimeInterval [start_sec, end_sec],
      tagged 'complete_blink' if any frame has 'C', else 'incomplete_blink'.
- Prolonged closure GT:
    * Derived ONLY if a continuous both-closed 'C' run reaches >= 1.2s (0 in Eyeblink8 & Talking Face;
      never fabricated!).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.evaluation.rgb_eval import TimeInterval


@dataclass(frozen=True)
class ExternalRGBVideoSpec:
    """Subject-disjoint registry entry for one public RGB video."""

    session_id: str
    dataset: str          # "eyeblink8" | "talking_face"
    subject_id: str       # EB8_S1..EB8_S4 | TF_S1
    split: str            # "dev" | "test"
    rel_video_path: str
    rel_tag_path: str
    rel_txt_path: str
    glasses: bool


# Subject-disjoint split (ZERO subject overlap: DEV={EB8_S1, EB8_S2, TF_S1}, TEST={EB8_S3, EB8_S4})
EXTERNAL_RGB_REGISTRY: tuple[ExternalRGBVideoSpec, ...] = (
    # --- DEV SPLIT (3 subjects, 5 videos, 46,365 annotated frames, 283 blinks) ---
    ExternalRGBVideoSpec(
        session_id="eb8_s1_vid1",
        dataset="eyeblink8",
        subject_id="EB8_S1",
        split="dev",
        rel_video_path="eyeblink8/eyeblink8/1/26122013_223310_cam.avi",
        rel_tag_path="eyeblink8/eyeblink8/1/26122013_223310_cam.tag",
        rel_txt_path="eyeblink8/eyeblink8/1/26122013_223310_cam.txt",
        glasses=False,
    ),
    ExternalRGBVideoSpec(
        session_id="eb8_s1_vid2",
        dataset="eyeblink8",
        subject_id="EB8_S1",
        split="dev",
        rel_video_path="eyeblink8/eyeblink8/2/26122013_224532_cam.avi",
        rel_tag_path="eyeblink8/eyeblink8/2/26122013_224532_cam.tag",
        rel_txt_path="eyeblink8/eyeblink8/2/26122013_224532_cam.txt",
        glasses=False,
    ),
    ExternalRGBVideoSpec(
        session_id="eb8_s2_vid3",
        dataset="eyeblink8",
        subject_id="EB8_S2",
        split="dev",
        rel_video_path="eyeblink8/eyeblink8/3/26122013_230103_cam.avi",
        rel_tag_path="eyeblink8/eyeblink8/3/26122013_230103_cam.tag",
        rel_txt_path="eyeblink8/eyeblink8/3/26122013_230103_cam.txt",
        glasses=False,
    ),
    ExternalRGBVideoSpec(
        session_id="eb8_s2_vid4",
        dataset="eyeblink8",
        subject_id="EB8_S2",
        split="dev",
        rel_video_path="eyeblink8/eyeblink8/4/26122013_230654_cam.avi",
        rel_tag_path="eyeblink8/eyeblink8/4/26122013_230654_cam.tag",
        rel_txt_path="eyeblink8/eyeblink8/4/26122013_230654_cam.txt",
        glasses=False,
    ),
    ExternalRGBVideoSpec(
        session_id="tf_s1_talking",
        dataset="talking_face",
        subject_id="TF_S1",
        split="dev",
        rel_video_path="talking_face/talkingFace/talking.avi",
        rel_tag_path="talking_face/talkingFace/talking.tag",
        rel_txt_path="talking_face/talkingFace/talking.txt",
        glasses=False,
    ),
    # --- LOCKED TEST SPLIT (2 unseen subjects, 4 videos, 29,627 annotated frames, 186 blinks) ---
    ExternalRGBVideoSpec(
        session_id="eb8_s3_vid8",
        dataset="eyeblink8",
        subject_id="EB8_S3",
        split="test",
        rel_video_path="eyeblink8/eyeblink8/8/27122013_151644_cam.avi",
        rel_tag_path="eyeblink8/eyeblink8/8/27122013_151644_cam.tag",
        rel_txt_path="eyeblink8/eyeblink8/8/27122013_151644_cam.txt",
        glasses=False,
    ),
    ExternalRGBVideoSpec(
        session_id="eb8_s3_vid9",
        dataset="eyeblink8",
        subject_id="EB8_S3",
        split="test",
        rel_video_path="eyeblink8/eyeblink8/9/27122013_152435_cam.avi",
        rel_tag_path="eyeblink8/eyeblink8/9/27122013_152435_cam.tag",
        rel_txt_path="eyeblink8/eyeblink8/9/27122013_152435_cam.txt",
        glasses=False,
    ),
    ExternalRGBVideoSpec(
        session_id="eb8_s4_vid10",
        dataset="eyeblink8",
        subject_id="EB8_S4",
        split="test",
        rel_video_path="eyeblink8/eyeblink8/10/27122013_153916_cam.avi",
        rel_tag_path="eyeblink8/eyeblink8/10/27122013_153916_cam.tag",
        rel_txt_path="eyeblink8/eyeblink8/10/27122013_153916_cam.txt",
        glasses=False,
    ),
    ExternalRGBVideoSpec(
        session_id="eb8_s4_vid11_glasses",
        dataset="eyeblink8",
        subject_id="EB8_S4",
        split="test",
        rel_video_path="eyeblink8/eyeblink8/11/27122013_154548_cam.avi",
        rel_tag_path="eyeblink8/eyeblink8/11/27122013_154548_cam.tag",
        rel_txt_path="eyeblink8/eyeblink8/11/27122013_154548_cam.txt",
        glasses=True,
    ),
)


@dataclass
class ParsedTagGroundTruth:
    """Verified per-frame GT states, timestamps, and blink events parsed from .tag + .txt."""

    frame_timestamps_sec: dict[int, float]
    frame_eye_states: dict[int, str]        # frame_id -> "OPEN" | "CLOSED" | "UNKNOWN"
    blink_events_all: list[TimeInterval]    # All annotated blinks (complete + incomplete)
    blink_events_complete: list[TimeInterval]
    blink_events_incomplete: list[TimeInterval]
    prolonged_closure_events: list[TimeInterval]
    headers: dict[str, str]
    counts: dict[str, int]


def parse_timestamp_txt(txt_path: str | Path) -> dict[int, float]:
    """Parse official Blinking Matters '<frame_id> <timestamp_sec>' file."""
    p = Path(txt_path)
    if not p.is_file():
        raise FileNotFoundError(f"Timestamp file not found: {p}")
    ts_map: dict[int, float] = {}
    prev_ts = -1.0
    for raw in p.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = raw.strip().split()
        if len(parts) < 2:
            continue
        fid = int(parts[0])
        ts = float(parts[1])
        # Guarantee strict monotonicity for temporal analyzer & MediaPipe VIDEO mode
        if ts <= prev_ts:
            ts = prev_ts + 0.001
        prev_ts = ts
        ts_map[fid] = ts
    return ts_map


def parse_blinking_matters_tag(
    tag_path: str | Path,
    *,
    txt_path: str | Path | None = None,
    fallback_fps: float = 30.0,
    prolonged_sec: float = 1.2,
) -> ParsedTagGroundTruth:
    """Parse official Blinking Matters .tag v1.1 annotation file without altering raw data."""
    tp = Path(tag_path)
    if not tp.is_file():
        raise FileNotFoundError(f"Tag annotation file not found: {tp}")

    ts_map = parse_timestamp_txt(txt_path) if txt_path is not None and Path(txt_path).is_file() else {}

    headers: dict[str, str] = {}
    frame_eye_states: dict[int, str] = {}
    blink_groups: dict[int, dict[str, Any]] = {}
    counts = {
        "tag_rows": 0,
        "open_clean": 0,
        "both_closed_C": 0,
        "one_closed_C": 0,
        "blink_transition": 0,
        "unclear_U": 0,
        "non_frontal_NF": 0,
    }

    in_data = False
    c_run_start_ts: float | None = None
    c_run_last_ts: float | None = None
    prolonged: list[TimeInterval] = []

    def _ts_for(fid: int) -> float:
        if fid in ts_map:
            return ts_map[fid]
        return fid / max(fallback_fps, 1.0)

    for raw in tp.read_text(encoding="utf-8", errors="replace").splitlines():
        ln = raw.strip()
        if not ln:
            continue
        if ln == "#start":
            in_data = True
            continue
        if ln == "#end":
            break
        if ln.startswith("#"):
            if ":" in ln:
                k, v = ln[1:].split(":", 1)
                headers[k.strip().lower()] = v.strip()
            continue
        if not in_data or ":" not in ln:
            continue
        parts = ln.split(":")
        if len(parts) < 7:
            continue

        fid = int(parts[0])
        bid = int(parts[1])
        nf, lc, lu, rc, ru = parts[2], parts[3], parts[4], parts[5], parts[6]
        ts = _ts_for(fid)
        if fid not in ts_map:
            ts_map[fid] = ts

        counts["tag_rows"] += 1
        is_nf = nf != "X"
        is_lc = lc == "C"
        is_rc = rc == "C"
        is_lu = lu != "X"
        is_ru = ru != "X"
        if is_nf:
            counts["non_frontal_NF"] += 1
        if is_lu or is_ru:
            counts["unclear_U"] += 1

        if is_lc and is_rc:
            counts["both_closed_C"] += 1
            frame_eye_states[fid] = "CLOSED"
            if c_run_start_ts is None:
                c_run_start_ts = ts
            c_run_last_ts = ts
        else:
            if c_run_start_ts is not None and c_run_last_ts is not None:
                if (c_run_last_ts - c_run_start_ts) >= prolonged_sec:
                    prolonged.append(TimeInterval(round(c_run_start_ts, 4), round(c_run_last_ts, 4), "prolonged_closure"))
            c_run_start_ts = None
            c_run_last_ts = None

            if is_lc or is_rc:
                counts["one_closed_C"] += 1
                frame_eye_states[fid] = "UNKNOWN"
            elif bid >= 0:
                counts["blink_transition"] += 1
                frame_eye_states[fid] = "UNKNOWN"
            elif is_lu or is_ru or is_nf:
                frame_eye_states[fid] = "UNKNOWN"
            else:
                counts["open_clean"] += 1
                frame_eye_states[fid] = "OPEN"

        if bid >= 0:
            grp = blink_groups.setdefault(
                bid,
                {"start_ts": ts, "end_ts": ts, "has_c": False, "c_start_ts": None, "c_end_ts": None},
            )
            grp["start_ts"] = min(grp["start_ts"], ts)
            grp["end_ts"] = max(grp["end_ts"], ts)
            if is_lc or is_rc:
                grp["has_c"] = True
                grp["c_start_ts"] = ts if grp["c_start_ts"] is None else min(grp["c_start_ts"], ts)
                grp["c_end_ts"] = ts if grp["c_end_ts"] is None else max(grp["c_end_ts"], ts)

    if c_run_start_ts is not None and c_run_last_ts is not None:
        if (c_run_last_ts - c_run_start_ts) >= prolonged_sec:
            prolonged.append(TimeInterval(round(c_run_start_ts, 4), round(c_run_last_ts, 4), "prolonged_closure"))

    blinks_all: list[TimeInterval] = []
    blinks_comp: list[TimeInterval] = []
    blinks_incomp: list[TimeInterval] = []
    for bid in sorted(blink_groups.keys()):
        g = blink_groups[bid]
        kind = "complete_blink" if g["has_c"] else "incomplete_blink"
        ev = TimeInterval(round(float(g["start_ts"]), 4), round(float(g["end_ts"]), 4), kind)
        blinks_all.append(ev)
        if g["has_c"]:
            blinks_comp.append(ev)
        else:
            blinks_incomp.append(ev)

    return ParsedTagGroundTruth(
        frame_timestamps_sec=ts_map,
        frame_eye_states=frame_eye_states,
        blink_events_all=blinks_all,
        blink_events_complete=blinks_comp,
        blink_events_incomplete=blinks_incomp,
        prolonged_closure_events=prolonged,
        headers=headers,
        counts=counts,
    )


def verify_subject_disjoint_split(
    registry: tuple[ExternalRGBVideoSpec, ...] = EXTERNAL_RGB_REGISTRY,
) -> dict[str, Any]:
    """Verify 0 subject overlap between dev and test splits in EXTERNAL_RGB_REGISTRY."""
    dev_subjs = sorted({v.subject_id for v in registry if v.split == "dev"})
    test_subjs = sorted({v.subject_id for v in registry if v.split == "test"})
    overlap = sorted(set(dev_subjs) & set(test_subjs))
    return {
        "dev_subjects": dev_subjs,
        "test_subjects": test_subjs,
        "subject_overlap": overlap,
        "disjoint_ok": len(overlap) == 0,
        "dev_videos": [v.session_id for v in registry if v.split == "dev"],
        "test_videos": [v.session_id for v in registry if v.split == "test"],
    }
