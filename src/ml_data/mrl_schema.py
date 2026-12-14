"""MRL Eye Dataset filename schema parser, label mapping, and reason codes.

Official filename convention verified from https://mrl.cs.vsb.cz/eyedataset.html:
    <subject_id>_<image_id>_<gender>_<glasses>_<eye_state>_<reflections>_<lighting>_<sensor_id>.png
Example:
    s0028_00001_0_0_0_0_0_01.png

Original MRL eye_state codes:
    0 -> closed
    1 -> open

Project standardized label convention (DMS-ML-01 Section 7):
    OPEN   -> label = 0  (raw MRL eye_state == "1")
    CLOSED -> label = 1  (raw MRL eye_state == "0")
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re


# Exclusion reason codes (explicit, non-arbitrary)
REASON_NONE = ""
REASON_INVALID_FILENAME = "INVALID_FILENAME"
REASON_INVALID_METADATA = "INVALID_METADATA"
REASON_UNREADABLE_IMAGE = "UNREADABLE_IMAGE"
REASON_INVALID_DIMENSIONS = "INVALID_DIMENSIONS"
REASON_CONFLICTING_DUPLICATE_LABEL = "CONFLICTING_DUPLICATE_LABEL"
REASON_CROSS_SUBJECT_DUPLICATE = "CROSS_SUBJECT_DUPLICATE"
REASON_INTRA_SUBJECT_DUPLICATE = "INTRA_SUBJECT_DUPLICATE"

IMAGE_EXTENSIONS: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"})

# Official metadata vocabularies from https://mrl.cs.vsb.cz/eyedataset.html
VALID_GENDER_CODES: dict[str, str] = {"0": "man", "1": "woman"}
VALID_GLASSES_CODES: dict[str, str] = {"0": "no", "1": "yes"}
VALID_RAW_EYE_STATE: dict[str, tuple[str, int]] = {
    "1": ("OPEN", 0),    # Raw MRL 1 (open)   -> project label 0
    "0": ("CLOSED", 1),  # Raw MRL 0 (closed) -> project label 1
}
VALID_REFLECTION_CODES: dict[str, str] = {"0": "none", "1": "small", "2": "big"}
VALID_LIGHTING_CODES: dict[str, str] = {"0": "bad", "1": "good"}
VALID_SENSOR_CODES: dict[str, str] = {
    "01": "RealSense_RS300_640x480",
    "02": "IDS_Imaging_1280x1024",
    "03": "Aptina_752x480",
}

_FILENAME_RE = re.compile(
    r"^(s\d+)_(\d+)_([^_]+)_([^_]+)_([^_]+)_([^_]+)_([^_]+)_([^_]+)$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class MRLFilenameMetadata:
    """Parsed metadata strictly extracted from an MRL Eye Dataset filename."""

    subject_id: str
    image_id: str
    gender_code: str
    glasses: str
    raw_eye_state: str
    eye_state: str       # "OPEN" | "CLOSED"
    label: int           # 0 (OPEN) | 1 (CLOSED)
    reflection: str
    illumination: str
    sensor_id: str


def parse_mrl_filename(filename: str | Path) -> tuple[MRLFilenameMetadata | None, str]:
    """Parse an MRL Eye Dataset filename without inferring any attributes from image content.

    Returns (metadata, reason_code). On success, reason_code == "".
    """
    stem = Path(filename).stem
    match = _FILENAME_RE.match(stem)
    if match is None:
        return None, REASON_INVALID_FILENAME

    (
        subj_raw,
        img_id,
        gender_code,
        glasses_code,
        raw_eye_state,
        reflection_code,
        lighting_code,
        sensor_code,
    ) = match.groups()

    if (
        gender_code not in VALID_GENDER_CODES
        or glasses_code not in VALID_GLASSES_CODES
        or raw_eye_state not in VALID_RAW_EYE_STATE
        or reflection_code not in VALID_REFLECTION_CODES
        or lighting_code not in VALID_LIGHTING_CODES
        or sensor_code not in VALID_SENSOR_CODES
    ):
        return None, REASON_INVALID_METADATA

    eye_state, label = VALID_RAW_EYE_STATE[raw_eye_state]
    meta = MRLFilenameMetadata(
        subject_id=subj_raw.lower(),
        image_id=f"{subj_raw.lower()}_{img_id}",
        gender_code=gender_code,
        glasses=glasses_code,
        raw_eye_state=raw_eye_state,
        eye_state=eye_state,
        label=label,
        reflection=reflection_code,
        illumination=lighting_code,
        sensor_id=sensor_code,
    )
    return meta, REASON_NONE
