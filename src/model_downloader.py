"""Official MediaPipe Face Landmarker model download utility.

Origin: ADAPTED from B6 (kishore1035/Drowsiness-Detector,
commit 960777e3489fa2a2dc731b6195aeb4ab13917232, download_model.py, MIT License).
Copyright (c) 2026 kishore1035 (MIT License) - preserved per THIRD_PARTY_NOTICES.md.

Changes for DMS-BASE-01:
- Switched target from dlib bz2 model to official Google MediaPipe float16/1
  face_landmarker.task (Apache-2.0).
- Computes and prints local SHA-256 digest after download (explicitly distinguished
  from vendor-published checksums unless expected_sha256 is supplied).
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import sys
import urllib.request


OFFICIAL_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
DEFAULT_MODEL_PATH = Path("models/face_landmarker.task")


def compute_sha256(file_path: str | Path) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of a file."""
    hasher = hashlib.sha256()
    with Path(file_path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def download_face_landmarker_model(
    destination: str | Path = DEFAULT_MODEL_PATH,
    url: str = OFFICIAL_MODEL_URL,
    expected_sha256: str | None = None,
    timeout_sec: int = 30,
) -> Path:
    """Download face_landmarker.task if missing and optionally verify SHA-256."""
    dest_path = Path(destination)
    dest_path.parent.mkdir(parents=True, exist_ok=True)

    if dest_path.is_file():
        return dest_path

    tmp_path = dest_path.with_suffix(".task.part")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Giam_Sat_Tai_Xe-Downloader"})
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp, tmp_path.open("wb") as out:
            while True:
                chunk = resp.read(256 * 1024)
                if not chunk:
                    break
                out.write(chunk)
        tmp_path.replace(dest_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise

    digest = compute_sha256(dest_path)
    if expected_sha256 is not None and digest.lower() != expected_sha256.lower():
        dest_path.unlink(missing_ok=True)
        raise ValueError(
            f"SHA-256 mismatch for {dest_path}: expected {expected_sha256}, got {digest}"
        )
    return dest_path


def main() -> int:
    try:
        path = download_face_landmarker_model()
        digest = compute_sha256(path)
        print(f"Model ready: {path} ({path.stat().st_size} bytes)")
        print(f"Self-computed SHA-256: {digest}")
        return 0
    except Exception as exc:
        print(f"[ERROR] Failed to download model: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
