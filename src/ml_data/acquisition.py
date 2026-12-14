"""Safe acquisition and path-traversal-checked extraction for MRL Eye Dataset.

Official source verified from https://mrl.cs.vsb.cz/eyedataset.html:
    https://mrl.cs.vsb.cz/data/eyedataset/mrlEyes_2018_01.zip

Policy:
- Never overwrites existing extracted dataset files or deletes user data.
- Validates every ZIP member path against target_dir (Zip Slip protection) before extraction.
- Computes local archive SHA-256 and records provenance metadata without claiming it
  as an official publisher-signed digest.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import urllib.request
import zipfile


OFFICIAL_MRL_PAGE_URL = "https://mrl.cs.vsb.cz/eyedataset.html"
OFFICIAL_MRL_ZIP_URL = "https://mrl.cs.vsb.cz/data/eyedataset/mrlEyes_2018_01.zip"
DEFAULT_RAW_DIR = Path("data/raw/mrl_eye")
DEFAULT_ARCHIVE_PATH = Path("data/raw/mrlEyes_2018_01.zip")
DEFAULT_METADATA_PATH = Path("artifacts/dataset/acquisition_metadata.json")


def compute_file_sha256(file_path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute lowercase hexadecimal SHA-256 digest in bounded memory."""
    hasher = hashlib.sha256()
    with Path(file_path).open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def validate_zip_members_safe(zip_file: zipfile.ZipFile, target_dir: str | Path) -> list[str]:
    """Validate all ZIP entries against path traversal (Zip Slip) before extraction.

    Raises ValueError if any entry attempts to escape target_dir or uses absolute/drive paths.
    Returns the list of validated member names.
    """
    base = Path(target_dir).resolve()
    safe_names: list[str] = []
    for info in zip_file.infolist():
        name = info.filename
        if name.startswith(("/", "\\")) or ":" in name:
            raise ValueError(f"Unsafe archive entry (absolute/drive path): {name!r}")
        normalized_parts = Path(name).parts
        if ".." in normalized_parts:
            raise ValueError(f"Unsafe archive entry (parent traversal '..'): {name!r}")

        dest = (base / name).resolve()
        try:
            dest.relative_to(base)
        except ValueError as exc:
            raise ValueError(
                f"Unsafe archive entry escapes target directory: {name!r} -> {dest}"
            ) from exc
        safe_names.append(name)
    return safe_names


def safe_extract_zip(archive_path: str | Path, target_dir: str | Path) -> tuple[int, int]:
    """Safely extract a ZIP archive after path-traversal checks.

    Returns (extracted_file_count, extracted_total_bytes).
    """
    archive = Path(archive_path)
    dest_dir = Path(target_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(archive, "r") as zf:
        validate_zip_members_safe(zf, dest_dir)
        file_count = 0
        total_bytes = 0
        for info in zf.infolist():
            if info.is_dir():
                (dest_dir / info.filename).mkdir(parents=True, exist_ok=True)
                continue
            out_path = dest_dir / info.filename
            out_path.parent.mkdir(parents=True, exist_ok=True)
            if not out_path.exists():
                with zf.open(info, "r") as src, out_path.open("wb") as dst:
                    while True:
                        buf = src.read(256 * 1024)
                        if not buf:
                            break
                        dst.write(buf)
            file_count += 1
            total_bytes += out_path.stat().st_size
    return file_count, total_bytes


def download_archive(
    url: str = OFFICIAL_MRL_ZIP_URL,
    destination: str | Path = DEFAULT_ARCHIVE_PATH,
    timeout_sec: int = 120,
) -> Path:
    """Download archive atomically via .part file if not already present."""
    dest = Path(destination)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0:
        return dest

    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "Giam_Sat_Tai_Xe-MRL-Acquisition"})
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp, tmp.open("wb") as out:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
        tmp.replace(dest)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise
    return dest


def acquire_mrl_dataset(
    archive_path: str | Path = DEFAULT_ARCHIVE_PATH,
    raw_dir: str | Path = DEFAULT_RAW_DIR,
    metadata_path: str | Path = DEFAULT_METADATA_PATH,
    url: str = OFFICIAL_MRL_ZIP_URL,
) -> dict[str, object]:
    """Download (if needed), verify path safety, extract, and save acquisition metadata."""
    downloaded_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    archive = download_archive(url=url, destination=archive_path)
    archive_size = archive.stat().st_size
    archive_sha256 = compute_file_sha256(archive)

    file_count, extracted_bytes = safe_extract_zip(archive, raw_dir)

    meta: dict[str, object] = {
        "dataset_name": "MRL Eye Dataset",
        "publisher": "Media Research Lab (MRL), Department of Computer Science, VSB - Technical University of Ostrava",
        "official_page_url": OFFICIAL_MRL_PAGE_URL,
        "official_primary_zip_url": OFFICIAL_MRL_ZIP_URL,
        "download_url": url,
        "is_mirror": (url != OFFICIAL_MRL_ZIP_URL),
        "archive_filename": archive.name,
        "acquired_utc": downloaded_utc,
        "archive_size_bytes": archive_size,
        "archive_sha256_self_computed": archive_sha256,
        "checksum_note": (
            "Self-computed locally after download; no official SHA-256 digest was published on "
            "mrl.cs.vsb.cz for independent verification."
        ),
        "extracted_file_count": file_count,
        "extracted_size_bytes": extracted_bytes,
        "license_terms_note": (
            "Publicly available academic/research dataset (VSB-TUO). No explicit SPDX open-source "
            "license (MIT/Apache/CC-BY) is declared on the official page; raw images must NOT be "
            "redistributed in Git. Cite Radovan Fusek (ISVC 2018)."
        ),
    }

    meta_out = Path(metadata_path)
    meta_out.parent.mkdir(parents=True, exist_ok=True)
    with meta_out.open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    return meta


def main() -> int:
    parser = argparse.ArgumentParser(description="Safely download and extract MRL Eye Dataset.")
    parser.add_argument("--url", default=OFFICIAL_MRL_ZIP_URL)
    parser.add_argument("--archive", default=str(DEFAULT_ARCHIVE_PATH))
    parser.add_argument("--raw-dir", default=str(DEFAULT_RAW_DIR))
    parser.add_argument("--metadata-out", default=str(DEFAULT_METADATA_PATH))
    args = parser.parse_args()

    try:
        meta = acquire_mrl_dataset(
            archive_path=args.archive,
            raw_dir=args.raw_dir,
            metadata_path=args.metadata_out,
            url=args.url,
        )
        print(json.dumps(meta, indent=2))
        return 0
    except Exception as exc:
        print(f"[ERROR] Acquisition failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
