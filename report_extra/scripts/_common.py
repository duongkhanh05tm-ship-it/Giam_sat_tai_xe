"""Shared helpers for report_extra scripts. Read-only access to the repository.

All scripts are run from the repository root:
    .\\.venv\\Scripts\\python.exe report_extra/scripts/<script>.py
Outputs go to report_extra/ only.
"""
from __future__ import annotations

import csv
import hashlib
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "report_extra"
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

FROZEN_MODEL_SHA256 = "db0c26d84066fb596d2fc1bd28a849b31c27937d29279ab20f3a3650d5b136b5"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_head() -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()


def git_last_commit(rel_path: str) -> str:
    out = subprocess.check_output(
        ["git", "log", "-1", "--format=%h", "--", rel_path], cwd=REPO, text=True
    ).strip()
    return out or "untracked"


def write_csv(path: Path, header: list[str], rows: list[list]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    print(f"wrote {path.relative_to(REPO)} ({len(rows)} rows)")
