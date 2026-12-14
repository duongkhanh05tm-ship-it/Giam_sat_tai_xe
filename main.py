"""CLI entry point for Giam_Sat_Tai_Xe EAR Computer Vision baseline.

Origin: ADAPTED from A1 (murugavel03/AI-Driver-Drowsiness-Distraction-Monitor,
commit 0863f68d29bc67cc84259d56567799db9bcac574, monitor.py CLI block, MIT License).
Copyright (c) 2026 Murugavel J (MIT License) - preserved per THIRD_PARTY_NOTICES.md.

Usage:
    python main.py                              # webcam 0
    python main.py --calibrate                  # webcam 0 with 3s median calibration
    python main.py --source path/to/video.mp4   # video file
    python main.py --source 0 --no-audio        # disable audio alert
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import traceback
from typing import Sequence

from src.config import BaselineConfig, DEFAULT_CONFIG_PATH
from src.pipeline import run_baseline_monitor


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Giam_Sat_Tai_Xe — EAR + MediaPipe Tasks API Baseline Monitor (Group 13)",
    )
    parser.add_argument(
        "--source",
        default="0",
        help="Video source: webcam index (e.g. 0) or path to video file",
    )
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG_PATH),
        help="Path to JSON configuration file",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Override path to MediaPipe face_landmarker.task model",
    )
    parser.add_argument(
        "--mode",
        choices=("ear", "svm"),
        default="ear",
        help="Active eye-state detection mode controlling alerts: 'ear' (baseline) or 'svm' (frozen HOG+LinearSVC)",
    )
    parser.add_argument(
        "--compare",
        "--shadow-svm",
        dest="compare",
        action="store_true",
        help="Compute and log BOTH EAR and SVM on the same frame while only active --mode drives alerts",
    )
    parser.add_argument(
        "--svm-model",
        default=None,
        help="Override path to frozen eye_state_svm.joblib model",
    )
    parser.add_argument(
        "--svm-metadata",
        default=None,
        help="Override path to frozen eye_state_svm.metadata.json",
    )
    parser.add_argument(
        "--debug-roi",
        action="store_true",
        help="Show optional anatomical left/right Eye ROI debug inset in HUD (disabled by default; never saves images)",
    )
    parser.add_argument(
        "--ear",
        type=float,
        default=None,
        help="Override experimental EAR threshold in [0.05, 0.45]",
    )
    parser.add_argument(
        "--calibrate",
        action="store_true",
        help="Run median open-eye EAR & neutral head-pose calibration at startup",
    )
    parser.add_argument(
        "--enable-head-pose-exp",
        action="store_true",
        help="Enable experimental head-pose distraction warning (disabled by default)",
    )
    parser.add_argument(
        "--no-log",
        action="store_true",
        help="Disable CSV session logging",
    )
    parser.add_argument(
        "--no-audio",
        action="store_true",
        help="Disable audio alerts (visual alerts remain active)",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without OpenCV GUI window (useful for automated tests)",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Stop cleanly after processing N frames",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    cfg_path = Path(args.config)
    config = BaselineConfig.load(cfg_path if cfg_path.is_file() else None)

    if args.model is not None:
        config.model_path = args.model
    if args.svm_model is not None:
        config.svm_model_path = args.svm_model
    if args.svm_metadata is not None:
        config.svm_metadata_path = args.svm_metadata
    config.detection_mode = args.mode
    if args.ear is not None:
        config.ear_threshold_default = args.ear
    if args.no_audio:
        config.enable_audio = False
    if args.enable_head_pose_exp:
        config.enable_head_pose_warning = True

    try:
        config.validate()
        summary = run_baseline_monitor(
            source=args.source,
            config=config,
            run_calibration=args.calibrate,
            enable_log=not args.no_log,
            headless=args.headless,
            max_frames=args.max_frames,
            mode=args.mode,
            compare_mode=args.compare,
            debug_roi=args.debug_roi,
        )
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
        return 1

    print("=" * 52)
    print("  GIAM_SAT_TAI_XE MONITOR SESSION SUMMARY")
    print("=" * 52)
    print(f"  Active mode               : {summary.active_mode.upper()} (compare={summary.compare_mode})")
    print(f"  Frames processed          : {summary.frames_processed}")
    print(f"  Faces detected            : {summary.faces_detected}")
    if summary.svm_model_loaded:
        print(f"  SVM model SHA-256         : {summary.svm_model_sha256[:16]}...")
        print(f"  SVM classified / UNKNOWN  : {summary.svm_frames_classified} / {summary.svm_unknown_frames}")
    print(f"  Blink count (est.)        : {summary.blink_count}")
    print(f"  Alert episodes            : {summary.episode_count}")
    print(f"  PROLONGED_EYE_CLOSURE ev. : {summary.prolonged_closure_events}")
    print(f"  DROWSINESS_WARNING ev.    : {summary.drowsiness_warning_events}")
    print(f"  Average FPS               : {summary.avg_fps:.2f}")
    print(f"  Audio backend             : {summary.audio_backend}")
    if summary.calibration is not None:
        print(f"  Calibration               : {summary.calibration.status_message}")
    if summary.log_path:
        print(f"  Session CSV log           : {summary.log_path}")
    print("=" * 52)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
