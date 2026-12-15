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

from src.alert_system import AlertSystem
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
        choices=("ear", "svm", "hybrid"),
        default="ear",
        help="Active eye-state detection mode controlling alerts: 'ear' (baseline), 'svm' (frozen HOG+LinearSVC), or 'hybrid' (EAR+SVM fusion)",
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
        "--head-pose",
        dest="enable_head_pose_exp",
        action="store_true",
        help="Enable experimental head-pose distraction warning (R05: disabled by default)",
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
        "--test-audio",
        type=int,
        choices=(1, 2, 3),
        default=None,
        help="Play one finite audio preview for alert level 1, 2, or 3 without opening webcam or loading models",
    )
    parser.add_argument(
        "--source-prompt",
        action="store_true",
        help="Safely prompt for a local video file path via stdin (immune to shell injection)",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Stop cleanly after processing N frames",
    )
    return parser


def _run_audio_preview(config: BaselineConfig, level: int) -> int:
    """Play a single finite preview of Level 1/2/3 using the canonical AlertSystem."""
    level_names = {
        1: "Cấp 1 — Nhắc nhở",
        2: "Cấp 2 — Cảnh báo nguy hiểm",
        3: "Cấp 3 — Cảnh báo khẩn cấp",
    }
    alerter: AlertSystem | None = None
    try:
        config.validate()
        alerter = AlertSystem(
            cooldown_sec=config.alert_cooldown_sec,
            enable_audio=config.enable_audio,
            config=config,
        )
        spec = alerter.pattern_specs[int(level)]
        print(
            f"[Nghe thử âm thanh] {level_names[int(level)]} | "
            f"backend={alerter.backend_name} | thời lượng={spec.duration_sec:.2f}s "
            f"(nhấn Ctrl+C để dừng sớm)"
        )
        if not config.enable_audio:
            print("[Nghe thử âm thanh] Chế độ --no-audio đang bật; bỏ qua phát ra loa.")
            return 0
        if alerter.backend_name not in ("sounddevice", "winsound"):
            print("[LỖI] Không tìm thấy thiết bị âm thanh khả dụng trên máy.", file=sys.stderr)
            return 1
        alerter.preview_level(int(level))
        print("[Nghe thử âm thanh] Hoàn tất.")
        return 0
    except KeyboardInterrupt:
        print("\n[Nghe thử âm thanh] Đã dừng theo yêu cầu người dùng.")
        return 0
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
        return 1
    finally:
        if alerter is not None:
            alerter.close()


def _resolve_video_path_from_stdin() -> str:
    """Safely read and validate a local video file path from stdin without shell execution."""
    raw = input("Nhập đường dẫn tệp video (ví dụ: C:\\Videos\\test.mp4): ").strip()
    if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in ('"', "'"):
        raw = raw[1:-1].strip()
    if not raw:
        raise ValueError("Đường dẫn tệp video trống.")
    vid_path = Path(raw)
    if not vid_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy tệp video: {vid_path}")
    return str(vid_path)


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

    if args.test_audio is not None:
        return _run_audio_preview(config=config, level=int(args.test_audio))

    source_arg: str = args.source
    if args.source_prompt:
        try:
            source_arg = _resolve_video_path_from_stdin()
        except Exception as exc:
            print(f"[LỖI] {exc}", file=sys.stderr)
            return 1

    try:
        config.validate()
        summary = run_baseline_monitor(
            source=source_arg,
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
