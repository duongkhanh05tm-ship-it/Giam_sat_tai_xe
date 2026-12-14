"""Automated regression, concurrency, localization, Unicode HUD, and Windows launcher tests (DMS-ML-03B)."""

from __future__ import annotations

import builtins
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

import numpy as np

import main as cli_main
from src.alert_system import (
    AlertSystem,
    build_pattern_specs_from_config,
    synthesize_pattern_waveform,
    validate_waveform,
)
from src.calibration import CalibrationProgressInfo
from src.config import BaselineConfig
from src.eye_roi import DualEyeROIResult, EyeROIResult
from src.hud import draw_hud, fit_frame_to_window
from src.localization import (
    ALERT_LEVEL_VI,
    UI_LABELS_VI,
    localize_calibration_phase,
    localize_eye_state,
    localize_mode,
    localize_roi_quality,
    localize_tracking_status,
    resolve_primary_status_vi,
)
from src.ml.model_bundle import LABEL_CLOSED, LABEL_OPEN
from src.session_logger import SessionLogger
from src.svm_eye_classifier import DualEyeSVMOutput, EyeSVMOutput
from src.temporal_detector import DriverStateSnapshot
from src.unicode_text import UnicodeTextRenderer


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class _FakeSoundDevice:
    """Deterministic fake sounddevice backend with controllable play/stop hooks."""

    def __init__(
        self,
        *,
        play_delay_sec: float = 0.0,
        play_started_event: threading.Event | None = None,
        allow_play_finish_event: threading.Event | None = None,
        raise_on_play: bool = False,
        raise_on_stop: bool = False,
        device_count: int = 1,
    ) -> None:
        self.play_delay_sec = play_delay_sec
        self.play_started_event = play_started_event
        self.allow_play_finish_event = allow_play_finish_event
        self.raise_on_play = raise_on_play
        self.raise_on_stop = raise_on_stop
        self.device_count = device_count
        self.events: list[tuple[str, int | None]] = []
        self._lock = threading.Lock()

    def query_devices(self) -> list[dict[str, str]]:
        return [{"name": f"FakeDevice{i}"} for i in range(self.device_count)]

    def play(self, wave: np.ndarray, samplerate: int = 44100, blocking: bool = False) -> None:
        if self.raise_on_play:
            raise RuntimeError("Simulated sounddevice playback failure")
        with self._lock:
            self.events.append(("play", int(wave.size)))
        if self.play_started_event is not None:
            self.play_started_event.set()
        if self.allow_play_finish_event is not None:
            self.allow_play_finish_event.wait(timeout=2.0)
        elif self.play_delay_sec > 0:
            time.sleep(self.play_delay_sec)

    def stop(self) -> None:
        if self.raise_on_stop:
            raise RuntimeError("Simulated sounddevice stop failure")
        with self._lock:
            self.events.append(("stop", None))


def _make_alerter_with_fake_sd(
    fake_sd: _FakeSoundDevice,
    config: BaselineConfig | None = None,
    clock=None,
) -> AlertSystem:
    kwargs = {"enable_audio": True, "config": config if config is not None else BaselineConfig()}
    if clock is not None:
        kwargs["clock"] = clock
    with mock.patch.dict(sys.modules, {"sounddevice": fake_sd}):
        return AlertSystem(**kwargs)


class TestAudioEnhancementAndConcurrency(unittest.TestCase):
    """Covers DMS-ML-03B Section 16 audio waveform, config, interruption, races, and cleanup."""

    def test_01_waveforms_l1_l2_l3_durations_bounds_fades_and_no_clipping(self) -> None:
        cfg = BaselineConfig()
        specs = build_pattern_specs_from_config(cfg)

        self.assertAlmostEqual(specs[1].duration_sec, 1.60, places=3)
        self.assertAlmostEqual(specs[2].duration_sec, 2.00, places=3)
        self.assertAlmostEqual(specs[3].duration_sec, 2.40, places=3)
        self.assertLess(specs[1].duration_sec, specs[2].duration_sec)
        self.assertLess(specs[2].duration_sec, specs[3].duration_sec)

        for level in (1, 2, 3):
            spec = specs[level]
            wave = synthesize_pattern_waveform(
                spec,
                sample_rate=cfg.audio_sample_rate,
                max_volume=cfg.audio_max_volume,
            )
            validate_waveform(wave, max_amplitude=cfg.audio_max_volume)

            self.assertEqual(wave.dtype, np.float32)
            self.assertEqual(wave.ndim, 1)
            expected_samples = int(round(cfg.audio_sample_rate * spec.duration_sec))
            self.assertEqual(wave.size, expected_samples)
            self.assertTrue(np.all(np.isfinite(wave)))
            self.assertLessEqual(float(np.max(np.abs(wave))), cfg.audio_max_volume + 1e-5)
            # Smooth fade-in and fade-out start/end at zero to prevent speaker pop
            self.assertAlmostEqual(float(wave[0]), 0.0, places=5)
            self.assertAlmostEqual(float(wave[-1]), 0.0, places=5)
            self.assertGreater(float(np.max(np.abs(wave))), 0.05)

    def test_02_invalid_audio_config_rejected_explicitly(self) -> None:
        bad_vol = BaselineConfig(audio_l3_volume=0.95, audio_max_volume=0.45)
        with self.assertRaises(ValueError):
            bad_vol.validate()

        bad_repeat = BaselineConfig(alert_repeat_level1_sec=1.0)  # < 1.60s duration
        with self.assertRaises(ValueError):
            bad_repeat.validate()

        bad_freq = BaselineConfig(audio_l3_freq_low_hz=1600.0, audio_l3_freq_high_hz=900.0)
        with self.assertRaises(ValueError):
            bad_freq.validate()

        bad_sr = BaselineConfig(audio_sample_rate=4000)
        with self.assertRaises(ValueError):
            bad_sr.validate()

    def test_03_priority_escalation_interrupts_lower_level_immediately(self) -> None:
        now = [0.0]
        fake_sd = _FakeSoundDevice()
        alerter = _make_alerter_with_fake_sd(fake_sd, clock=lambda: now[0])
        try:
            self.assertEqual(alerter.backend_name, "sounddevice")
            self.assertTrue(alerter.backend_supports_instant_interruption)
            self.assertTrue(alerter.trigger(1))
            alerter.flush_pending_audio()
            # Escalate to L2 immediately while within L1 repeat interval (0.8s < 3.0s)
            now[0] = 0.8
            self.assertTrue(alerter.trigger(2))
            alerter.flush_pending_audio()
            # Escalate to L3 immediately while within L2 repeat interval (1.2s - 0.8s = 0.4s < 2.4s)
            now[0] = 1.2
            self.assertTrue(alerter.trigger(3))
            alerter.flush_pending_audio()

            self.assertEqual(alerter.workers_created, 1)
            event_kinds = [e[0] for e in fake_sd.events]
            self.assertIn("stop", event_kinds)
            play_sizes = [e[1] for e in fake_sd.events if e[0] == "play"]
            self.assertEqual(len(play_sizes), 3)
            self.assertLess(play_sizes[0], play_sizes[1])
            self.assertLess(play_sizes[1], play_sizes[2])
        finally:
            alerter.close()

    def test_04_recovery_clear_stops_playback_and_prevents_stale_audio(self) -> None:
        now = [10.0]
        fake_sd = _FakeSoundDevice()
        alerter = _make_alerter_with_fake_sd(fake_sd, clock=lambda: now[0])
        try:
            self.assertTrue(alerter.trigger(3))
            alerter.flush_pending_audio()
            alerter.clear()
            self.assertGreaterEqual(alerter.last_clear_call_ms, 0.0)
            self.assertGreaterEqual(alerter.last_backend_stop_ms, 0.0)
            self.assertEqual(alerter.current_level, 0)
            self.assertIn("stop", [e[0] for e in fake_sd.events])
            count_after_clear = len([e for e in fake_sd.events if e[0] == "play"])
            time.sleep(0.08)
            self.assertEqual(len([e for e in fake_sd.events if e[0] == "play"]), count_after_clear)
        finally:
            alerter.close()

    def test_05_race_clear_during_play_rechecks_generation_and_stops_backend(self) -> None:
        started = threading.Event()
        allow_finish = threading.Event()
        fake_sd = _FakeSoundDevice(
            play_started_event=started,
            allow_play_finish_event=allow_finish,
        )
        alerter = _make_alerter_with_fake_sd(fake_sd)
        try:
            self.assertTrue(alerter.trigger(2))
            self.assertTrue(started.wait(timeout=1.0))
            # Clear races while worker is inside sd.play()
            alerter.clear()
            allow_finish.set()
            alerter.flush_pending_audio()

            # Expect stop from clear() AND post-play stale-generation safety stop
            stops = [e for e in fake_sd.events if e[0] == "stop"]
            self.assertGreaterEqual(len(stops), 2)
        finally:
            allow_finish.set()
            alerter.close()

    def test_06_concurrent_trigger_clear_stress_bounded_single_worker_and_clean_shutdown(self) -> None:
        fake_sd = _FakeSoundDevice(play_delay_sec=0.002)
        alerter = _make_alerter_with_fake_sd(fake_sd)
        errors: list[Exception] = []

        def _spam_triggers() -> None:
            try:
                for i in range(60):
                    alerter.trigger((i % 3) + 1)
                    if i % 5 == 0:
                        alerter.clear()
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

        t1 = threading.Thread(target=_spam_triggers)
        t2 = threading.Thread(target=_spam_triggers)
        t1.start()
        t2.start()
        t1.join(timeout=3.0)
        t2.join(timeout=3.0)
        alerter.close()

        self.assertEqual(errors, [])
        self.assertEqual(alerter.workers_created, 1)
        if alerter._worker_thread is not None:
            self.assertFalse(alerter._worker_thread.is_alive())
        # Waveform cache cleared on close()
        self.assertIsNone(alerter.get_cached_waveform(1))

    def test_07_backend_exception_does_not_crash_worker_or_caller(self) -> None:
        fake_sd = _FakeSoundDevice(raise_on_play=True, raise_on_stop=True)
        alerter = _make_alerter_with_fake_sd(fake_sd)
        try:
            self.assertTrue(alerter.trigger(1))
            alerter.flush_pending_audio()
            alerter.clear()
            self.assertGreaterEqual(alerter.backend_error_count, 1)
            self.assertEqual(alerter.workers_created, 1)
        finally:
            alerter.close()

    def test_08_missing_audio_device_falls_back_to_visual_only_cleanly(self) -> None:
        real_import = builtins.__import__

        def _block_audio(name, *args, **kwargs):
            if name in ("sounddevice", "winsound"):
                raise ImportError(f"Blocked {name} for test")
            return real_import(name, *args, **kwargs)

        with mock.patch("builtins.__import__", side_effect=_block_audio):
            alerter = AlertSystem(enable_audio=True, config=BaselineConfig())
        try:
            self.assertEqual(alerter.backend_name, "visual_only")
            self.assertFalse(alerter.backend_supports_instant_interruption)
            self.assertTrue(alerter.trigger(1))
            alerter.clear()
        finally:
            alerter.close()

    def test_09_winsound_fallback_reports_limitation_and_respects_stop_event(self) -> None:
        fake_ws = mock.MagicMock()
        empty_sd = _FakeSoundDevice(device_count=0)
        with mock.patch.dict(sys.modules, {"sounddevice": empty_sd, "winsound": fake_ws}):
            alerter = AlertSystem(enable_audio=True, config=BaselineConfig())
        try:
            self.assertEqual(alerter.backend_name, "winsound")
            self.assertFalse(alerter.backend_supports_instant_interruption)
            stop_ev = threading.Event()
            stop_ev.set()
            alerter.preview_level(1, stop_event=stop_ev)
            self.assertEqual(fake_ws.Beep.call_count, 0)
        finally:
            alerter.close()

    def test_10_cli_test_audio_preview_no_webcam_or_model_needed(self) -> None:
        rc = cli_main.main(["--test-audio", "1", "--no-audio"])
        self.assertEqual(rc, 0)


class TestVietnameseLocalizationAndUnicodeHUD(unittest.TestCase):
    """Covers DMS-ML-03B Sections 7, 8, 9, and 16 localization, Unicode rendering, and HUD."""

    def test_01_canonical_localization_and_internal_enums_preserved(self) -> None:
        self.assertEqual(localize_mode("ear", compare_mode=False), "EAR")
        self.assertEqual(localize_mode("svm", compare_mode=False), "SVM")
        self.assertIn("So sánh", localize_mode("ear", compare_mode=True))
        self.assertEqual(localize_tracking_status("TRACKING_OK"), "Đang theo dõi")
        self.assertEqual(localize_tracking_status("TRACKING_LOST"), "Mất dấu khuôn mặt")
        self.assertEqual(localize_tracking_status("CAMERA_BLACK_FRAME"), "Không có hình ảnh camera")
        self.assertEqual(localize_eye_state("OPEN"), "Mắt mở")
        self.assertEqual(localize_eye_state("CLOSED"), "Mắt nhắm")
        self.assertEqual(localize_eye_state("UNKNOWN"), "Không xác định")
        self.assertEqual(localize_calibration_phase("WAITING_FACE"), "Đang chờ khuôn mặt")
        self.assertEqual(localize_calibration_phase("COLLECTING"), "Đang hiệu chuẩn")
        self.assertEqual(localize_calibration_phase("EXTENDING"), "Đang kéo dài hiệu chuẩn")
        self.assertEqual(localize_roi_quality("OK"), "Tốt")

        # Tracking loss MUST override "Bình thường"
        label_lost, sev_lost = resolve_primary_status_vi("TRACKING_LOST", 0, "NORMAL")
        self.assertEqual(label_lost, "Mất dấu khuôn mặt")
        self.assertEqual(sev_lost, "TRACKING_LOST")
        self.assertNotIn("Bình thường", label_lost)

        label_black, sev_black = resolve_primary_status_vi("CAMERA_BLACK_FRAME", 0, "NORMAL")
        self.assertEqual(label_black, "Không có hình ảnh camera")
        self.assertEqual(sev_black, "CAMERA_BLACK")

        self.assertNotEqual(ALERT_LEVEL_VI[1], ALERT_LEVEL_VI[2])
        self.assertNotEqual(ALERT_LEVEL_VI[2], ALERT_LEVEL_VI[3])
        self.assertIn("Giám sát tài xế", UI_LABELS_VI["app_title"])

        # Internal model labels & CSV schema columns remain strictly unchanged
        self.assertEqual(LABEL_OPEN, 0)
        self.assertEqual(LABEL_CLOSED, 1)
        self.assertIn("tracking_status", SessionLogger.HEADERS)
        self.assertIn("drowsiness_state", SessionLogger.HEADERS)
        self.assertIn("svm_agg_label", SessionLogger.HEADERS)

    def test_02_unicode_renderer_vietnamese_diacritics_fallback_and_bounded_cache(self) -> None:
        renderer = UnicodeTextRenderer(max_masks=16, max_fonts=4)
        canvas = np.zeros((120, 520, 3), dtype=np.uint8)
        sample = "Cảnh báo khẩn cấp — Giám sát tài xế (Đang hiệu chuẩn)"
        w, h = renderer.draw_text(canvas, sample, 12, 16, color_bgr=(255, 255, 255), size=18, bold=True)
        self.assertGreater(w, 100)
        self.assertGreater(h, 12)
        self.assertGreater(int(canvas.sum()), 0)
        self.assertTrue(renderer.has_truetype_unicode_font)

        # Bounded LRU eviction check
        for idx in range(30):
            renderer.draw_text(canvas, f"Mẫu kiểm thử {idx}: Đã mở mắt", 12, 50, color_bgr=(200, 220, 240), size=14)
        self.assertLessEqual(renderer.mask_cache_size, 16)
        self.assertLessEqual(renderer.font_cache_size, 4)

        # Invalid control chars / lone surrogate do not crash
        renderer.draw_text(canvas, "Test \x00 \ud800 hợp lệ", 12, 80, color_bgr=(255, 255, 255), size=14)

        # Missing font directory gracefully falls back to PIL default bitmap font
        fallback_renderer = UnicodeTextRenderer(font_dirs=[Path("Z:/nonexistent_font_dir_xyz")])
        self.assertFalse(fallback_renderer.has_truetype_unicode_font)
        fb_canvas = np.zeros((60, 240, 3), dtype=np.uint8)
        fw, fh = fallback_renderer.draw_text(fb_canvas, "Test Fallback", 5, 5, color_bgr=(255, 255, 255), size=14)
        self.assertGreater(fw, 0)
        self.assertGreater(fh, 0)
        renderer.clear_cache()
        self.assertEqual(renderer.mask_cache_size, 0)

    def test_03_hud_renders_all_alert_levels_compare_debug_roi_and_resize_regression(self) -> None:
        base_frame = np.full((480, 640, 3), 40, dtype=np.uint8)
        dummy_patch = np.full((48, 48, 3), 128, dtype=np.uint8)
        dummy_roi = DualEyeROIResult(
            left=EyeROIResult(
                side="left",
                roi_bgr=dummy_patch,
                roi_valid=True,
                quality_status="OK",
                reason_code="OK",
                bbox_xyxy=(10, 10, 58, 58),
            ),
            right=EyeROIResult(
                side="right",
                roi_bgr=dummy_patch,
                roi_valid=True,
                quality_status="OK",
                reason_code="OK",
                bbox_xyxy=(70, 10, 118, 58),
            ),
            extraction_latency_ms=0.4,
        )
        dummy_svm = DualEyeSVMOutput(
            left=EyeSVMOutput("left", "CLOSED", 0.82, True, "OK", "OK", 0.35),
            right=EyeSVMOutput("right", "CLOSED", 0.74, True, "OK", "OK", 0.35),
            aggregate_label="CLOSED",
            aggregate_margin=0.78,
            aggregation_reason="BOTH_VALID_MEAN_MARGIN",
            total_inference_ms=0.70,
        )
        cal_prog = CalibrationProgressInfo(
            phase="COLLECTING",
            progress=0.6,
            sample_count=15,
            min_samples=25,
            elapsed_sec=2.1,
            max_duration_sec=10.0,
        )

        for level, drowsy_state in (
            (0, "NORMAL"),
            (1, "PROLONGED_EYE_CLOSURE"),
            (2, "DROWSINESS_WARNING"),
            (3, "DROWSINESS_WARNING"),
        ):
            frame = base_frame.copy()
            snap = DriverStateSnapshot(
                timestamp_sec=10.0,
                dt_sec=0.033,
                tracking_status="TRACKING_OK",
                eye_state="CLOSED" if level > 0 else "OPEN",
                drowsiness_state=drowsy_state,
                head_state="EXPERIMENTAL_DISABLED",
                alert_level=level,
                ear_left=0.14 if level > 0 else 0.29,
                ear_right=0.14 if level > 0 else 0.29,
                ear_avg=0.14 if level > 0 else 0.29,
                ear_threshold=0.23,
                mar=0.22,
                rel_pitch_deg=0.0,
                rel_yaw_deg=0.0,
                rel_roll_deg=0.0,
                observed_closed_sec=0.0 if level == 0 else float(level) * 1.4,
                closure_evidence_sec=0.0 if level == 0 else float(level) * 1.4,
                head_deviation_sec=0.0,
                tracking_lost_sec=0.0,
                blink_count=5,
                episode_count=1 if level >= 1 else 0,
                active_mode="ear",
                ear_eye_state="CLOSED" if level > 0 else "OPEN",
            )
            draw_hud(
                frame,
                snap,
                fps=29.8,
                mar_threshold=0.75,
                calibration_progress=0.6 if level == 0 else None,
                calibrated=(level > 0),
                calibration_status="OK" if level > 0 else None,
                calibration_info=cal_prog if level == 0 else None,
                compare_mode=True,
                debug_roi=True,
                dual_roi=dummy_roi,
                svm_output=dummy_svm,
            )
            self.assertEqual(frame.shape, (480, 640, 3))
            self.assertGreater(int(np.abs(frame.astype(np.int16) - base_frame.astype(np.int16)).sum()), 0)

            resized = fit_frame_to_window(frame, 1920, 1080)
            self.assertEqual(resized.shape, (1080, 1920, 3))


class TestWindowsLaunchersRealCmd(unittest.TestCase):
    """Real Windows cmd.exe verification for simplified setup.bat and run.bat."""

    def _run_cmd(
        self,
        bat_path: Path,
        stdin_text: str,
        *,
        cwd: Path,
        timeout: int = 20,
    ) -> subprocess.CompletedProcess[str]:
        env = os.environ.copy()
        env["DMS_NO_PAUSE"] = "1"
        return subprocess.run(
            ["cmd.exe", "/c", str(bat_path)],
            input=stdin_text,
            text=True,
            capture_output=True,
            cwd=str(cwd),
            env=env,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )

    def test_01_only_two_simplified_bat_files_exist_at_root(self) -> None:
        bat_files = sorted(p.name.lower() for p in PROJECT_ROOT.glob("*.bat"))
        self.assertEqual(bat_files, ["run.bat", "setup.bat"])
        for name in ("run.bat", "setup.bat"):
            raw = (PROJECT_ROOT / name).read_bytes()
            self.assertFalse(raw.startswith(b"\xef\xbb\xbf"), f"{name} must not have UTF-8 BOM")
            self.assertIn(b"\r\n", raw, f"{name} must use CRLF line endings")
            self.assertNotIn(b"D:\\Giam_Sat_Tai_Xe", raw, f"{name} must not hardcode absolute drive path")

    def test_02_run_bat_simplified_unified_menu_and_exit_zero(self) -> None:
        with tempfile.TemporaryDirectory() as other_cwd:
            res = self._run_cmd(PROJECT_ROOT / "run.bat", "0\r\n", cwd=Path(other_cwd))
            self.assertEqual(res.returncode, 0, msg=res.stdout + res.stderr)
            self.assertIn("GIÁM SÁT TÀI XẾ", res.stdout)
            self.assertIn("[1] Giám sát trực tiếp bằng camera", res.stdout)
            self.assertIn("[2] Phân tích video có sẵn", res.stdout)
            self.assertIn("[3] Nghe thử âm thanh cảnh báo", res.stdout)
            self.assertIn("[0] Thoát", res.stdout)
            # Ensure separate technical EAR/SVM mode choices were removed from user menu
            self.assertNotIn("[4]", res.stdout)
            self.assertNotIn("[5]", res.stdout)

        # Verify exact unified CLI commands wired inside run.bat
        bat_text = (PROJECT_ROOT / "run.bat").read_text(encoding="utf-8")
        self.assertIn("main.py --source 0 --mode ear --calibrate --compare --debug-roi", bat_text)
        self.assertIn("main.py --source-prompt --mode ear --compare --debug-roi", bat_text)

    def test_03_setup_bat_preserves_existing_venv_and_runs_pip_check(self) -> None:
        with tempfile.TemporaryDirectory() as other_cwd:
            res = self._run_cmd(PROJECT_ROOT / "setup.bat", "N\r\n", cwd=Path(other_cwd))
            self.assertEqual(res.returncode, 0, msg=res.stdout + res.stderr)
            self.assertIn("Giữ nguyên .venv hiện tại", res.stdout)
            self.assertIn("No broken requirements found", res.stdout)

    def test_04_run_bat_handles_spaces_in_project_path_and_missing_venv(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            spaced_dir = Path(tmp) / "Project Folder With Spaces"
            spaced_dir.mkdir(parents=True)
            bat_copy = spaced_dir / "run.bat"
            shutil.copy2(PROJECT_ROOT / "run.bat", bat_copy)

            res = self._run_cmd(bat_copy, "", cwd=Path(tmp))
            self.assertEqual(res.returncode, 1)
            self.assertIn("setup.bat", res.stdout)

    def test_05_run_bat_unified_model_check_reports_missing_svm_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sandbox = Path(tmp) / "DMS Sandbox Space"
            (sandbox / ".venv" / "Scripts").mkdir(parents=True)
            (sandbox / "models").mkdir(parents=True)
            shutil.copy2(PROJECT_ROOT / "run.bat", sandbox / "run.bat")
            (sandbox / ".venv" / "Scripts" / "python.exe").write_bytes(b"")
            (sandbox / "main.py").write_text("print('stub')\n", encoding="utf-8")
            (sandbox / "models" / "face_landmarker.task").write_bytes(b"dummy")

            # Option 1 (unified camera monitor) -> fails cleanly reporting missing SVM model, then 0 to exit
            res = self._run_cmd(sandbox / "run.bat", "10\r\n", cwd=Path(tmp))
            self.assertEqual(res.returncode, 0, msg=res.stdout + res.stderr)
            self.assertIn("Thiếu model SVM", res.stdout)
            self.assertIn("CLI", res.stdout)

    def test_07_unified_cli_command_runs_single_pipeline_with_compare_and_debug_roi(self) -> None:
        import cv2
        from skimage import data as skdata

        with tempfile.TemporaryDirectory() as tmp:
            vid_path = Path(tmp) / "unified_smoke.avi"
            face_bgr = cv2.cvtColor(skdata.astronaut(), cv2.COLOR_RGB2BGR)
            h, w = face_bgr.shape[:2]
            writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (w, h))
            try:
                for _ in range(4):
                    writer.write(face_bgr)
            finally:
                writer.release()

            rc = cli_main.main(
                [
                    "--source",
                    str(vid_path),
                    "--mode",
                    "ear",
                    "--compare",
                    "--debug-roi",
                    "--headless",
                    "--no-log",
                    "--no-audio",
                    "--max-frames",
                    "3",
                ]
            )
            self.assertEqual(rc, 0)

    def test_08_run_bat_executes_options_1_2_3_0_and_runtime_error_real_cmd(self) -> None:
        """RED->GREEN regression: actually runs run.bat branches 1, 2, 3, 0 & error pause in cmd.exe."""
        import json

        with tempfile.TemporaryDirectory() as tmp:
            sandbox = Path(tmp) / "DMS Real Branch Test"
            (sandbox / "models").mkdir(parents=True)
            venv_junction = sandbox / ".venv"
            subprocess.run(
                ["cmd.exe", "/c", "mklink", "/J", str(venv_junction), str(PROJECT_ROOT / ".venv")],
                check=True,
                capture_output=True,
            )
            try:
                shutil.copy2(PROJECT_ROOT / "run.bat", sandbox / "run.bat")
                (sandbox / "models" / "face_landmarker.task").write_bytes(b"stub")
                (sandbox / "models" / "eye_state_svm.joblib").write_bytes(b"stub")
                (sandbox / "models" / "eye_state_svm.metadata.json").write_text("{}", encoding="utf-8")
                (sandbox / "main.py").write_text(
                    "import json, os, sys\n"
                    "print('STUB_MAIN_ARGV=' + json.dumps(sys.argv[1:]))\n"
                    "if os.environ.get('STUB_FAIL') == '1':\n"
                    "    print('Simulated runtime traceback', file=sys.stderr)\n"
                    "    raise SystemExit(2)\n",
                    encoding="utf-8",
                )

                # 1) Option 1 (camera), Option 2 (video), Option 3->1/2/3 (audio L1/L2/L3), Option 0 (exit)
                res = self._run_cmd(sandbox / "run.bat", "123132330\r\n", cwd=sandbox)
                self.assertEqual(res.returncode, 0, msg=res.stdout + "\nSTDERR:\n" + res.stderr)
                self.assertEqual(
                    res.stderr.strip(),
                    "",
                    msg=f"Unexpected cmd.exe stderr (e.g. unescaped pipe/metacharacter):\n{res.stderr}",
                )
                self.assertIn(
                    'STUB_MAIN_ARGV=["--source", "0", "--mode", "ear", "--calibrate", "--compare", "--debug-roi"]',
                    res.stdout,
                )
                self.assertIn(
                    'STUB_MAIN_ARGV=["--source-prompt", "--mode", "ear", "--compare", "--debug-roi"]',
                    res.stdout,
                )
                self.assertIn('STUB_MAIN_ARGV=["--test-audio", "1"]', res.stdout)
                self.assertIn('STUB_MAIN_ARGV=["--test-audio", "2"]', res.stdout)
                self.assertIn('STUB_MAIN_ARGV=["--test-audio", "3"]', res.stdout)
                # Verify normal completion returns cleanly to menu multiple times
                self.assertGreaterEqual(res.stdout.count("Chọn chức năng [0-3]:"), 6)

                # 2) Runtime error handling WITHOUT DMS_NO_PAUSE: must display error, pause, and return to menu
                env_err = os.environ.copy()
                env_err.pop("DMS_NO_PAUSE", None)
                env_err["STUB_FAIL"] = "1"
                res_err = subprocess.run(
                    ["cmd.exe", "/c", str(sandbox / "run.bat")],
                    input="1\r\n\r\n0\r\n",
                    text=True,
                    capture_output=True,
                    cwd=str(sandbox),
                    env=env_err,
                    encoding="utf-8",
                    errors="replace",
                    timeout=20,
                )
                self.assertEqual(res_err.returncode, 0, msg=res_err.stdout + res_err.stderr)
                self.assertIn("Simulated runtime traceback", res_err.stderr)
                self.assertIn("mã lỗi 2", res_err.stdout)
                self.assertIn("Press any key to continue", res_err.stdout)
                self.assertGreaterEqual(res_err.stdout.count("Chọn chức năng [0-3]:"), 2)
            finally:
                # Remove junction cleanly without deleting target .venv contents
                if venv_junction.exists():
                    os.rmdir(venv_junction)

    def test_06_video_source_prompt_resists_shell_injection_and_spaces(self) -> None:
        injected_marker = Path(tempfile.gettempdir()) / "dms_shell_injection_should_not_exist.txt"
        if injected_marker.exists():
            injected_marker.unlink()

        payload = f'"C:\\nonexistent folder\\video & echo PWNED > {injected_marker}.mp4"'
        with mock.patch("builtins.input", return_value=payload):
            with self.assertRaises(FileNotFoundError):
                cli_main._resolve_video_path_from_stdin()
        self.assertFalse(injected_marker.exists())

        with tempfile.TemporaryDirectory() as tmp:
            spaced_video = Path(tmp) / "my test video (Nhóm 13).mp4"
            spaced_video.write_bytes(b"placeholder")
            with mock.patch("builtins.input", return_value=f'"{spaced_video}"'):
                resolved = cli_main._resolve_video_path_from_stdin()
            self.assertEqual(Path(resolved), spaced_video)


if __name__ == "__main__":
    unittest.main()
