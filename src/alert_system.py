"""Non-blocking audio/visual alert manager for Windows.

Origin: ADAPTED from A1 (murugavel03/AI-Driver-Drowsiness-Distraction-Monitor,
commit 0863f68d29bc67cc84259d56567799db9bcac574, utils/alert_system.py, MIT License).
Copyright (c) 2026 Murugavel J (MIT License) - preserved per THIRD_PARTY_NOTICES.md.

Key fixes & upgrades for DMS-BASE-01:
- Removed pygame dependency and blocking pygame.time.wait / time.sleep calls.
- Primary audio backend: sounddevice (already installed in .venv, MIT) with
  pre-synthesized NumPy sine waves played via blocking=False (non-blocking).
- Fallback backend: stdlib winsound.Beep in a single non-blocking daemon thread
  with busy guard; graceful degradation to visual-only if audio is unavailable.
- Priority-aware cooldown: escalating to a higher alert level (e.g., 1 -> 2)
  immediately bypasses lower-level cooldown instead of being suppressed.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Callable

import numpy as np


logger = logging.getLogger("giam_sat_tai_xe.alert")


class AlertSystem:
    """Thread-safe, non-blocking alert manager with priority escalation."""

    LEVELS: dict[int, dict[str, object]] = {
        1: {"name": "PROLONGED_EYE_CLOSURE", "freq_hz": 880, "duration_ms": 220},
        2: {"name": "DROWSINESS_WARNING", "freq_hz": 1320, "duration_ms": 420},
    }

    def __init__(
        self,
        cooldown_sec: float = 2.0,
        enable_audio: bool = True,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.cooldown_sec = float(cooldown_sec)
        self.enable_audio = bool(enable_audio)
        self._clock = clock
        self._lock = threading.Lock()
        self._last_alert_time: float = -1e9
        self._last_alert_level: int = 0
        self.current_level: int = 0

        self._backend: str = "disabled"
        self._sd = None
        self._winsound = None
        self._tones: dict[int, np.ndarray] = {}
        self._sample_rate: int = 44100
        self._play_lock = threading.Lock()
        self._last_worker: threading.Thread | None = None
        self._winsound_busy = threading.Event()

        if self.enable_audio:
            self._init_audio_backend()

    @property
    def backend_name(self) -> str:
        return self._backend

    def _synthesize_tone(self, freq_hz: int, duration_ms: int, volume: float = 0.35) -> np.ndarray:
        n_samples = max(1, int(self._sample_rate * duration_ms / 1000))
        t = np.linspace(0.0, duration_ms / 1000.0, n_samples, endpoint=False, dtype=np.float32)
        wave = np.sin(2.0 * np.pi * float(freq_hz) * t, dtype=np.float32) * float(volume)
        # Apply brief fade-in/out to prevent speaker click
        fade = min(200, n_samples // 10)
        if fade > 0:
            ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
            wave[:fade] *= ramp
            wave[-fade:] *= ramp[::-1]
        return wave

    def _init_audio_backend(self) -> None:
        try:
            import sounddevice as sd

            devices = sd.query_devices()
            if len(devices) > 0:
                self._sd = sd
                for lvl, info in self.LEVELS.items():
                    self._tones[lvl] = self._synthesize_tone(
                        int(info["freq_hz"]), int(info["duration_ms"])
                    )
                self._backend = "sounddevice"
                return
        except Exception as exc:
            logger.warning("sounddevice unavailable, falling back to winsound: %s", exc)

        try:
            import winsound

            self._winsound = winsound
            self._backend = "winsound"
        except Exception as exc:
            logger.warning("winsound unavailable; running in visual-only mode: %s", exc)
            self._backend = "visual_only"

    def trigger(self, level: int) -> bool:
        """Trigger non-blocking alert for level >= 1; returns True if fired."""
        if level <= 0:
            self.clear()
            return False

        now = self._clock()
        with self._lock:
            is_escalation = level > self._last_alert_level and self.current_level > 0
            in_cooldown = (now - self._last_alert_time) < self.cooldown_sec
            if in_cooldown and not is_escalation:
                self.current_level = max(self.current_level, level)
                return False

            self._last_alert_time = now
            self._last_alert_level = level
            self.current_level = level

        if self.enable_audio:
            self._play_nonblocking(level)
        return True

    def _play_nonblocking(self, level: int) -> None:
        if self._backend == "sounddevice" and self._sd is not None:
            wave = self._tones.get(level)
            if wave is None:
                wave = self._tones.get(1)
            if wave is None:
                return

            def _sd_worker() -> None:
                with self._play_lock:
                    try:
                        self._sd.play(wave, samplerate=self._sample_rate, blocking=False)
                    except Exception as exc:
                        logger.warning("sounddevice playback failed: %s", exc)

            worker = threading.Thread(target=_sd_worker, daemon=True)
            self._last_worker = worker
            worker.start()
            return

        if self._backend == "winsound" and self._winsound is not None:
            if self._winsound_busy.is_set():
                return
            info = self.LEVELS.get(level, self.LEVELS[1])
            freq = int(info["freq_hz"])
            dur = int(info["duration_ms"])

            def _worker() -> None:
                self._winsound_busy.set()
                try:
                    self._winsound.Beep(freq, dur)
                except Exception as exc:
                    logger.warning("winsound Beep failed: %s", exc)
                finally:
                    self._winsound_busy.clear()

            threading.Thread(target=_worker, daemon=True).start()

    def clear(self) -> None:
        with self._lock:
            self.current_level = 0
            self._last_alert_level = 0

    def flush_pending_audio(self, timeout_sec: float = 1.0) -> None:
        """Wait briefly for the latest audio dispatch thread (useful for tests/cleanup)."""
        worker = self._last_worker
        if worker is not None and worker.is_alive():
            worker.join(timeout=timeout_sec)

    def close(self) -> None:
        self.clear()
        self.flush_pending_audio(timeout_sec=1.0)
        if self._backend == "sounddevice" and self._sd is not None:
            try:
                self._sd.stop()
            except Exception as exc:
                logger.warning("sounddevice stop failed: %s", exc)
