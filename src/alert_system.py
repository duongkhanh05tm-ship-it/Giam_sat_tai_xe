"""Non-blocking, single-worker escalating audio alert manager for Windows.

Origin: ADAPTED from A1 (murugavel03/AI-Driver-Drowsiness-Distraction-Monitor,
commit 0863f68d29bc67cc84259d56567799db9bcac574, utils/alert_system.py, MIT License).
Copyright (c) 2026 Murugavel J (MIT License) - preserved per THIRD_PARTY_NOTICES.md.

Upgrades for DMS-BASE-03:
- 3 configurable escalation levels with bounded volume & pulse duration:
    Level 1 (>= 1.2s): single beep,  repeat 2.0s
    Level 2 (>= 2.0s): double beep,  repeat 1.0s
    Level 3 (>= 4.0s): rapid 3-beep, repeat 0.5s
- Single bounded daemon worker thread + 1-slot latest-job state + generation token:
    * Zero unbounded thread spawning.
    * Zero stale audio backlog queue.
    * Higher-level escalation immediately bypasses lower-level repeat cooldown.
    * clear() invalidates generation token, drops pending job, and calls sd.stop()
      so no stale audio from a previous episode plays after eye-open recovery.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Callable

import numpy as np


logger = logging.getLogger("giam_sat_tai_xe.alert")


class AlertSystem:
    """Thread-safe, bounded single-worker alert manager with 3-level escalation."""

    # Bounded, non-exponential audio patterns: (freq_hz, pulse_ms, pulses, gap_ms, volume)
    LEVEL_PATTERNS: dict[int, dict[str, object]] = {
        1: {
            "name": "PROLONGED_EYE_CLOSURE_L1",
            "freq_hz": 880,
            "pulse_ms": 180,
            "pulses": 1,
            "gap_ms": 0,
            "volume": 0.30,
        },
        2: {
            "name": "DROWSINESS_WARNING_L2",
            "freq_hz": 1100,
            "pulse_ms": 140,
            "pulses": 2,
            "gap_ms": 75,
            "volume": 0.35,
        },
        3: {
            "name": "DROWSINESS_WARNING_L3",
            "freq_hz": 1320,
            "pulse_ms": 90,
            "pulses": 3,
            "gap_ms": 50,
            "volume": 0.40,
        },
    }

    def __init__(
        self,
        cooldown_sec: float = 2.0,
        enable_audio: bool = True,
        clock: Callable[[], float] = time.monotonic,
        repeat_intervals: dict[int, float] | None = None,
    ) -> None:
        self.cooldown_sec = float(cooldown_sec)
        self.enable_audio = bool(enable_audio)
        self._clock = clock

        default_repeats = {
            1: max(0.1, float(cooldown_sec)),
            2: min(1.0, max(0.1, float(cooldown_sec))),
            3: min(0.5, max(0.1, float(cooldown_sec))),
        }
        if repeat_intervals is not None:
            for lvl, sec in repeat_intervals.items():
                default_repeats[int(lvl)] = max(0.1, float(sec))
        self._repeat_intervals: dict[int, float] = default_repeats

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._stop_event = threading.Event()
        self._closed = False

        self._last_alert_time: float = -1e9
        self._last_alert_level: int = 0
        self.current_level: int = 0
        self._generation: int = 0
        self._pending_job: tuple[int, int] | None = None
        self._is_dispatching: bool = False

        self._backend: str = "disabled"
        self._sd = None
        self._winsound = None
        self._tones: dict[int, np.ndarray] = {}
        self._sample_rate: int = 44100
        self._worker_thread: threading.Thread | None = None
        self._workers_created: int = 0

        if self.enable_audio:
            self._init_audio_backend()
            if self._backend in ("sounddevice", "winsound"):
                self._start_worker()

    @property
    def backend_name(self) -> str:
        return self._backend

    @property
    def workers_created(self) -> int:
        return self._workers_created

    @property
    def worker_alive(self) -> bool:
        return self._worker_thread is not None and self._worker_thread.is_alive()

    def _synthesize_pattern(
        self,
        freq_hz: int,
        pulse_ms: int,
        pulses: int,
        gap_ms: int,
        volume: float,
    ) -> np.ndarray:
        """Pre-synthesize a bounded multi-pulse sine waveform with smooth fade edges."""
        vol = float(np.clip(volume, 0.05, 0.45))
        n_pulse = max(1, int(self._sample_rate * pulse_ms / 1000))
        t = np.linspace(0.0, pulse_ms / 1000.0, n_pulse, endpoint=False, dtype=np.float32)
        pulse = np.sin(2.0 * np.pi * float(freq_hz) * t, dtype=np.float32) * vol

        fade = min(200, n_pulse // 10)
        if fade > 0:
            ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
            pulse[:fade] *= ramp
            pulse[-fade:] *= ramp[::-1]

        if pulses <= 1:
            return pulse

        gap = np.zeros(max(1, int(self._sample_rate * gap_ms / 1000)), dtype=np.float32)
        parts: list[np.ndarray] = []
        for idx in range(pulses):
            parts.append(pulse)
            if idx < pulses - 1:
                parts.append(gap)
        return np.concatenate(parts)

    def _init_audio_backend(self) -> None:
        try:
            import sounddevice as sd

            devices = sd.query_devices()
            if len(devices) > 0:
                self._sd = sd
                for lvl, pat in self.LEVEL_PATTERNS.items():
                    self._tones[lvl] = self._synthesize_pattern(
                        freq_hz=int(pat["freq_hz"]),
                        pulse_ms=int(pat["pulse_ms"]),
                        pulses=int(pat["pulses"]),
                        gap_ms=int(pat["gap_ms"]),
                        volume=float(pat["volume"]),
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

    def _start_worker(self) -> None:
        worker = threading.Thread(
            target=self._worker_loop,
            name="AlertAudioWorker",
            daemon=True,
        )
        self._worker_thread = worker
        self._workers_created += 1
        worker.start()

    def _worker_loop(self) -> None:
        while True:
            with self._cond:
                while self._pending_job is None and not self._stop_event.is_set():
                    self._cond.wait(timeout=0.5)
                if self._stop_event.is_set():
                    return
                job = self._pending_job
                self._pending_job = None
                if job is None:
                    continue
                level, job_gen = job
                if job_gen != self._generation:
                    continue
                self._is_dispatching = True

            try:
                self._dispatch_to_backend(level, job_gen)
            finally:
                with self._cond:
                    self._is_dispatching = False
                    self._cond.notify_all()

    def _dispatch_to_backend(self, level: int, job_gen: int) -> None:
        if self._backend == "sounddevice" and self._sd is not None:
            wave = self._tones.get(level)
            if wave is None:
                wave = self._tones.get(1)
            if wave is None:
                return
            with self._lock:
                if job_gen != self._generation or self._stop_event.is_set():
                    return
            try:
                self._sd.play(wave, samplerate=self._sample_rate, blocking=False)
            except Exception as exc:
                logger.warning("sounddevice playback failed: %s", exc)
            return

        if self._backend == "winsound" and self._winsound is not None:
            pat = self.LEVEL_PATTERNS.get(level)
            if pat is None:
                pat = self.LEVEL_PATTERNS[1]
            freq = int(pat["freq_hz"])
            pulse_ms = int(pat["pulse_ms"])
            pulses = int(pat["pulses"])
            gap_sec = int(pat["gap_ms"]) / 1000.0
            for idx in range(pulses):
                with self._lock:
                    if job_gen != self._generation or self._stop_event.is_set():
                        return
                try:
                    self._winsound.Beep(freq, pulse_ms)
                except Exception as exc:
                    logger.warning("winsound Beep failed: %s", exc)
                    return
                if idx < pulses - 1 and gap_sec > 0.0:
                    if self._stop_event.wait(timeout=gap_sec):
                        return

    def _stop_backend_playback(self) -> None:
        if self._backend == "sounddevice" and self._sd is not None:
            try:
                self._sd.stop()
            except Exception as exc:
                logger.warning("sounddevice stop failed: %s", exc)

    def trigger(self, level: int) -> bool:
        """Schedule non-blocking alert for level >= 1; higher level bypasses lower cooldown."""
        if level <= 0:
            self.clear()
            return False

        clamped_level = int(level)
        repeat_sec = self._repeat_intervals.get(
            clamped_level, self._repeat_intervals.get(1, self.cooldown_sec)
        )
        now = self._clock()

        with self._cond:
            if self._closed:
                return False

            is_escalation = clamped_level > self._last_alert_level and self.current_level > 0
            in_cooldown = (now - self._last_alert_time) < repeat_sec
            if in_cooldown and not is_escalation:
                self.current_level = max(self.current_level, clamped_level)
                return False

            self._last_alert_time = now
            self._last_alert_level = clamped_level
            self.current_level = clamped_level
            if is_escalation:
                self._generation += 1

            if self.enable_audio and self._worker_thread is not None:
                self._pending_job = (clamped_level, self._generation)
                self._cond.notify_all()
            return True

    def clear(self) -> None:
        """Cancel any pending audio alert, invalidate old episode tokens, and stop playback."""
        need_stop = False
        with self._cond:
            if self.current_level > 0 or self._pending_job is not None or self._is_dispatching:
                need_stop = True
            self._generation += 1
            self._pending_job = None
            self.current_level = 0
            self._last_alert_level = 0
            self._cond.notify_all()

        if need_stop:
            self._stop_backend_playback()

    def flush_pending_audio(self, timeout_sec: float = 1.0) -> None:
        """Wait until the single worker finishes the current slot (deterministic tests)."""
        deadline = time.monotonic() + max(0.05, float(timeout_sec))
        with self._cond:
            while (
                (self._pending_job is not None or self._is_dispatching)
                and not self._stop_event.is_set()
            ):
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    break
                self._cond.wait(timeout=remaining)

    def close(self) -> None:
        """Stop playback, shut down the single worker thread, and release resources."""
        with self._cond:
            self._closed = True
            self._generation += 1
            self._pending_job = None
            self.current_level = 0
            self._last_alert_level = 0
            self._stop_event.set()
            self._cond.notify_all()

        self._stop_backend_playback()

        worker = self._worker_thread
        if worker is not None and worker.is_alive():
            worker.join(timeout=1.5)
