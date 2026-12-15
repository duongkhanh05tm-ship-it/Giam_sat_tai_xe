"""Non-blocking, single-worker escalating audio alert engine for Windows (DMS-ML-03B).

Origin: ADAPTED from A1 (murugavel03/AI-Driver-Drowsiness-Distraction-Monitor,
commit 0863f68d29bc67cc84259d56567799db9bcac574, utils/alert_system.py, MIT License).
Copyright (c) 2026 Murugavel J (MIT License) - preserved per THIRD_PARTY_NOTICES.md.

Upgrades for DMS-ML-03B (Experimental defaults, bounded volume, single canonical engine):
- Distinct multi-second escalating patterns (all repeat intervals are START-TO-START):
    * Level 1 (Nhắc nhở, >= 1.2s): 2 long 700ms tones @ 880 Hz with 200ms gap (1.60s, repeat 3.0s)
    * Level 2 (Cảnh báo nguy hiểm, >= 2.0s): alternating 900/1200 Hz (8x250ms = 2.00s, repeat 2.40s)
    * Level 3 (Cảnh báo khẩn cấp, >= 4.0s): continuous FM siren 850-1500 Hz (4x600ms = 2.40s, repeat 2.65s)
- Bounded waveform cache owned by AlertSystem (3 entries: {1, 2, 3}), pre-synthesized ONCE at init.
- Single bounded daemon worker thread + 1-slot latest-job state + generation token:
    * Zero unbounded thread spawning and zero backlog queue.
    * Priority escalation immediately interrupts lower-level playback via backend stop() before dispatch.
    * clear() invalidates generation token, drops pending job, and stops playback outside lock;
      post-play generation re-check protects against clear-during-play race conditions.
    * winsound fallback slices playback into <=150ms chunks with generation checks between slices
      (honestly reports backend_supports_instant_interruption=False because Win32 Beep is synchronous).
- Reused directly by CLI audio preview (`main.py --test-audio 1|2|3`) with zero duplicated synthesis.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import threading
import time
from typing import Callable

import numpy as np

from src.config import BaselineConfig


logger = logging.getLogger("giam_sat_tai_xe.alert")

# Distinct calm audio key for head-orientation distraction (strictly lower priority than Eye L1/L2/L3)
HEAD_DISTRACTION_AUDIO_KEY = 10


def alert_priority_rank(level: int) -> int:
    """Strict priority ranking: Eye L3 (4) > Eye L2 (3) > Eye L1 (2) > Head Distraction (1) > None (0)."""
    lvl = int(level)
    if lvl <= 0:
        return 0
    if lvl == HEAD_DISTRACTION_AUDIO_KEY:
        return 1
    if lvl == 1:
        return 2
    if lvl == 2:
        return 3
    return 4


@dataclass(frozen=True)
class AudioPatternSpec:
    """Immutable specification for one synthesized alert pattern."""

    level: int
    name: str
    kind: str  # "dual_tone" | "alternating" | "siren"
    duration_sec: float
    repeat_interval_sec: float  # Start-to-start cadence
    volume: float
    freq_low_hz: float
    freq_high_hz: float
    segment_ms: int
    segments: int
    gap_ms: int
    fade_ms: int


def _apply_smooth_fade(samples: np.ndarray, sample_rate: int, fade_ms: int) -> np.ndarray:
    """Apply linear fade-in and fade-out to eliminate click/pop artifacts at waveform edges."""
    if samples.size == 0 or fade_ms <= 0:
        return samples
    n_fade = min(int(round(sample_rate * fade_ms / 1000.0)), samples.size // 2)
    if n_fade <= 1:
        return samples
    out = samples.copy()
    ramp = np.linspace(0.0, 1.0, n_fade, dtype=np.float32)
    out[:n_fade] *= ramp
    out[-n_fade:] *= ramp[::-1]
    return out


def validate_waveform(wave: np.ndarray, max_amplitude: float) -> np.ndarray:
    """Verify waveform dtype, finiteness, non-empty size, and non-clipping amplitude bounds."""
    if not isinstance(wave, np.ndarray) or wave.ndim != 1 or wave.size == 0:
        raise ValueError("Synthesized waveform must be a non-empty 1D numpy.ndarray.")
    if wave.dtype != np.float32:
        raise ValueError(f"Synthesized waveform must be float32, got {wave.dtype}")
    if not np.all(np.isfinite(wave)):
        raise ValueError("Synthesized waveform contains NaN or Inf values.")
    peak = float(np.max(np.abs(wave)))
    cap = min(0.99, float(max_amplitude) + 1e-4)
    if peak > cap:
        raise ValueError(f"Synthesized waveform peak {peak:.4f} exceeds safe cap {cap:.4f}.")
    return np.ascontiguousarray(wave, dtype=np.float32)


def synthesize_pattern_waveform(
    spec: AudioPatternSpec,
    sample_rate: int = 44100,
    max_volume: float = 0.45,
) -> np.ndarray:
    """Synthesize a bounded, click-free float32 mono waveform for Level 1, 2, or 3."""
    if sample_rate < 8000:
        raise ValueError(f"sample_rate must be >= 8000, got {sample_rate}")
    vol = float(np.clip(spec.volume, 0.01, min(0.80, float(max_volume))))

    if spec.kind == "dual_tone":
        n_pulse = max(1, int(round(sample_rate * spec.segment_ms / 1000.0)))
        t = np.arange(n_pulse, dtype=np.float64) / float(sample_rate)
        # Fundamental + subtle 2nd harmonic (normalized cleanly to stay strictly <= vol)
        raw = 0.85 * np.sin(2.0 * np.pi * spec.freq_low_hz * t) + 0.15 * np.sin(
            2.0 * np.pi * (2.0 * spec.freq_low_hz) * t
        )
        pulse = (raw.astype(np.float32) / max(float(np.max(np.abs(raw))), 1e-6)) * vol
        pulse = _apply_smooth_fade(pulse, sample_rate, spec.fade_ms)

        if spec.segments <= 1:
            return validate_waveform(pulse, max_volume)

        gap = np.zeros(max(0, int(round(sample_rate * spec.gap_ms / 1000.0))), dtype=np.float32)
        parts: list[np.ndarray] = []
        for idx in range(spec.segments):
            parts.append(pulse)
            if idx < spec.segments - 1 and gap.size > 0:
                parts.append(gap)
        return validate_waveform(np.concatenate(parts), max_volume)

    if spec.kind == "alternating":
        n_seg = max(1, int(round(sample_rate * spec.segment_ms / 1000.0)))
        t = np.arange(n_seg, dtype=np.float64) / float(sample_rate)
        seg_fade = min(spec.fade_ms, max(5, spec.segment_ms // 8))
        parts = []
        for idx in range(spec.segments):
            freq = spec.freq_low_hz if (idx % 2 == 0) else spec.freq_high_hz
            raw = 0.82 * np.sin(2.0 * np.pi * freq * t) + 0.18 * np.sin(2.0 * np.pi * (2.0 * freq) * t)
            seg = (raw.astype(np.float32) / max(float(np.max(np.abs(raw))), 1e-6)) * vol
            seg = _apply_smooth_fade(seg, sample_rate, seg_fade)
            parts.append(seg)
        return validate_waveform(np.concatenate(parts), max_volume)

    if spec.kind == "siren":
        total_samples = max(1, int(round(sample_rate * spec.duration_sec)))
        t = np.arange(total_samples, dtype=np.float64) / float(sample_rate)
        cycle_sec = max(0.1, spec.segment_ms / 1000.0)
        # Smooth sinusoidal FM sweep between freq_low_hz and freq_high_hz (continuous phase -> zero clicks)
        sweep_01 = 0.5 * (1.0 - np.cos(2.0 * np.pi * t / cycle_sec))
        inst_freq = spec.freq_low_hz + (spec.freq_high_hz - spec.freq_low_hz) * sweep_01
        phase = 2.0 * np.pi * np.cumsum(inst_freq) / float(sample_rate)
        raw = 0.80 * np.sin(phase) + 0.20 * np.sin(2.0 * phase)
        wave = (raw.astype(np.float32) / max(float(np.max(np.abs(raw))), 1e-6)) * vol
        wave = _apply_smooth_fade(wave, sample_rate, spec.fade_ms)
        return validate_waveform(wave, max_volume)

    raise ValueError(f"Unsupported audio pattern kind: {spec.kind!r}")


def build_pattern_specs_from_config(config: BaselineConfig | None = None) -> dict[int, AudioPatternSpec]:
    """Build canonical Level 1/2/3 pattern specifications from centralized BaselineConfig."""
    cfg = config if config is not None else BaselineConfig()
    cfg.validate()

    l1_dur = (
        cfg.audio_l1_tone_ms * cfg.audio_l1_pulses
        + cfg.audio_l1_gap_ms * max(0, cfg.audio_l1_pulses - 1)
    ) / 1000.0
    l2_dur = (cfg.audio_l2_segment_ms * cfg.audio_l2_segments) / 1000.0
    l3_dur = (cfg.audio_l3_cycle_ms * cfg.audio_l3_cycles) / 1000.0

    return {
        1: AudioPatternSpec(
            level=1,
            name="PROLONGED_EYE_CLOSURE_L1",
            kind="dual_tone",
            duration_sec=round(l1_dur, 4),
            repeat_interval_sec=float(cfg.alert_repeat_level1_sec),
            volume=float(cfg.audio_l1_volume),
            freq_low_hz=float(cfg.audio_l1_freq_hz),
            freq_high_hz=float(cfg.audio_l1_freq_hz),
            segment_ms=int(cfg.audio_l1_tone_ms),
            segments=int(cfg.audio_l1_pulses),
            gap_ms=int(cfg.audio_l1_gap_ms),
            fade_ms=int(cfg.audio_fade_ms),
        ),
        2: AudioPatternSpec(
            level=2,
            name="DROWSINESS_WARNING_L2",
            kind="alternating",
            duration_sec=round(l2_dur, 4),
            repeat_interval_sec=float(cfg.alert_repeat_level2_sec),
            volume=float(cfg.audio_l2_volume),
            freq_low_hz=float(cfg.audio_l2_freq_low_hz),
            freq_high_hz=float(cfg.audio_l2_freq_high_hz),
            segment_ms=int(cfg.audio_l2_segment_ms),
            segments=int(cfg.audio_l2_segments),
            gap_ms=0,
            fade_ms=int(cfg.audio_fade_ms),
        ),
        3: AudioPatternSpec(
            level=3,
            name="DROWSINESS_WARNING_L3",
            kind="siren",
            duration_sec=round(l3_dur, 4),
            repeat_interval_sec=float(cfg.alert_repeat_level3_sec),
            volume=float(cfg.audio_l3_volume),
            freq_low_hz=float(cfg.audio_l3_freq_low_hz),
            freq_high_hz=float(cfg.audio_l3_freq_high_hz),
            segment_ms=int(cfg.audio_l3_cycle_ms),
            segments=int(cfg.audio_l3_cycles),
            gap_ms=0,
            fade_ms=int(cfg.audio_fade_ms),
        ),
        HEAD_DISTRACTION_AUDIO_KEY: AudioPatternSpec(
            level=HEAD_DISTRACTION_AUDIO_KEY,
            name="HEAD_DISTRACTION_CHIME",
            kind="alternating",
            duration_sec=0.60,
            repeat_interval_sec=3.0,
            volume=min(float(cfg.audio_l1_volume), 0.24),
            freq_low_hz=620.0,
            freq_high_hz=780.0,
            segment_ms=300,
            segments=2,
            gap_ms=0,
            fade_ms=int(cfg.audio_fade_ms),
        ),
    }


class AlertSystem:
    """Thread-safe, bounded single-worker alert engine with priority escalation & interruption."""

    def __init__(
        self,
        cooldown_sec: float = 3.0,
        enable_audio: bool = True,
        clock: Callable[[], float] = time.monotonic,
        repeat_intervals: dict[int, float] | None = None,
        config: BaselineConfig | None = None,
    ) -> None:
        self._config = config if config is not None else BaselineConfig()
        self._config.validate()
        self.cooldown_sec = float(cooldown_sec)
        self.enable_audio = bool(enable_audio)
        self._clock = clock
        self._sample_rate: int = int(self._config.audio_sample_rate)
        self._max_volume: float = float(self._config.audio_max_volume)

        # Canonical pattern specs & bounded 3-slot waveform cache (owner: AlertSystem)
        self._pattern_specs: dict[int, AudioPatternSpec] = build_pattern_specs_from_config(self._config)
        self._repeat_intervals: dict[int, float] = {
            lvl: spec.repeat_interval_sec for lvl, spec in self._pattern_specs.items()
        }
        if repeat_intervals is not None:
            for lvl, sec in repeat_intervals.items():
                self._repeat_intervals[int(lvl)] = max(0.1, float(sec))

        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._stop_event = threading.Event()
        self._closed = False

        self._last_alert_time: float = -1e9
        self._last_alert_level: int = 0
        self.current_level: int = 0
        self._generation: int = 0
        # 1-slot pending job: (level, generation_token, should_interrupt_previous)
        self._pending_job: tuple[int, int, bool] | None = None
        self._is_dispatching: bool = False
        self._active_playback: bool = False

        # Runtime telemetry for measured latency reporting
        self.last_clear_call_ms: float = 0.0
        self.last_backend_stop_ms: float = 0.0
        self.backend_error_count: int = 0

        self._backend: str = "disabled"
        self._sd = None
        self._winsound = None
        # Bounded cache: strictly at most 3 keys ({1, 2, 3}), cleared on close()
        self._tones: dict[int, np.ndarray] = {}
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
    def backend_supports_instant_interruption(self) -> bool:
        """sounddevice supports non-blocking stop(); winsound.Beep is synchronous per slice."""
        return self._backend == "sounddevice"

    @property
    def workers_created(self) -> int:
        return self._workers_created

    @property
    def worker_alive(self) -> bool:
        return self._worker_thread is not None and self._worker_thread.is_alive()

    @property
    def pattern_specs(self) -> dict[int, AudioPatternSpec]:
        return dict(self._pattern_specs)

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    def get_cached_waveform(self, level: int) -> np.ndarray | None:
        """Return pre-synthesized cached waveform (read-only reference for tests/diagnostics)."""
        return self._tones.get(int(level))

    def _synthesize_all_cached_waveforms(self) -> None:
        """Pre-synthesize and validate all 3 waveforms ONCE at initialization (bounded cache=3)."""
        self._tones.clear()
        for lvl, spec in self._pattern_specs.items():
            self._tones[lvl] = synthesize_pattern_waveform(
                spec=spec,
                sample_rate=self._sample_rate,
                max_volume=self._max_volume,
            )

    def _init_audio_backend(self) -> None:
        try:
            import sounddevice as sd

            devices = sd.query_devices()
            if len(devices) > 0:
                self._sd = sd
                self._synthesize_all_cached_waveforms()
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
                level, job_gen, interrupt_prev = job
                if job_gen != self._generation:
                    continue
                self._is_dispatching = True

            try:
                self._dispatch_to_backend(level, job_gen, interrupt_prev=interrupt_prev)
            finally:
                with self._cond:
                    self._is_dispatching = False
                    self._cond.notify_all()

    def _dispatch_to_backend(self, level: int, job_gen: int, interrupt_prev: bool = False) -> None:
        if self._backend == "sounddevice" and self._sd is not None:
            wave = self._tones.get(level)
            if wave is None:
                wave = self._tones.get(1)
            if wave is None:
                return

            with self._lock:
                if job_gen != self._generation or self._stop_event.is_set():
                    return

            if interrupt_prev:
                # Immediately cut off lower-level long pattern before playing higher level
                self._stop_backend_playback()

            with self._lock:
                if job_gen != self._generation or self._stop_event.is_set():
                    return
                self._active_playback = True

            try:
                self._sd.play(wave, samplerate=self._sample_rate, blocking=False)
            except Exception as exc:
                self.backend_error_count += 1
                logger.warning("sounddevice playback failed: %s", exc)
                with self._lock:
                    self._active_playback = False
                return

            # Post-play race guard: if clear() or a newer escalation arrived during sd.play(),
            # immediately stop the just-started stale buffer!
            stale_after_play = False
            with self._lock:
                if job_gen != self._generation or self._stop_event.is_set():
                    stale_after_play = True
                    self._active_playback = False
            if stale_after_play:
                self._stop_backend_playback()
            return

        if self._backend == "winsound" and self._winsound is not None:
            # winsound.Beep is synchronous and cannot interrupt mid-call; use <=150ms slices
            # so escalation/clear stops playback at the next slice boundary.
            spec = self._pattern_specs.get(level) or self._pattern_specs[1]
            self._dispatch_winsound_sliced(spec, job_gen)

    def _dispatch_winsound_sliced(self, spec: AudioPatternSpec, job_gen: int) -> None:
        assert self._winsound is not None
        max_slice_ms = 150
        slices: list[tuple[int, int]] = []  # (freq_hz or 0 for gap, duration_ms)

        if spec.kind == "dual_tone":
            for idx in range(spec.segments):
                rem = spec.segment_ms
                while rem > 0:
                    chunk = min(max_slice_ms, rem)
                    slices.append((int(spec.freq_low_hz), chunk))
                    rem -= chunk
                if idx < spec.segments - 1 and spec.gap_ms > 0:
                    slices.append((0, spec.gap_ms))
        elif spec.kind == "alternating":
            for idx in range(spec.segments):
                freq = int(spec.freq_low_hz if (idx % 2 == 0) else spec.freq_high_hz)
                rem = spec.segment_ms
                while rem > 0:
                    chunk = min(max_slice_ms, rem)
                    slices.append((freq, chunk))
                    rem -= chunk
        else:  # siren stepped approximation for winsound fallback
            steps_per_cycle = max(4, int(round(spec.segment_ms / 100.0)))
            step_ms = max(50, spec.segment_ms // steps_per_cycle)
            for _ in range(spec.segments):
                for s in range(steps_per_cycle):
                    phase = 0.5 * (1.0 - np.cos(2.0 * np.pi * s / steps_per_cycle))
                    freq = int(spec.freq_low_hz + (spec.freq_high_hz - spec.freq_low_hz) * phase)
                    slices.append((freq, step_ms))

        for freq, dur_ms in slices:
            with self._lock:
                if job_gen != self._generation or self._stop_event.is_set():
                    return
            if freq <= 0:
                if self._stop_event.wait(timeout=dur_ms / 1000.0):
                    return
                continue
            try:
                self._winsound.Beep(max(37, min(32767, freq)), dur_ms)
            except Exception as exc:
                self.backend_error_count += 1
                logger.warning("winsound Beep failed: %s", exc)
                return

    def _stop_backend_playback(self) -> float:
        """Invoke backend stop outside lock and return stop request latency in ms."""
        if self._backend == "sounddevice" and self._sd is not None:
            t0 = time.perf_counter()
            try:
                self._sd.stop()
            except Exception as exc:
                self.backend_error_count += 1
                logger.warning("sounddevice stop failed: %s", exc)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self.last_backend_stop_ms = round(elapsed_ms, 4)
            return elapsed_ms
        return 0.0

    def trigger(self, level: int) -> bool:
        """Schedule non-blocking alert for level >= 1; higher level interrupts lower level."""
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

            is_escalation = (
                alert_priority_rank(clamped_level) > alert_priority_rank(self._last_alert_level)
                and self.current_level > 0
            )
            source_switched_down = (
                self.current_level > 0
                and alert_priority_rank(clamped_level) < alert_priority_rank(self._last_alert_level)
            )
            in_cooldown = (now - self._last_alert_time) < repeat_sec
            if in_cooldown and not is_escalation:
                if source_switched_down:
                    # e.g. Eye alert recovered while Head distraction remains active: update active level
                    self.current_level = clamped_level
                    self._last_alert_level = clamped_level
                else:
                    self.current_level = (
                        clamped_level
                        if alert_priority_rank(clamped_level) >= alert_priority_rank(self.current_level)
                        else self.current_level
                    )
                return False

            self._last_alert_time = now
            self._last_alert_level = clamped_level
            self.current_level = clamped_level
            if is_escalation or source_switched_down:
                self._generation += 1

            if self.enable_audio and self._worker_thread is not None:
                self._pending_job = (clamped_level, self._generation, is_escalation or source_switched_down)
                self._cond.notify_all()
            return True

    def clear(self) -> None:
        """Cancel any pending alert, invalidate old generation token, and stop playback."""
        t0 = time.perf_counter()
        need_stop = False
        with self._cond:
            if (
                self.current_level > 0
                or self._pending_job is not None
                or self._is_dispatching
                or self._active_playback
            ):
                need_stop = True
            self._generation += 1
            self._pending_job = None
            self.current_level = 0
            self._last_alert_level = 0
            self._active_playback = False
            self._cond.notify_all()

        if need_stop:
            self._stop_backend_playback()
        self.last_clear_call_ms = round((time.perf_counter() - t0) * 1000.0, 4)

    def preview_level(
        self,
        level: int,
        stop_event: threading.Event | None = None,
        wait_playback: bool = True,
    ) -> float:
        """Play one finite preview of alert level (1, 2, or 3) using the canonical engine.

        Returns the configured pattern duration in seconds. Always stops cleanly if interrupted.
        """
        lvl = int(level)
        if lvl not in (1, 2, 3):
            raise ValueError(f"Preview alert level must be 1, 2, or 3; got {level}")
        spec = self._pattern_specs[lvl]

        if stop_event is not None and stop_event.is_set():
            self.clear()
            return spec.duration_sec

        self.clear()
        self.trigger(lvl)
        self.flush_pending_audio(timeout_sec=1.0)

        if wait_playback and self._backend == "sounddevice":
            deadline = time.monotonic() + spec.duration_sec + 0.1
            while time.monotonic() < deadline:
                if stop_event is not None and stop_event.is_set():
                    break
                if self._stop_event.is_set():
                    break
                time.sleep(min(0.05, max(0.0, deadline - time.monotonic())))
        self.clear()
        return spec.duration_sec

    def flush_pending_audio(self, timeout_sec: float = 1.0) -> None:
        """Wait until the single worker finishes dispatching the current slot (deterministic tests)."""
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
        """Stop playback, shut down the single worker thread, and release cached resources."""
        with self._cond:
            self._closed = True
            self._generation += 1
            self._pending_job = None
            self.current_level = 0
            self._last_alert_level = 0
            self._active_playback = False
            self._stop_event.set()
            self._cond.notify_all()

        self._stop_backend_playback()

        worker = self._worker_thread
        if worker is not None and worker.is_alive():
            worker.join(timeout=1.5)
        self._tones.clear()
