"""User UI preferences storage (strictly separated from frozen scientific configs)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import logging
from pathlib import Path

from src.config import BaselineConfig


DEFAULT_UI_PREFS_PATH = Path("configs/ui_preferences.json")


@dataclass
class UIPreferences:
    """User-editable desktop UI preferences (NEVER modifies frozen R0/C1/H3a/P2 thresholds)."""

    default_camera_index: int = 0
    enable_audio: bool = True
    audio_volume_scale: float = 1.0  # Multiplier in [0.1, 1.0], capped strictly by audio_max_volume (0.45)
    show_overlay: bool = True
    technical_mode: bool = False
    enable_head_distraction_warning: bool = False  # R05: opt-in OFF by default
    enable_logging: bool = True
    video_analysis_audio: bool = False  # Off by default during faster-than-realtime analysis

    def validate(self) -> None:
        for key, value in asdict(self).items():
            if key == "audio_volume_scale":
                if type(value) not in (int, float):
                    raise ValueError("audio_volume_scale must be numeric")
            elif key == "default_camera_index":
                if type(value) is not int:
                    raise ValueError("Camera index must be an integer")
            elif type(value) is not bool:
                raise ValueError(f"{key} must be a boolean")
        if not 0 <= self.default_camera_index <= 16:
            raise ValueError(f"default_camera_index out of bounds: {self.default_camera_index}")
        if not (0.1 <= float(self.audio_volume_scale) <= 1.0):
            raise ValueError(f"audio_volume_scale must be in [0.1, 1.0], got {self.audio_volume_scale}")

    def apply_to_runtime_config(self, base: BaselineConfig) -> BaselineConfig:
        """Return a fresh BaselineConfig copy with safe user UI preferences applied."""
        self.validate()
        cfg = BaselineConfig(**base.to_dict())
        cfg.enable_audio = bool(self.enable_audio)
        cfg.enable_head_pose_warning = bool(self.enable_head_distraction_warning)
        scale = float(self.audio_volume_scale)
        cap = min(0.45, float(cfg.audio_max_volume))
        cfg.audio_max_volume = cap
        cfg.audio_l1_volume = round(min(cap, max(0.02, cfg.audio_l1_volume * scale)), 4)
        cfg.audio_l2_volume = round(min(cap, max(0.02, cfg.audio_l2_volume * scale)), 4)
        cfg.audio_l3_volume = round(min(cap, max(0.02, cfg.audio_l3_volume * scale)), 4)
        cfg.validate()
        return cfg

    def save(self, path: str | Path = DEFAULT_UI_PREFS_PATH) -> None:
        self.validate()
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path = DEFAULT_UI_PREFS_PATH) -> "UIPreferences":
        p = Path(path)
        if not p.is_file():
            return cls()
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                raise ValueError("Expected a preferences object")
            valid_fields = set(cls.__dataclass_fields__.keys())
            filtered = {k: v for k, v in raw.items() if k in valid_fields}
            prefs = cls(**filtered)
            prefs.validate()
            return prefs
        except (OSError, ValueError, TypeError) as exc:
            logging.getLogger(__name__).warning("Invalid UI preferences, using defaults: %s", exc)
            return cls()
