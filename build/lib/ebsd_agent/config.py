from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class SafetyConfig:
    collision_threshold_px: float = 3.0
    allow_scaled_profile: bool = False


@dataclass(frozen=True)
class MapConfig:
    desired_min_minutes: float = 5.0
    desired_max_minutes: float = 10.0


@dataclass(frozen=True)
class ProcessingConfig:
    poll_interval_s: float = 5.0
    start_timeout_s: float = 30.0
    detector_end_timeout_s: float = 600.0
    live_points_end_timeout_s: float = 600.0
    map_end_timeout_s: float = 3600.0
    idle_confirmations: int = 2


@dataclass(frozen=True)
class LlmConfig:
    model: str = "your-function-calling-model"
    base_url: str | None = None
    api_key_env: str = "OPENAI_API_KEY"
    timeout_s: float = 120.0

    def api_key(self) -> str:
        value = os.environ.get(self.api_key_env, "").strip()
        if not value:
            raise ValueError(f"Environment variable {self.api_key_env!r} is not set")
        return value


@dataclass(frozen=True)
class AgentConfig:
    window_title: str = "xTALView"
    phases: tuple[str, ...] = ("Ni",)
    artifacts_dir: Path = Path("run_artifacts")
    safety: SafetyConfig = field(default_factory=SafetyConfig)
    map: MapConfig = field(default_factory=MapConfig)
    processing: ProcessingConfig = field(default_factory=ProcessingConfig)
    llm: LlmConfig = field(default_factory=LlmConfig)

    def __post_init__(self) -> None:
        if not self.window_title.strip():
            raise ValueError("window_title cannot be empty")
        if not self.phases or any(not str(value).strip() for value in self.phases):
            raise ValueError("phases must contain at least one non-empty phase name")
        if self.safety.collision_threshold_px <= 0:
            raise ValueError("collision_threshold_px must be positive")
        if self.map.desired_min_minutes <= 0:
            raise ValueError("desired_min_minutes must be positive")
        if self.map.desired_max_minutes < self.map.desired_min_minutes:
            raise ValueError("map desired time range is invalid")
        p = self.processing
        if p.poll_interval_s <= 0 or p.start_timeout_s < 0:
            raise ValueError("processing poll/start values are invalid")
        if min(p.detector_end_timeout_s, p.live_points_end_timeout_s, p.map_end_timeout_s) <= 0:
            raise ValueError("processing end timeouts must be positive")
        if p.idle_confirmations < 1:
            raise ValueError("idle_confirmations must be positive")


def load_config(path: str | Path) -> AgentConfig:
    source = Path(path).resolve()
    payload = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Configuration root must be a JSON object")
    safety = dict(payload.get("safety") or {})
    map_values = dict(payload.get("map") or {})
    processing = dict(payload.get("processing") or {})
    llm = dict(payload.get("llm") or {})
    artifacts = Path(str(payload.get("artifacts_dir") or "run_artifacts"))
    if not artifacts.is_absolute():
        artifacts = source.parent / artifacts
    return AgentConfig(
        window_title=str(payload.get("window_title") or "xTALView"),
        phases=tuple(str(value).strip() for value in (payload.get("phases") or ["Ni"])),
        artifacts_dir=artifacts.resolve(),
        safety=SafetyConfig(
            collision_threshold_px=float(safety.get("collision_threshold_px", 3.0)),
            allow_scaled_profile=bool(safety.get("allow_scaled_profile", False)),
        ),
        map=MapConfig(
            desired_min_minutes=float(map_values.get("desired_min_minutes", 5.0)),
            desired_max_minutes=float(map_values.get("desired_max_minutes", 10.0)),
        ),
        processing=ProcessingConfig(
            poll_interval_s=float(processing.get("poll_interval_s", 5.0)),
            start_timeout_s=float(processing.get("start_timeout_s", 30.0)),
            detector_end_timeout_s=float(processing.get("detector_end_timeout_s", 600.0)),
            live_points_end_timeout_s=float(processing.get("live_points_end_timeout_s", 600.0)),
            map_end_timeout_s=float(processing.get("map_end_timeout_s", 3600.0)),
            idle_confirmations=int(processing.get("idle_confirmations", 2)),
        ),
        llm=LlmConfig(
            model=str(llm.get("model") or "your-function-calling-model"),
            base_url=(str(llm["base_url"]).strip() if llm.get("base_url") else None),
            api_key_env=str(llm.get("api_key_env") or "OPENAI_API_KEY"),
            timeout_s=float(llm.get("timeout_s", 120.0)),
        ),
    )


def config_to_dict(config: AgentConfig) -> dict[str, Any]:
    return {
        "window_title": config.window_title,
        "phases": list(config.phases),
        "artifacts_dir": str(config.artifacts_dir),
        "safety": {
            "collision_threshold_px": config.safety.collision_threshold_px,
            "allow_scaled_profile": config.safety.allow_scaled_profile,
        },
        "map": {
            "desired_min_minutes": config.map.desired_min_minutes,
            "desired_max_minutes": config.map.desired_max_minutes,
        },
        "processing": vars(config.processing),
        "llm": {
            "model": config.llm.model,
            "base_url": config.llm.base_url,
            "api_key_env": config.llm.api_key_env,
            "timeout_s": config.llm.timeout_s,
        },
    }


__all__ = ["AgentConfig", "LlmConfig", "load_config", "config_to_dict"]
