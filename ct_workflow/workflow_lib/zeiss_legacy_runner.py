from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path
from typing import Any

from workflow_lib.legacy_adapter import LegacyCollectorAdapter
from workflow_lib.qwen_vision_agent import install_agent_on_ctx


def run_legacy_zeiss_script(ctx) -> dict[str, Any]:
    """Run the copied ZEISSpowder script through the workflow GUI adapter."""
    project_root = Path(__file__).resolve().parents[1]
    script_path = project_root / "ZEISSpowder_step17czy.py"
    if not script_path.exists():
        raise FileNotFoundError(script_path)

    root_str = str(project_root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)

    _apply_agent_env_from_config(ctx.config.data.get("agent", {}))
    install_agent_on_ctx(ctx)
    adapter = LegacyCollectorAdapter(ctx)
    os.environ.setdefault("AURAID2_WORKFLOW_RUN_DIR", str(ctx.run_dir))

    import trajectory_collector
    import trajectory_collector_local

    original_create = trajectory_collector.create_collector
    original_create_local = trajectory_collector_local.create_local_collector
    trajectory_collector.create_collector = lambda *args, **kwargs: adapter
    trajectory_collector_local.create_local_collector = lambda *args, **kwargs: adapter

    ctx.state.patch(
        {
            "legacy_script": str(script_path),
            "legacy_trajectory_dir": adapter.trajectory_dir,
        }
    )
    try:
        runpy.run_path(str(script_path), run_name="__main__")
    finally:
        trajectory_collector.create_collector = original_create
        trajectory_collector_local.create_local_collector = original_create_local

    return {
        "script": str(script_path),
        "legacy_trajectory_dir": adapter.trajectory_dir,
        "steps": adapter.step_num,
    }


def _apply_agent_env_from_config(agent_cfg: dict[str, Any]) -> None:
    if not agent_cfg:
        return
    mapping = {
        "api_base": "AURAID2_AGENT_API_BASE",
        "model": "AURAID2_AGENT_MODEL",
        "timeout_s": "AURAID2_AGENT_TIMEOUT_S",
        "temperature": "AURAID2_AGENT_TEMPERATURE",
        "max_tokens": "AURAID2_AGENT_MAX_TOKENS",
        "enable_thinking": "AURAID2_AGENT_ENABLE_THINKING",
        "gui_control_enabled": "AURAID2_QWEN_GUI_CONTROL_ENABLED",
        "gui_max_correction_norm": "AURAID2_QWEN_GUI_MAX_CORRECTION_NORM",
        "gui_min_confidence": "AURAID2_QWEN_GUI_MIN_CONFIDENCE",
        "gui_allow_large_correction": "AURAID2_QWEN_GUI_ALLOW_LARGE_CORRECTION",
        "gui_abort_on_unsafe": "AURAID2_QWEN_GUI_ABORT_ON_UNSAFE",
    }
    for key, env_name in mapping.items():
        if key in agent_cfg and agent_cfg[key] is not None:
            os.environ.setdefault(env_name, str(agent_cfg[key]))
    if "enabled" in agent_cfg:
        os.environ.setdefault("AURAID2_AGENT_ENABLED", "1" if agent_cfg["enabled"] else "0")
