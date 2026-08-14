from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ..observations import XTALVIEW_STAGE_IDS, analyze_xtalview_stage, load_xtalview_stage_profile
from ..registry import ToolRegistry
from .runtime import DEFAULT_XTALVIEW_STAGE_COMPONENTS


OPEN_STAGE_TOOL_NAME = "xtal_open_stage"
ScreenshotProvider = Callable[[], np.ndarray]
PointProvider = Callable[[int, int], None]
WaitProvider = Callable[[float], None]


def open_xtalview_stage(
    target_stage: str,
    *,
    screenshot_provider: ScreenshotProvider,
    click_provider: PointProvider | None = None,
    wait_provider: WaitProvider = time.sleep,
    components_path: str | Path = DEFAULT_XTALVIEW_STAGE_COMPONENTS,
    execute: bool = True,
    settle_s: float = 0.8,
    allow_scaled_profile: bool = False,
) -> dict[str, Any]:
    """Open one semantic stage tab, then verify it became the unique blue tab."""

    if target_stage not in XTALVIEW_STAGE_IDS:
        raise ValueError(f"target_stage must be one of {XTALVIEW_STAGE_IDS!r}")
    if settle_s < 0:
        raise ValueError("settle_s cannot be negative")
    first = screenshot_provider()
    profile = load_xtalview_stage_profile(components_path)
    before = analyze_xtalview_stage(
        first, profile, target_stage, allow_scaled_profile=allow_scaled_profile
    )
    size = (int(first.shape[1]), int(first.shape[0]))
    bbox = tuple(profile["tabs"][target_stage]["bbox_norm"])
    target = (
        int(round((bbox[0] + bbox[2]) * 0.5 * size[0])),
        int(round((bbox[1] + bbox[3]) * 0.5 * size[1])),
    )
    result: dict[str, Any] = {
        "function": OPEN_STAGE_TOOL_NAME,
        "status": "dry_run",
        "target_stage": target_stage,
        "target_center_px": target,
        "clicked": False,
        "already_current": before.is_current_stage is True,
        "before": before.to_dict(),
        "read_only": not execute,
    }
    if before.is_current_stage is True:
        result.update(status="success", reason="stage_already_current")
        return result
    if before.detected_stage is None:
        result.update(status="blocked", reason="current_stage_is_not_authoritatively_known")
        return result
    if not execute:
        result["reason"] = "execute_not_requested"
        return result
    if click_provider is None:
        raise ValueError("click_provider is required when execute=True")

    click_provider(*target)
    result["clicked"] = True
    wait_provider(settle_s)
    after = analyze_xtalview_stage(
        screenshot_provider(), profile, target_stage, allow_scaled_profile=allow_scaled_profile
    )
    result["after"] = after.to_dict()
    if after.is_current_stage is not True:
        result.update(status="blocked", reason="stage_transition_verification_failed")
        return result
    result.update(status="success", reason="stage_clicked_and_verified", read_only=False)
    return result


def register_xtalview_stage_navigation_tool(
    registry: ToolRegistry,
    *,
    screenshot_provider: ScreenshotProvider,
    click_provider: PointProvider,
    wait_provider: WaitProvider = time.sleep,
    allow_scaled_profile: bool = False,
) -> ToolRegistry:
    registry.register(
        OPEN_STAGE_TOOL_NAME,
        lambda target_stage: open_xtalview_stage(
            target_stage,
            screenshot_provider=screenshot_provider,
            click_provider=click_provider,
            wait_provider=wait_provider,
            allow_scaled_profile=allow_scaled_profile,
        ),
        description="Open one of the four xTALView stages and verify its selected blue tab.",
        input_schema={
            "type": "object",
            "properties": {"target_stage": {"type": "string", "enum": list(XTALVIEW_STAGE_IDS)}},
            "required": ["target_stage"],
            "additionalProperties": False,
        },
        tags=("xtalview", "ebsd", "navigation", "action"),
    )
    return registry


__all__ = ["OPEN_STAGE_TOOL_NAME", "open_xtalview_stage", "register_xtalview_stage_navigation_tool"]
