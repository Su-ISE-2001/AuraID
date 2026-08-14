from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ..gui import load_component_profile, scale_bbox, scale_point
from ..observations import (
    FullInsertCollisionConfig,
    analyze_full_hover_screenshot,
    analyze_xtalview_stage,
    load_xtalview_stage_profile,
    save_collision_evidence,
)
from ..registry import ToolRegistry
from .runtime import DEFAULT_XTALVIEW_FULL_COMPONENTS, DEFAULT_XTALVIEW_STAGE_COMPONENTS


MOVE_TO_FULL_IF_CLEAR_TOOL_NAME = "xtal_move_to_full_inserted_position_if_clear"
ScreenshotProvider = Callable[[], np.ndarray]
PointProvider = Callable[[int, int], None]
WaitProvider = Callable[[float], None]


def move_to_full_inserted_position_if_clear(
    *,
    screenshot_provider: ScreenshotProvider,
    hover_provider: PointProvider | None = None,
    click_provider: PointProvider | None = None,
    wait_provider: WaitProvider = time.sleep,
    detector_components_path: str | Path = DEFAULT_XTALVIEW_STAGE_COMPONENTS,
    full_components_path: str | Path = DEFAULT_XTALVIEW_FULL_COMPONENTS,
    evidence_dir: str | Path = "run_artifacts/collision",
    execute: bool = True,
    hover_wait_s: float = 2.0,
    frames: int = 3,
    frame_interval_s: float = 0.35,
    safety_margin_px: float = 3.0,
    allow_scaled_profile: bool = False,
) -> dict[str, Any]:
    """Hover Full, require every CCD frame to be clear, then click the same control.

    The collision gate is strict: only clearance below ``safety_margin_px`` is a
    collision risk, so the calibrated default permits exactly 3 px.
    """

    if frames < 1:
        raise ValueError("frames must be at least 1")
    if min(hover_wait_s, frame_interval_s) < 0:
        raise ValueError("wait values cannot be negative")
    if safety_margin_px <= 0:
        raise ValueError("safety_margin_px must be positive")

    first = screenshot_provider()
    stage_profile = load_xtalview_stage_profile(detector_components_path)
    stage = analyze_xtalview_stage(
        first, stage_profile, "detector_setup", allow_scaled_profile=allow_scaled_profile
    )
    profile = load_component_profile(detector_components_path, full_components_path)
    size = (int(first.shape[1]), int(first.shape[0]))
    reference_size = tuple(profile["reference_size_px"])
    if size != reference_size and not allow_scaled_profile:
        raise ValueError(f"Screenshot size {size} does not match calibrated profile {reference_size}")
    target = scale_point(tuple(profile["full_button_center_norm"]), size)
    ccd_bbox = scale_bbox(tuple(profile["ccd_bbox_norm"]), size)
    result: dict[str, Any] = {
        "function": MOVE_TO_FULL_IF_CLEAR_TOOL_NAME,
        "status": "dry_run",
        "action": "move_to_full_inserted_position_if_clear",
        "target_center_px": target,
        "ccd_bbox_px": ccd_bbox,
        "safety_margin_px": float(safety_margin_px),
        "threshold_semantics": "collision_risk_only_when_clearance_strictly_below_threshold",
        "hovered": False,
        "clicked": False,
        "safe_to_move": False,
        "precondition": stage.to_dict(),
        "frames": [],
        "read_only": not execute,
    }
    if stage.is_current_stage is not True:
        result.update(status="blocked", reason="detector_setup_is_not_the_unique_current_stage")
        return result
    if not execute:
        result["reason"] = "execute_not_requested_hover_evidence_unavailable"
        return result
    if hover_provider is None or click_provider is None:
        raise ValueError("hover_provider and click_provider are required when execute=True")

    hover_provider(*target)
    result["hovered"] = True
    wait_provider(hover_wait_s)
    output = Path(evidence_dir)
    output.mkdir(parents=True, exist_ok=True)
    config = FullInsertCollisionConfig(safety_margin_px=float(safety_margin_px))
    assessments = []
    for index in range(frames):
        if index:
            wait_provider(frame_interval_s)
        assessment, artifacts = analyze_full_hover_screenshot(
            screenshot_provider(), ccd_bbox, config=config
        )
        assessment = save_collision_evidence(
            artifacts, assessment, output, prefix=f"full_hover_{index + 1:03d}"
        )
        assessments.append(assessment)
        result["frames"].append(assessment.to_dict())

    clearances = [row.clearance_px for row in assessments]
    all_clear = all(row.safe_to_move is True for row in assessments)
    complete = all(value is not None for value in clearances)
    result["minimum_clearance_px"] = min(clearances) if complete else None
    result["safe_to_move"] = bool(all_clear and complete)
    if not result["safe_to_move"]:
        verdicts = [row.verdict for row in assessments]
        reason = (
            "collision_risk_detected"
            if "collision_risk" in verdicts
            else "collision_evidence_insufficient"
        )
        result.update(status="blocked", reason=reason)
        return result

    # Keep the pointer on the already verified semantic target and click once.
    click_provider(*target)
    result.update(
        status="success",
        reason="all_hover_frames_clear_and_full_clicked",
        clicked=True,
        read_only=False,
    )
    return result


def register_xtalview_detector_tools(
    registry: ToolRegistry,
    *,
    screenshot_provider: ScreenshotProvider,
    hover_provider: PointProvider,
    click_provider: PointProvider,
    wait_provider: WaitProvider = time.sleep,
    evidence_dir: str | Path = "run_artifacts/collision",
    safety_margin_px: float = 3.0,
    allow_scaled_profile: bool = False,
) -> ToolRegistry:
    registry.register(
        MOVE_TO_FULL_IF_CLEAR_TOOL_NAME,
        lambda: move_to_full_inserted_position_if_clear(
            screenshot_provider=screenshot_provider,
            hover_provider=hover_provider,
            click_provider=click_provider,
            wait_provider=wait_provider,
            evidence_dir=evidence_dir,
            safety_margin_px=safety_margin_px,
            allow_scaled_profile=allow_scaled_profile,
        ),
        description=(
            "Hover Move to Full Inserted Position, analyze three CCD frames with the strict "
            "3 px collision gate, and click only when every frame is clear."
        ),
        input_schema={"type": "object", "properties": {}, "additionalProperties": False},
        tags=("xtalview", "ebsd", "detector", "collision", "safety", "action"),
    )
    return registry


__all__ = [
    "MOVE_TO_FULL_IF_CLEAR_TOOL_NAME",
    "move_to_full_inserted_position_if_clear",
    "register_xtalview_detector_tools",
]
