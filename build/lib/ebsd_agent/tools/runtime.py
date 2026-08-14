from __future__ import annotations

from pathlib import Path
import json
from typing import Any, Callable

import cv2
import numpy as np

from ..observations import (
    XTALVIEW_STAGES,
    analyze_xtalview_processing,
    analyze_xtalview_stage,
    load_xtalview_processing_profile,
    load_xtalview_stage_profile,
)
from ..profiles import profile_path
from ..registry import ToolRegistry


DEFAULT_XTALVIEW_STAGE_COMPONENTS = profile_path("EBSD_interface_DetectorSetup_components.json")
DEFAULT_XTALVIEW_FULL_COMPONENTS = profile_path("EBSD_interface_DetectorSetup_Full_components.json")
DEFAULT_XTALVIEW_PROCESSING_COMPONENTS = profile_path(
    "EBSD_interface_MapAcquisition_processing_components.json"
)

XTALVIEW_STAGE_TOOL_NAMES: dict[str, str] = {
    "detector_setup": "xtal_is_detector_setup_stage",
    "live_points_inspection": "xtal_is_live_points_inspection_stage",
    "map_acquisition": "xtal_is_map_acquisition_stage",
    "map_inspection": "xtal_is_map_inspection_stage",
}

ACQUIRE_NEW_IMAGE_COMPONENT_NAME = "acquire new image"
ACQUIRE_NEW_IMAGE_TOOL_NAME = "xtal_acquire_new_image"
FLAT_FIELD_CALIBRATION_RUN_COMPONENT_NAME = "Flat-Field Calibration Run"
FLAT_FIELD_CALIBRATION_RUN_TOOL_NAME = "xtal_flat_field_calibration_run"
IS_PROCESSING_TOOL_NAME = "xtal_is_processing"


def check_xtalview_stage(
    target_stage: str,
    *,
    image_path: str | Path | None = None,
    screenshot_provider: Callable[[], np.ndarray] | None = None,
    components_path: str | Path = DEFAULT_XTALVIEW_STAGE_COMPONENTS,
    allow_scaled_profile: bool = False,
) -> dict[str, Any]:
    """Read one screenshot and return the requested stage predicate."""

    if image_path is not None and screenshot_provider is not None:
        raise ValueError("Provide image_path or screenshot_provider, not both")
    if image_path is not None:
        screenshot = _read_bgr(image_path)
        source = {"mode": "image", "image_path": str(Path(image_path).resolve())}
    elif screenshot_provider is not None:
        screenshot = screenshot_provider()
        source = {"mode": "live"}
    else:
        raise ValueError("A screenshot_provider is required when image_path is omitted")

    profile = load_xtalview_stage_profile(components_path)
    assessment = analyze_xtalview_stage(
        screenshot,
        profile,
        target_stage,
        allow_scaled_profile=bool(allow_scaled_profile),
    )
    return {
        "function": XTALVIEW_STAGE_TOOL_NAMES[target_stage],
        "status": "success" if assessment.is_current_stage is not None else "unknown",
        **assessment.to_dict(),
        "source": source,
        "read_only": True,
    }


def register_xtalview_stage_tools(
    registry: ToolRegistry,
    *,
    screenshot_provider: Callable[[], np.ndarray],
    components_path: str | Path = DEFAULT_XTALVIEW_STAGE_COMPONENTS,
    allow_scaled_profile: bool = False,
) -> ToolRegistry:
    """Register four independent, argument-free xTALView stage predicates."""

    stage_names = {stage_id: display_name for stage_id, _tag, display_name in XTALVIEW_STAGES}
    for stage_id, tool_name in XTALVIEW_STAGE_TOOL_NAMES.items():
        display_name = stage_names[stage_id]

        registry.register(
            tool_name,
            _stage_handler(
                stage_id,
                screenshot_provider=screenshot_provider,
                components_path=components_path,
                allow_scaled_profile=allow_scaled_profile,
            ),
            description=(
                f"Read the four xTALView stage tabs and determine whether {display_name} "
                "is the uniquely selected blue stage. This function is read-only."
            ),
            input_schema={"type": "object", "properties": {}, "additionalProperties": False},
            tags=("xtalview", "ebsd", "observation", "read-only", "stage"),
        )
    return registry


def acquire_new_image(
    *,
    screenshot_provider: Callable[[], np.ndarray],
    click_provider: Callable[[int, int], None] | None = None,
    components_path: str | Path = DEFAULT_XTALVIEW_STAGE_COMPONENTS,
    execute: bool = True,
    allow_scaled_profile: bool = False,
) -> dict[str, Any]:
    """Click the semantically named Acquire New Image control.

    The action is permitted only when Detector Setup is the uniquely selected
    stage. In dry-run mode the same precondition and target-coordinate checks
    run, but no click is issued.
    """

    screenshot = screenshot_provider()
    profile = load_xtalview_stage_profile(components_path)
    stage = analyze_xtalview_stage(
        screenshot,
        profile,
        "detector_setup",
        allow_scaled_profile=bool(allow_scaled_profile),
    )
    action_profile = _load_named_component_profile(
        components_path,
        ACQUIRE_NEW_IMAGE_COMPONENT_NAME,
    )
    image_size = (int(screenshot.shape[1]), int(screenshot.shape[0]))
    target_px = _scale_point(action_profile["center_norm"], image_size)

    result: dict[str, Any] = {
        "function": ACQUIRE_NEW_IMAGE_TOOL_NAME,
        "status": "dry_run",
        "action": "acquire_new_image",
        "component_name": ACQUIRE_NEW_IMAGE_COMPONENT_NAME,
        "target_center_px": target_px,
        "target_center_norm": action_profile["center_norm"],
        "clicked": False,
        "read_only": not execute,
        "precondition": stage.to_dict(),
        "source_sha256": action_profile["source_sha256"],
    }
    if stage.is_current_stage is not True:
        result.update(
            status="blocked",
            reason="detector_setup_is_not_the_unique_current_stage",
        )
        return result
    if not execute:
        result["reason"] = "execute_not_requested"
        return result
    if click_provider is None:
        raise ValueError("click_provider is required when execute=True")

    click_provider(*target_px)
    result.update(
        status="success",
        reason="single_left_click_dispatched",
        clicked=True,
        read_only=False,
    )
    return result


def register_xtalview_acquire_new_image_tool(
    registry: ToolRegistry,
    *,
    screenshot_provider: Callable[[], np.ndarray],
    click_provider: Callable[[int, int], None],
    components_path: str | Path = DEFAULT_XTALVIEW_STAGE_COMPONENTS,
    allow_scaled_profile: bool = False,
) -> ToolRegistry:
    """Register the semantically named Acquire New Image function call."""

    registry.register(
        ACQUIRE_NEW_IMAGE_TOOL_NAME,
        lambda: acquire_new_image(
            screenshot_provider=screenshot_provider,
            click_provider=click_provider,
            components_path=components_path,
            execute=True,
            allow_scaled_profile=allow_scaled_profile,
        ),
        description=(
            "Click xTALView's Acquire New Image control once, but only when Detector Setup "
            "is the uniquely selected stage."
        ),
        input_schema={"type": "object", "properties": {}, "additionalProperties": False},
        tags=("xtalview", "ebsd", "action", "acquire-new-image"),
    )
    return registry


def flat_field_calibration_run(
    *,
    screenshot_provider: Callable[[], np.ndarray],
    click_provider: Callable[[int, int], None] | None = None,
    stage_components_path: str | Path = DEFAULT_XTALVIEW_STAGE_COMPONENTS,
    action_components_path: str | Path = DEFAULT_XTALVIEW_FULL_COMPONENTS,
    execute: bool = True,
    allow_scaled_profile: bool = False,
) -> dict[str, Any]:
    """Click the semantically named Flat-Field Calibration Run control once."""

    screenshot = screenshot_provider()
    stage_profile = load_xtalview_stage_profile(stage_components_path)
    stage = analyze_xtalview_stage(
        screenshot,
        stage_profile,
        "detector_setup",
        allow_scaled_profile=bool(allow_scaled_profile),
    )
    action_profile = _load_named_component_profile(
        action_components_path,
        FLAT_FIELD_CALIBRATION_RUN_COMPONENT_NAME,
    )
    image_size = (int(screenshot.shape[1]), int(screenshot.shape[0]))
    reference_size = action_profile["reference_size_px"]
    if image_size != reference_size and not allow_scaled_profile:
        raise ValueError(
            f"Screenshot size {image_size} does not match action profile {reference_size}"
        )
    target_px = _scale_point(action_profile["center_norm"], image_size)

    result: dict[str, Any] = {
        "function": FLAT_FIELD_CALIBRATION_RUN_TOOL_NAME,
        "status": "dry_run",
        "action": "flat_field_calibration_run",
        "component_name": FLAT_FIELD_CALIBRATION_RUN_COMPONENT_NAME,
        "target_center_px": target_px,
        "target_center_norm": action_profile["center_norm"],
        "clicked": False,
        "read_only": not execute,
        "precondition": stage.to_dict(),
        "source_sha256": action_profile["source_sha256"],
    }
    if stage.is_current_stage is not True:
        result.update(
            status="blocked",
            reason="detector_setup_is_not_the_unique_current_stage",
        )
        return result
    if not execute:
        result["reason"] = "execute_not_requested"
        return result
    if click_provider is None:
        raise ValueError("click_provider is required when execute=True")

    click_provider(*target_px)
    result.update(
        status="success",
        reason="single_left_click_dispatched",
        clicked=True,
        read_only=False,
    )
    return result


def register_xtalview_flat_field_calibration_run_tool(
    registry: ToolRegistry,
    *,
    screenshot_provider: Callable[[], np.ndarray],
    click_provider: Callable[[int, int], None],
    stage_components_path: str | Path = DEFAULT_XTALVIEW_STAGE_COMPONENTS,
    action_components_path: str | Path = DEFAULT_XTALVIEW_FULL_COMPONENTS,
    allow_scaled_profile: bool = False,
) -> ToolRegistry:
    """Register the semantically named Flat-Field Calibration Run function call."""

    registry.register(
        FLAT_FIELD_CALIBRATION_RUN_TOOL_NAME,
        lambda: flat_field_calibration_run(
            screenshot_provider=screenshot_provider,
            click_provider=click_provider,
            stage_components_path=stage_components_path,
            action_components_path=action_components_path,
            execute=True,
            allow_scaled_profile=allow_scaled_profile,
        ),
        description=(
            "Click xTALView's Flat-Field Calibration Run control once, but only when "
            "Detector Setup is the uniquely selected stage."
        ),
        input_schema={"type": "object", "properties": {}, "additionalProperties": False},
        tags=("xtalview", "ebsd", "action", "flat-field-calibration"),
    )
    return registry


def check_xtalview_processing(
    *,
    image_path: str | Path | None = None,
    screenshot_provider: Callable[[], np.ndarray] | None = None,
    components_path: str | Path = DEFAULT_XTALVIEW_PROCESSING_COMPONENTS,
    allow_scaled_profile: bool = False,
) -> dict[str, Any]:
    """Read the global progress ROI without depending on the active stage."""

    if image_path is not None and screenshot_provider is not None:
        raise ValueError("Provide image_path or screenshot_provider, not both")
    if image_path is not None:
        screenshot = _read_bgr(image_path)
        source = {"mode": "image", "image_path": str(Path(image_path).resolve())}
    elif screenshot_provider is not None:
        screenshot = screenshot_provider()
        source = {"mode": "live"}
    else:
        raise ValueError("A screenshot_provider is required when image_path is omitted")

    profile = load_xtalview_processing_profile(components_path)
    assessment = analyze_xtalview_processing(
        screenshot,
        profile,
        allow_scaled_profile=bool(allow_scaled_profile),
    )
    return {
        "function": IS_PROCESSING_TOOL_NAME,
        "status": "success",
        **assessment.to_dict(),
        "source": source,
        "read_only": True,
        "stage_independent": True,
    }


def register_xtalview_processing_tool(
    registry: ToolRegistry,
    *,
    screenshot_provider: Callable[[], np.ndarray],
    components_path: str | Path = DEFAULT_XTALVIEW_PROCESSING_COMPONENTS,
    allow_scaled_profile: bool = False,
) -> ToolRegistry:
    """Register the stage-independent, read-only processing predicate."""

    registry.register(
        IS_PROCESSING_TOOL_NAME,
        lambda: check_xtalview_processing(
            screenshot_provider=screenshot_provider,
            components_path=components_path,
            allow_scaled_profile=allow_scaled_profile,
        ),
        description=(
            "Determine whether xTALView's global blue progress bar indicates processing. "
            "This read-only predicate is valid on every xTALView stage."
        ),
        input_schema={"type": "object", "properties": {}, "additionalProperties": False},
        tags=("xtalview", "ebsd", "observation", "read-only", "processing"),
    )
    return registry


def _stage_handler(
    stage_id: str,
    *,
    screenshot_provider: Callable[[], np.ndarray],
    components_path: str | Path,
    allow_scaled_profile: bool,
) -> Callable[[], dict[str, Any]]:
    def handler() -> dict[str, Any]:
        return check_xtalview_stage(
            stage_id,
            screenshot_provider=screenshot_provider,
            components_path=components_path,
            allow_scaled_profile=allow_scaled_profile,
        )

    return handler


def _load_named_component_profile(
    components_path: str | Path,
    component_name: str,
) -> dict[str, Any]:
    source = Path(components_path)
    payload = json.loads(source.read_text(encoding="utf-8"))
    matches = [
        item for item in payload.get("components", []) if item.get("name") == component_name
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one component named {component_name!r}; found {len(matches)}"
        )
    center = tuple(float(value) for value in matches[0].get("center_norm") or ())
    if len(center) != 2 or not (0 <= center[0] <= 1 and 0 <= center[1] <= 1):
        raise ValueError(f"Component {component_name!r} has no valid normalized center")
    size = payload.get("image_size") or {}
    reference_size = (int(size.get("width_px", 0)), int(size.get("height_px", 0)))
    if min(reference_size) <= 0:
        raise ValueError("Component profile has no valid image_size")
    return {
        "component_name": component_name,
        "center_norm": center,
        "reference_size_px": reference_size,
        "source_sha256": payload.get("source_sha256"),
    }


def _scale_point(point_norm: tuple[float, float], size_px: tuple[int, int]) -> tuple[int, int]:
    width, height = size_px
    return (
        int(round(point_norm[0] * width)),
        int(round(point_norm[1] * height)),
    )


def _read_bgr(path: str | Path) -> np.ndarray:
    source = Path(path)
    encoded = np.fromfile(source, dtype=np.uint8)
    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if image is None:
        raise OSError(f"Unable to read image: {source}")
    return image
