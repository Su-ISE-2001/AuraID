from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ..observations import (
    OcrProvider,
    RapidOcrReader,
    analyze_full_screen_map_option,
    analyze_selection_control,
    analyze_xtalview_processing,
    analyze_xtalview_stage,
    format_step_size_entry,
    load_map_acquisition_profile,
    load_xtalview_processing_profile,
    load_xtalview_stage_profile,
    read_map_acquisition_readout,
)
from ..profiles import profile_path
from ..registry import ToolRegistry

from .runtime import (
    DEFAULT_XTALVIEW_PROCESSING_COMPONENTS,
    DEFAULT_XTALVIEW_STAGE_COMPONENTS,
)


DEFAULT_XTALVIEW_MAP_ACQUISITION_COMPONENTS = profile_path(
    "EBSD_interface_MapAcquisition_components.json"
)

MAP_RIGHT_CLICK_COMPONENT_NAME = "Map Acquisition fixed right-click position"
FULL_SCREEN_MAP_COMPONENT_NAME = "Full-screen map"
FIXED_MAP_SIZE_COMPONENT_NAME = "Fixed Map Size"
STEP_SIZE_COMPONENT_NAME = "Step Size"
RETRACT_AFTER_ACQUISITION_COMPONENT_NAME = "Retract EBSD Detector After Acquisition"
MAP_ACQUISITION_INFO_COMPONENT_NAME = "Map Acquisition info"
MAP_ACQUISITION_START_COMPONENT_NAME = "Map Acquisition Start"

SELECT_FULL_SCREEN_MAP_TOOL_NAME = "xtal_select_full_screen_map"
ENABLE_FIXED_MAP_SIZE_TOOL_NAME = "xtal_enable_fixed_map_size"
READ_MAP_ACQUISITION_INFO_TOOL_NAME = "xtal_read_map_acquisition_info"
ADJUST_MAP_STEP_SIZE_TOOL_NAME = "xtal_adjust_map_step_size_for_time"
ENABLE_RETRACT_AFTER_ACQUISITION_TOOL_NAME = (
    "xtal_enable_retract_ebsd_detector_after_acquisition"
)
START_MAP_ACQUISITION_TOOL_NAME = "xtal_start_map_acquisition"

MAP_STEP_SIZE_CANDIDATES_NM = (200.0, 500.0, 1000.0, 1500.0)
MAP_START_TIME_MIN_S = 5 * 60
MAP_START_TIME_MAX_S = 15 * 60

ScreenshotProvider = Callable[[], np.ndarray]
PointProvider = Callable[[int, int], None]
TextEntryProvider = Callable[[int, int, str], None]
WaitProvider = Callable[[float], None]


def select_full_screen_map(
    *,
    screenshot_provider: ScreenshotProvider,
    right_click_provider: PointProvider | None = None,
    hover_provider: PointProvider | None = None,
    click_provider: PointProvider | None = None,
    ocr_provider: OcrProvider | None = None,
    wait_provider: WaitProvider = time.sleep,
    stage_components_path: str | Path = DEFAULT_XTALVIEW_STAGE_COMPONENTS,
    map_components_path: str | Path = DEFAULT_XTALVIEW_MAP_ACQUISITION_COMPONENTS,
    execute: bool = True,
    menu_wait_s: float = 0.5,
    allow_scaled_profile: bool = False,
) -> dict[str, Any]:
    """Right-click the fixed point, validate the selected menu row, and click it."""

    if menu_wait_s < 0:
        raise ValueError("menu_wait_s cannot be negative")
    first = screenshot_provider()
    stage = _read_map_stage(first, stage_components_path, allow_scaled_profile)
    profile = load_map_acquisition_profile(map_components_path)
    size = _image_size(first)
    right_click_point = _component_point(profile, MAP_RIGHT_CLICK_COMPONENT_NAME, size)
    option_point = _component_point(profile, FULL_SCREEN_MAP_COMPONENT_NAME, size)
    result: dict[str, Any] = {
        "function": SELECT_FULL_SCREEN_MAP_TOOL_NAME,
        "status": "dry_run",
        "action": "select_full_screen_map",
        "right_click_point_px": right_click_point,
        "option_point_px": option_point,
        "right_clicked": False,
        "hovered": False,
        "clicked": False,
        "read_only": not execute,
        "precondition": stage.to_dict(),
    }
    if stage.is_current_stage is not True:
        result.update(status="blocked", reason="map_acquisition_is_not_current")
        return result

    reader = ocr_provider or RapidOcrReader()
    if not execute:
        observation = analyze_full_screen_map_option(
            first, profile, reader, allow_scaled_profile=allow_scaled_profile
        )
        result["menu_observation"] = observation.to_dict()
        result["reason"] = (
            "execute_not_requested_menu_option_verified"
            if observation.is_selected is True
            else "execute_not_requested_menu_option_not_verified"
        )
        return result
    if right_click_provider is None or hover_provider is None or click_provider is None:
        raise ValueError(
            "right_click_provider, hover_provider, and click_provider are required when execute=True"
        )

    right_click_provider(*right_click_point)
    result["right_clicked"] = True
    wait_provider(menu_wait_s)
    hover_provider(*option_point)
    result["hovered"] = True
    wait_provider(menu_wait_s)
    menu_image = screenshot_provider()
    menu_stage = _read_map_stage(menu_image, stage_components_path, allow_scaled_profile)
    observation = analyze_full_screen_map_option(
        menu_image, profile, reader, allow_scaled_profile=allow_scaled_profile
    )
    result["post_hover_precondition"] = menu_stage.to_dict()
    result["menu_observation"] = observation.to_dict()
    if menu_stage.is_current_stage is not True or observation.is_selected is not True:
        result.update(status="blocked", reason="full_screen_map_menu_verification_failed")
        return result

    click_provider(*option_point)
    result.update(
        status="success",
        reason="verified_full_screen_map_clicked",
        clicked=True,
        read_only=False,
    )
    return result


def enable_fixed_map_size(
    *,
    screenshot_provider: ScreenshotProvider,
    click_provider: PointProvider | None = None,
    wait_provider: WaitProvider = time.sleep,
    stage_components_path: str | Path = DEFAULT_XTALVIEW_STAGE_COMPONENTS,
    map_components_path: str | Path = DEFAULT_XTALVIEW_MAP_ACQUISITION_COMPONENTS,
    execute: bool = True,
    settle_s: float = 0.5,
    allow_scaled_profile: bool = False,
) -> dict[str, Any]:
    return _ensure_selection_control(
        function_name=ENABLE_FIXED_MAP_SIZE_TOOL_NAME,
        action="enable_fixed_map_size",
        component_name=FIXED_MAP_SIZE_COMPONENT_NAME,
        screenshot_provider=screenshot_provider,
        click_provider=click_provider,
        wait_provider=wait_provider,
        stage_components_path=stage_components_path,
        map_components_path=map_components_path,
        execute=execute,
        settle_s=settle_s,
        allow_scaled_profile=allow_scaled_profile,
    )


def read_map_acquisition_info(
    *,
    screenshot_provider: ScreenshotProvider,
    ocr_provider: OcrProvider | None = None,
    stage_components_path: str | Path = DEFAULT_XTALVIEW_STAGE_COMPONENTS,
    map_components_path: str | Path = DEFAULT_XTALVIEW_MAP_ACQUISITION_COMPONENTS,
    allow_scaled_profile: bool = False,
) -> dict[str, Any]:
    image = screenshot_provider()
    stage = _read_map_stage(image, stage_components_path, allow_scaled_profile)
    result: dict[str, Any] = {
        "function": READ_MAP_ACQUISITION_INFO_TOOL_NAME,
        "status": "success",
        "read_only": True,
        "precondition": stage.to_dict(),
    }
    if stage.is_current_stage is not True:
        result.update(status="blocked", reason="map_acquisition_is_not_current")
        return result
    profile = load_map_acquisition_profile(map_components_path)
    try:
        readout = read_map_acquisition_readout(
            image,
            profile,
            ocr_provider or RapidOcrReader(),
            allow_scaled_profile=allow_scaled_profile,
        )
    except (RuntimeError, ValueError) as exc:
        result.update(
            status="blocked",
            reason="map_acquisition_ocr_unreadable",
            error=f"{type(exc).__name__}: {exc}",
        )
        return result
    result.update(readout.to_dict())
    return result


def adjust_map_step_size_for_time(
    *,
    screenshot_provider: ScreenshotProvider,
    text_entry_provider: TextEntryProvider | None = None,
    ocr_provider: OcrProvider | None = None,
    wait_provider: WaitProvider = time.sleep,
    stage_components_path: str | Path = DEFAULT_XTALVIEW_STAGE_COMPONENTS,
    map_components_path: str | Path = DEFAULT_XTALVIEW_MAP_ACQUISITION_COMPONENTS,
    desired_min_minutes: float = 5.0,
    desired_max_minutes: float = 10.0,
    candidates_nm: tuple[float, ...] = MAP_STEP_SIZE_CANDIDATES_NM,
    execute: bool = True,
    settle_s: float = 0.5,
    max_adjustments: int = 4,
    allow_scaled_profile: bool = False,
) -> dict[str, Any]:
    """Use OCR feedback and unit-aware candidate values to reach the target time."""

    desired_min_s = int(round(float(desired_min_minutes) * 60))
    desired_max_s = int(round(float(desired_max_minutes) * 60))
    if desired_min_s <= 0 or desired_max_s < desired_min_s:
        raise ValueError("desired time range must be positive and ordered")
    if settle_s < 0 or max_adjustments < 1:
        raise ValueError("settle_s/max_adjustments are invalid")
    candidates = tuple(sorted({float(value) for value in candidates_nm}))
    if not candidates or any(not np.isfinite(value) or value <= 0 for value in candidates):
        raise ValueError("Step Size candidates must be finite positive values")

    profile = load_map_acquisition_profile(map_components_path)
    reader = ocr_provider or RapidOcrReader()
    result: dict[str, Any] = {
        "function": ADJUST_MAP_STEP_SIZE_TOOL_NAME,
        "status": "dry_run",
        "action": "adjust_map_step_size_for_time",
        "desired_time_range_s": [desired_min_s, desired_max_s],
        "desired_time_range_minutes": [float(desired_min_minutes), float(desired_max_minutes)],
        "candidate_step_sizes_nm": list(candidates),
        "attempts": [],
        "changed": False,
        "read_only": not execute,
    }
    attempted_targets: set[float] = set()
    for _index in range(max_adjustments + 1):
        image = screenshot_provider()
        stage = _read_map_stage(image, stage_components_path, allow_scaled_profile)
        result["precondition"] = stage.to_dict()
        if stage.is_current_stage is not True:
            result.update(status="blocked", reason="map_acquisition_is_not_current")
            return result
        try:
            readout = read_map_acquisition_readout(
                image, profile, reader, allow_scaled_profile=allow_scaled_profile
            )
        except (RuntimeError, ValueError) as exc:
            result.update(
                status="blocked",
                reason="map_acquisition_ocr_unreadable",
                error=f"{type(exc).__name__}: {exc}",
            )
            return result
        observation = readout.to_dict()
        result["final_readout"] = observation
        total_s = readout.total_acquisition_time_s
        if desired_min_s <= total_s <= desired_max_s:
            result.update(
                status="success",
                reason="total_acquisition_time_within_requested_range",
                read_only=not result["changed"],
            )
            return result

        target_nm = recommend_step_size_candidate(
            total_s,
            readout.step_size_nm,
            desired_min_s=desired_min_s,
            desired_max_s=desired_max_s,
            candidates_nm=candidates,
        )
        if target_nm is None:
            result.update(status="blocked", reason="no_step_size_candidate_can_move_time_toward_target")
            return result
        entry = format_step_size_entry(target_nm, readout.step_size_unit)
        attempt = {
            "before": observation,
            "target_step_size_nm": target_nm,
            "displayed_unit": readout.step_size_unit,
            "text_entry": entry,
        }
        result["attempts"].append(attempt)
        result["recommended_step_size_nm"] = target_nm
        result["recommended_text_entry"] = entry
        if not execute:
            result["reason"] = "execute_not_requested_adjustment_recommended"
            return result
        if text_entry_provider is None:
            raise ValueError("text_entry_provider is required when execute=True")
        if target_nm in attempted_targets:
            result.update(status="blocked", reason="step_size_change_not_observed")
            return result
        attempted_targets.add(target_nm)
        target_point = _component_point(profile, STEP_SIZE_COMPONENT_NAME, _image_size(image))
        text_entry_provider(*target_point, entry)
        result["changed"] = True
        result["read_only"] = False
        wait_provider(settle_s)
    result.update(status="blocked", reason="step_size_adjustment_budget_exhausted")
    return result


def enable_retract_ebsd_detector_after_acquisition(
    *,
    screenshot_provider: ScreenshotProvider,
    click_provider: PointProvider | None = None,
    wait_provider: WaitProvider = time.sleep,
    stage_components_path: str | Path = DEFAULT_XTALVIEW_STAGE_COMPONENTS,
    map_components_path: str | Path = DEFAULT_XTALVIEW_MAP_ACQUISITION_COMPONENTS,
    execute: bool = True,
    settle_s: float = 0.5,
    allow_scaled_profile: bool = False,
) -> dict[str, Any]:
    return _ensure_selection_control(
        function_name=ENABLE_RETRACT_AFTER_ACQUISITION_TOOL_NAME,
        action="enable_retract_ebsd_detector_after_acquisition",
        component_name=RETRACT_AFTER_ACQUISITION_COMPONENT_NAME,
        screenshot_provider=screenshot_provider,
        click_provider=click_provider,
        wait_provider=wait_provider,
        stage_components_path=stage_components_path,
        map_components_path=map_components_path,
        execute=execute,
        settle_s=settle_s,
        allow_scaled_profile=allow_scaled_profile,
    )


def start_map_acquisition(
    *,
    screenshot_provider: ScreenshotProvider,
    click_provider: PointProvider | None = None,
    ocr_provider: OcrProvider | None = None,
    stage_components_path: str | Path = DEFAULT_XTALVIEW_STAGE_COMPONENTS,
    map_components_path: str | Path = DEFAULT_XTALVIEW_MAP_ACQUISITION_COMPONENTS,
    processing_components_path: str | Path = DEFAULT_XTALVIEW_PROCESSING_COMPONENTS,
    execute: bool = True,
    allow_scaled_profile: bool = False,
) -> dict[str, Any]:
    """Start once only after the hard time/retract/idle gates pass."""

    image = screenshot_provider()
    stage = _read_map_stage(image, stage_components_path, allow_scaled_profile)
    profile = load_map_acquisition_profile(map_components_path)
    target = _component_point(profile, MAP_ACQUISITION_START_COMPONENT_NAME, _image_size(image))
    result: dict[str, Any] = {
        "function": START_MAP_ACQUISITION_TOOL_NAME,
        "status": "dry_run",
        "action": "start_map_acquisition",
        "target_center_px": target,
        "clicked": False,
        "read_only": not execute,
        "hard_time_range_s": [MAP_START_TIME_MIN_S, MAP_START_TIME_MAX_S],
        "precondition": stage.to_dict(),
    }
    if stage.is_current_stage is not True:
        result.update(status="blocked", reason="map_acquisition_is_not_current")
        return result
    try:
        readout = read_map_acquisition_readout(
            image,
            profile,
            ocr_provider or RapidOcrReader(),
            allow_scaled_profile=allow_scaled_profile,
        )
    except (RuntimeError, ValueError) as exc:
        result.update(
            status="blocked",
            reason="map_acquisition_ocr_unreadable",
            error=f"{type(exc).__name__}: {exc}",
        )
        return result
    retract = analyze_selection_control(
        image,
        profile,
        RETRACT_AFTER_ACQUISITION_COMPONENT_NAME,
        allow_scaled_profile=allow_scaled_profile,
    )
    processing = analyze_xtalview_processing(
        image,
        load_xtalview_processing_profile(processing_components_path),
        allow_scaled_profile=allow_scaled_profile,
    )
    result["readout"] = readout.to_dict()
    result["retract_after_acquisition"] = retract.to_dict()
    result["processing"] = processing.to_dict()
    if not MAP_START_TIME_MIN_S <= readout.total_acquisition_time_s <= MAP_START_TIME_MAX_S:
        result.update(status="blocked", reason="total_acquisition_time_outside_hard_start_range")
        return result
    if not retract.is_checked:
        result.update(status="blocked", reason="retract_after_acquisition_is_not_checked")
        return result
    if processing.is_processing:
        result.update(status="blocked", reason="map_acquisition_already_processing")
        return result
    if not execute:
        result["reason"] = "execute_not_requested_all_start_gates_passed"
        return result
    if click_provider is None:
        raise ValueError("click_provider is required when execute=True")
    click_provider(*target)
    result.update(
        status="success",
        reason="hard_start_gates_passed_single_click_dispatched",
        clicked=True,
        read_only=False,
    )
    return result


def recommend_step_size_candidate(
    total_acquisition_time_s: int,
    current_step_size_nm: float,
    *,
    desired_min_s: int = 300,
    desired_max_s: int = 600,
    candidates_nm: tuple[float, ...] = MAP_STEP_SIZE_CANDIDATES_NM,
) -> float | None:
    """Choose only the next candidate in the direction implied by xTALView timing."""

    total_s = int(total_acquisition_time_s)
    current = float(current_step_size_nm)
    candidates = tuple(sorted({float(value) for value in candidates_nm}))
    if desired_min_s <= total_s <= desired_max_s:
        return None
    tolerance = max(1e-6, abs(current) * 1e-6)
    if total_s > desired_max_s:
        larger = [value for value in candidates if value > current + tolerance]
        return None if not larger else larger[0]
    smaller = [value for value in candidates if value < current - tolerance]
    return None if not smaller else smaller[-1]


def register_xtalview_map_acquisition_tools(
    registry: ToolRegistry,
    *,
    screenshot_provider: ScreenshotProvider,
    click_provider: PointProvider,
    right_click_provider: PointProvider,
    hover_provider: PointProvider,
    text_entry_provider: TextEntryProvider,
    ocr_provider: OcrProvider | None = None,
    wait_provider: WaitProvider = time.sleep,
) -> ToolRegistry:
    no_args = {"type": "object", "properties": {}, "additionalProperties": False}
    registry.register(
        SELECT_FULL_SCREEN_MAP_TOOL_NAME,
        lambda: select_full_screen_map(
            screenshot_provider=screenshot_provider,
            right_click_provider=right_click_provider,
            hover_provider=hover_provider,
            click_provider=click_provider,
            ocr_provider=ocr_provider,
            wait_provider=wait_provider,
        ),
        description="Right-click the calibrated map point, verify Full-screen map by OCR/colors, and click it.",
        input_schema=no_args,
        tags=("xtalview", "ebsd", "map-acquisition", "action"),
    )
    registry.register(
        ENABLE_FIXED_MAP_SIZE_TOOL_NAME,
        lambda: enable_fixed_map_size(
            screenshot_provider=screenshot_provider,
            click_provider=click_provider,
            wait_provider=wait_provider,
        ),
        description="Idempotently enable Fixed Map Size and verify its cyan selected state.",
        input_schema=no_args,
        tags=("xtalview", "ebsd", "map-acquisition", "action"),
    )
    registry.register(
        READ_MAP_ACQUISITION_INFO_TOOL_NAME,
        lambda: read_map_acquisition_info(
            screenshot_provider=screenshot_provider,
            ocr_provider=ocr_provider,
        ),
        description="OCR Total Acquisition Time and the displayed Step Size value/unit.",
        input_schema=no_args,
        tags=("xtalview", "ebsd", "map-acquisition", "observation", "read-only"),
    )
    registry.register(
        ADJUST_MAP_STEP_SIZE_TOOL_NAME,
        lambda desired_min_minutes=5.0, desired_max_minutes=10.0: adjust_map_step_size_for_time(
            screenshot_provider=screenshot_provider,
            text_entry_provider=text_entry_provider,
            ocr_provider=ocr_provider,
            wait_provider=wait_provider,
            desired_min_minutes=desired_min_minutes,
            desired_max_minutes=desired_max_minutes,
        ),
        description="Feedback-adjust Step Size using 200/500/1000/1500 nm candidates to meet the requested time range.",
        input_schema={
            "type": "object",
            "properties": {
                "desired_min_minutes": {"type": "number", "exclusiveMinimum": 0, "default": 5.0},
                "desired_max_minutes": {"type": "number", "exclusiveMinimum": 0, "default": 10.0},
            },
            "additionalProperties": False,
        },
        tags=("xtalview", "ebsd", "map-acquisition", "action", "feedback"),
    )
    registry.register(
        ENABLE_RETRACT_AFTER_ACQUISITION_TOOL_NAME,
        lambda: enable_retract_ebsd_detector_after_acquisition(
            screenshot_provider=screenshot_provider,
            click_provider=click_provider,
            wait_provider=wait_provider,
        ),
        description="Idempotently enable detector retraction after acquisition and verify it.",
        input_schema=no_args,
        tags=("xtalview", "ebsd", "map-acquisition", "action", "safety"),
    )
    registry.register(
        START_MAP_ACQUISITION_TOOL_NAME,
        lambda: start_map_acquisition(
            screenshot_provider=screenshot_provider,
            click_provider=click_provider,
            ocr_provider=ocr_provider,
        ),
        description="Start Map Acquisition once after enforcing 5-15 minutes, retract checked, and idle.",
        input_schema=no_args,
        tags=("xtalview", "ebsd", "map-acquisition", "action", "safety"),
    )
    return registry


def _ensure_selection_control(
    *,
    function_name: str,
    action: str,
    component_name: str,
    screenshot_provider: ScreenshotProvider,
    click_provider: PointProvider | None,
    wait_provider: WaitProvider,
    stage_components_path: str | Path,
    map_components_path: str | Path,
    execute: bool,
    settle_s: float,
    allow_scaled_profile: bool,
) -> dict[str, Any]:
    if settle_s < 0:
        raise ValueError("settle_s cannot be negative")
    first = screenshot_provider()
    stage = _read_map_stage(first, stage_components_path, allow_scaled_profile)
    profile = load_map_acquisition_profile(map_components_path)
    target = _component_point(profile, component_name, _image_size(first))
    before = analyze_selection_control(
        first, profile, component_name, allow_scaled_profile=allow_scaled_profile
    )
    result: dict[str, Any] = {
        "function": function_name,
        "status": "dry_run",
        "action": action,
        "component_name": component_name,
        "target_center_px": target,
        "clicked": False,
        "is_checked": before.is_checked,
        "before": before.to_dict(),
        "read_only": not execute,
        "precondition": stage.to_dict(),
    }
    if stage.is_current_stage is not True:
        result.update(status="blocked", reason="map_acquisition_is_not_current")
        return result
    if before.is_checked:
        result.update(
            status="success" if execute else "dry_run",
            reason="selection_already_checked",
        )
        return result
    if not execute:
        result["reason"] = "execute_not_requested_click_required"
        return result
    if click_provider is None:
        raise ValueError("click_provider is required when execute=True")
    click_provider(*target)
    result["clicked"] = True
    result["read_only"] = False
    wait_provider(settle_s)
    after_image = screenshot_provider()
    after_stage = _read_map_stage(after_image, stage_components_path, allow_scaled_profile)
    after = analyze_selection_control(
        after_image, profile, component_name, allow_scaled_profile=allow_scaled_profile
    )
    result["postcondition"] = after_stage.to_dict()
    result["after"] = after.to_dict()
    result["is_checked"] = after.is_checked
    if after_stage.is_current_stage is not True or not after.is_checked:
        result.update(status="blocked", reason="selection_not_checked_after_click")
        return result
    result.update(status="success", reason="single_click_verified_checked")
    return result


def _read_map_stage(image: np.ndarray, path: str | Path, allow_scaled_profile: bool):
    return analyze_xtalview_stage(
        image,
        load_xtalview_stage_profile(path),
        "map_acquisition",
        allow_scaled_profile=allow_scaled_profile,
    )


def _component_point(
    profile: dict[str, Any],
    component_name: str,
    size: tuple[int, int],
) -> tuple[int, int]:
    component = dict((profile.get("components") or {}).get(component_name) or {})
    center = tuple(float(value) for value in component.get("center_norm") or ())
    if len(center) != 2:
        raise ValueError(f"Component {component_name!r} has no calibrated center")
    return int(round(center[0] * size[0])), int(round(center[1] * size[1]))


def _image_size(image: np.ndarray) -> tuple[int, int]:
    if not isinstance(image, np.ndarray) or image.ndim != 3 or image.size == 0:
        raise ValueError("Screenshot must be a non-empty BGR image")
    return int(image.shape[1]), int(image.shape[0])


__all__ = [
    "ADJUST_MAP_STEP_SIZE_TOOL_NAME",
    "DEFAULT_XTALVIEW_MAP_ACQUISITION_COMPONENTS",
    "ENABLE_FIXED_MAP_SIZE_TOOL_NAME",
    "ENABLE_RETRACT_AFTER_ACQUISITION_TOOL_NAME",
    "MAP_STEP_SIZE_CANDIDATES_NM",
    "READ_MAP_ACQUISITION_INFO_TOOL_NAME",
    "SELECT_FULL_SCREEN_MAP_TOOL_NAME",
    "START_MAP_ACQUISITION_TOOL_NAME",
    "adjust_map_step_size_for_time",
    "enable_fixed_map_size",
    "enable_retract_ebsd_detector_after_acquisition",
    "read_map_acquisition_info",
    "recommend_step_size_candidate",
    "register_xtalview_map_acquisition_tools",
    "select_full_screen_map",
    "start_map_acquisition",
]
