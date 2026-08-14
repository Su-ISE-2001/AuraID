from __future__ import annotations

import json
import math
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from ..observations import (
    OcrProvider,
    OcrToken,
    PhaseRow,
    RapidOcrReader,
    analyze_xtalview_stage,
    load_xtalview_stage_profile,
    match_phase_targets,
    normalize_phase_text,
    parse_index_quality,
    parse_phase_rows,
)
from ..profiles import profile_path
from ..registry import ToolRegistry

from .runtime import DEFAULT_XTALVIEW_STAGE_COMPONENTS


DEFAULT_XTALVIEW_LIVE_POINTS_COMPONENTS = profile_path(
    "EBSD_interface_LivePointsInspection_components.json"
)
DEFAULT_XTALVIEW_ADD_PHASES_COMPONENTS = profile_path(
    "EBSD_interface_LivePointsInspection_Add_Phases_components.json"
)

ADD_PHASES_COMPONENT_NAME = "Add Phases"
ADD_TO_ACTIVE_PHASES_COMPONENT_NAME = "ebsd_live_points_inspection_add_phases_add_phase_button"
CLOSE_ADD_PHASES_COMPONENT_NAME = "ebsd_live_points_inspection_add_phases_close_button"
PHASE_CATALOG_COMPONENT_NAME = "ebsd_live_points_inspection_add_phases_main_frame"
SINGLE_PATTERN_ACQUISITION_COMPONENT_NAME = "Single Pattern Acquisition"
PHASE_ANALYSIS_RESULTS_COMPONENT_NAME = "Phases analysis results"

ADD_PHASES_TOOL_NAME = "xtal_add_phases"
SELECT_PHASES_TOOL_NAME = "xtal_select_phases"
ADD_TO_ACTIVE_PHASES_TOOL_NAME = "xtal_add_to_active_phases"
CLOSE_ADD_PHASES_TOOL_NAME = "xtal_close_add_phases"
SINGLE_PATTERN_ACQUISITION_TOOL_NAME = "xtal_single_pattern_acquisition"
COLLECT_FIVE_POINT_IQ_TOOL_NAME = "xtal_collect_five_point_index_quality"
ASSESS_IQ_GATE_TOOL_NAME = "xtal_assess_index_quality_gate"

ClickProvider = Callable[[int, int], None]
PhaseClickProvider = Callable[[int, int, bool], None]
ScrollProvider = Callable[[int, int, int], None]
ScreenshotProvider = Callable[[], np.ndarray]
WaitProvider = Callable[[float], None]


def add_phases(
    *,
    screenshot_provider: ScreenshotProvider,
    click_provider: ClickProvider | None = None,
    stage_components_path: str | Path = DEFAULT_XTALVIEW_STAGE_COMPONENTS,
    live_points_components_path: str | Path = DEFAULT_XTALVIEW_LIVE_POINTS_COMPONENTS,
    execute: bool = True,
) -> dict[str, Any]:
    return _stage_guarded_click(
        function_name=ADD_PHASES_TOOL_NAME,
        action="add_phases",
        component_name=ADD_PHASES_COMPONENT_NAME,
        action_components_path=live_points_components_path,
        screenshot_provider=screenshot_provider,
        click_provider=click_provider,
        stage_components_path=stage_components_path,
        execute=execute,
    )


def add_to_active_phases(
    *,
    screenshot_provider: ScreenshotProvider,
    click_provider: ClickProvider | None = None,
    stage_components_path: str | Path = DEFAULT_XTALVIEW_STAGE_COMPONENTS,
    add_phases_components_path: str | Path = DEFAULT_XTALVIEW_ADD_PHASES_COMPONENTS,
    execute: bool = True,
) -> dict[str, Any]:
    return _stage_guarded_click(
        function_name=ADD_TO_ACTIVE_PHASES_TOOL_NAME,
        action="add_to_active_phases",
        component_name=ADD_TO_ACTIVE_PHASES_COMPONENT_NAME,
        action_components_path=add_phases_components_path,
        screenshot_provider=screenshot_provider,
        click_provider=click_provider,
        stage_components_path=stage_components_path,
        execute=execute,
    )


def close_add_phases(
    *,
    screenshot_provider: ScreenshotProvider,
    click_provider: ClickProvider | None = None,
    stage_components_path: str | Path = DEFAULT_XTALVIEW_STAGE_COMPONENTS,
    add_phases_components_path: str | Path = DEFAULT_XTALVIEW_ADD_PHASES_COMPONENTS,
    execute: bool = True,
) -> dict[str, Any]:
    return _stage_guarded_click(
        function_name=CLOSE_ADD_PHASES_TOOL_NAME,
        action="close_add_phases",
        component_name=CLOSE_ADD_PHASES_COMPONENT_NAME,
        action_components_path=add_phases_components_path,
        screenshot_provider=screenshot_provider,
        click_provider=click_provider,
        stage_components_path=stage_components_path,
        execute=execute,
    )


def single_pattern_acquisition(
    *,
    screenshot_provider: ScreenshotProvider,
    click_provider: ClickProvider | None = None,
    stage_components_path: str | Path = DEFAULT_XTALVIEW_STAGE_COMPONENTS,
    live_points_components_path: str | Path = DEFAULT_XTALVIEW_LIVE_POINTS_COMPONENTS,
    execute: bool = True,
) -> dict[str, Any]:
    return _stage_guarded_click(
        function_name=SINGLE_PATTERN_ACQUISITION_TOOL_NAME,
        action="single_pattern_acquisition",
        component_name=SINGLE_PATTERN_ACQUISITION_COMPONENT_NAME,
        action_components_path=live_points_components_path,
        screenshot_provider=screenshot_provider,
        click_provider=click_provider,
        stage_components_path=stage_components_path,
        execute=execute,
    )


def select_phases(
    phases: list[str] | tuple[str, ...],
    *,
    screenshot_provider: ScreenshotProvider,
    phase_click_provider: PhaseClickProvider | None = None,
    scroll_provider: ScrollProvider | None = None,
    ocr_provider: OcrProvider | None = None,
    wait_provider: WaitProvider = time.sleep,
    stage_components_path: str | Path = DEFAULT_XTALVIEW_STAGE_COMPONENTS,
    add_phases_components_path: str | Path = DEFAULT_XTALVIEW_ADD_PHASES_COMPONENTS,
    execute: bool = True,
    max_scrolls: int = 80,
    wheel_delta: int = 720,
    settle_s: float = 0.35,
) -> dict[str, Any]:
    """Scan the whole phase catalog, validate unique targets, then select them."""

    targets = [str(value).strip() for value in phases]
    if not targets or any(not value for value in targets):
        raise ValueError("phases must contain at least one non-blank value")
    normalized_targets = [normalize_phase_text(value) for value in targets]
    if len(set(normalized_targets)) != len(normalized_targets):
        raise ValueError("phase targets must be unique after normalization")
    if max_scrolls < 1:
        raise ValueError("max_scrolls must be positive")
    if execute and (phase_click_provider is None or scroll_provider is None):
        raise ValueError("phase_click_provider and scroll_provider are required when execute=True")

    ocr = ocr_provider or RapidOcrReader()
    first = screenshot_provider()
    stage = _read_stage(first, stage_components_path)
    profile = _load_component_profile(add_phases_components_path, PHASE_CATALOG_COMPONENT_NAME)
    _require_image_size(first, profile["reference_size_px"])
    list_bbox = _scale_bbox(profile["bbox_norm"], _image_size(first))
    list_center = _bbox_center(list_bbox)
    result: dict[str, Any] = {
        "function": SELECT_PHASES_TOOL_NAME,
        "status": "dry_run",
        "action": "select_phases",
        "requested_phases": targets,
        "selected_phases": [],
        "clicked_points_px": [],
        "precondition": stage.to_dict(),
        "catalog_pages": 0,
        "catalog_rows": [],
        "reached_bottom": False,
        "read_only": not execute,
    }
    if stage.is_current_stage is not True:
        result.update(status="blocked", reason="live_points_inspection_is_not_current")
        return result

    if not execute:
        roi = _crop(first, list_bbox)
        rows = parse_phase_rows(ocr(roi, 1.0), (roi.shape[1], roi.shape[0]))
        matches = match_phase_targets(targets, rows)
        result["catalog_pages"] = 1
        result["catalog_rows"] = [row.to_dict() for row in rows]
        result["visible_matches"] = {
            target: [row.to_dict() for row in target_matches]
            for target, target_matches in matches.items()
        }
        result["reason"] = "offline_or_dry_run_current_page_only"
        return result

    assert scroll_provider is not None
    assert phase_click_provider is not None
    _scroll_to_boundary(
        screenshot_provider,
        scroll_provider,
        list_bbox,
        list_center,
        direction=1,
        wheel_delta=wheel_delta,
        max_scrolls=max_scrolls,
        settle_s=settle_s,
        wait_provider=wait_provider,
    )
    catalog, page_count, reached_bottom = _scan_catalog_down(
        screenshot_provider,
        scroll_provider,
        ocr,
        list_bbox,
        list_center,
        wheel_delta=wheel_delta,
        max_scrolls=max_scrolls,
        settle_s=settle_s,
        wait_provider=wait_provider,
    )
    result["catalog_pages"] = page_count
    result["catalog_rows"] = [row.to_dict() for row in catalog]
    result["reached_bottom"] = reached_bottom
    if not reached_bottom:
        result.update(status="blocked", reason="phase_catalog_scroll_budget_exhausted")
        return result

    catalog_matches = match_phase_targets(targets, catalog)
    missing = [target for target, matches in catalog_matches.items() if not matches]
    ambiguous = {
        target: [row.to_dict() for row in matches]
        for target, matches in catalog_matches.items()
        if len(matches) > 1
    }
    if missing:
        result.update(status="blocked", reason="requested_phases_not_found", missing=missing)
        return result
    if ambiguous:
        result.update(status="blocked", reason="requested_phases_ambiguous", ambiguous=ambiguous)
        return result

    resolved = {target: matches[0] for target, matches in catalog_matches.items()}
    _scroll_to_boundary(
        screenshot_provider,
        scroll_provider,
        list_bbox,
        list_center,
        direction=1,
        wheel_delta=wheel_delta,
        max_scrolls=max_scrolls,
        settle_s=settle_s,
        wait_provider=wait_provider,
    )
    remaining = list(targets)
    selected: list[str] = []
    previous_roi: np.ndarray | None = None
    for _page in range(max_scrolls + 1):
        screenshot = screenshot_provider()
        roi = _crop(screenshot, list_bbox)
        rows = parse_phase_rows(ocr(roi, 1.0), (roi.shape[1], roi.shape[0]))
        for target in list(remaining):
            wanted = resolved[target]
            visible = [row for row in rows if _same_phase_row(row, wanted)]
            if len(visible) > 1:
                result.update(status="blocked", reason="visible_phase_row_ambiguous")
                return result
            if len(visible) == 1:
                row = visible[0]
                x = list_bbox[0] + row.click_point_px[0]
                y = list_bbox[1] + row.click_point_px[1]
                phase_click_provider(x, y, bool(selected))
                selected.append(target)
                remaining.remove(target)
                result["clicked_points_px"].append((x, y))
                wait_provider(settle_s)
        if not remaining:
            result.update(
                status="success",
                reason="all_requested_phases_selected",
                selected_phases=selected,
                read_only=False,
            )
            return result
        if previous_roi is not None and _same_roi(previous_roi, roi):
            break
        previous_roi = roi.copy()
        scroll_provider(*list_center, -abs(int(wheel_delta)))
        wait_provider(settle_s)

    result.update(
        status="blocked",
        reason="validated_phases_could_not_be_relocated",
        selected_phases=selected,
        remaining_phases=remaining,
        read_only=False,
    )
    return result


def assess_index_quality_gate(
    index_quality_values: list[float] | tuple[float, ...],
    *,
    threshold: float = 25.0,
) -> dict[str, Any]:
    values = [float(value) for value in index_quality_values]
    if len(values) != 5 or any(not math.isfinite(value) or value < 0 for value in values):
        return {
            "function": ASSESS_IQ_GATE_TOOL_NAME,
            "status": "blocked",
            "passed": False,
            "reason": "exactly_five_finite_nonnegative_values_required",
            "values": values,
            "threshold": float(threshold),
            "mean_index_quality": None,
        }
    mean = sum(values) / 5.0
    passed = mean > float(threshold)
    return {
        "function": ASSESS_IQ_GATE_TOOL_NAME,
        "status": "success" if passed else "blocked",
        "passed": passed,
        "reason": "mean_strictly_above_threshold" if passed else "mean_at_or_below_threshold",
        "values": values,
        "threshold": float(threshold),
        "mean_index_quality": round(mean, 4),
        "comparison": ">",
    }


def collect_five_point_index_quality(
    *,
    screenshot_provider: ScreenshotProvider,
    click_provider: ClickProvider,
    ocr_provider: OcrProvider | None = None,
    wait_provider: WaitProvider = time.sleep,
    stage_components_path: str | Path = DEFAULT_XTALVIEW_STAGE_COMPONENTS,
    detector_components_path: str | Path = DEFAULT_XTALVIEW_STAGE_COMPONENTS,
    live_points_components_path: str | Path = DEFAULT_XTALVIEW_LIVE_POINTS_COMPONENTS,
    point_wait_s: float = 1.0,
    threshold: float = 25.0,
    ocr_tolerance: float = 0.1,
) -> dict[str, Any]:
    """Click four detector-view quadrant centers plus center and read five IQs."""

    first = screenshot_provider()
    stage = _read_stage(first, stage_components_path)
    result: dict[str, Any] = {
        "function": COLLECT_FIVE_POINT_IQ_TOOL_NAME,
        "status": "blocked",
        "action": "collect_five_point_index_quality",
        "precondition": stage.to_dict(),
        "points": [],
        "passed": False,
        "threshold": float(threshold),
    }
    if stage.is_current_stage is not True:
        result["reason"] = "live_points_inspection_is_not_current"
        return result

    ocr = ocr_provider or RapidOcrReader()
    detector = _load_component_by_tag(detector_components_path, "ui_005")
    analysis = _load_component_profile(
        live_points_components_path,
        PHASE_ANALYSIS_RESULTS_COMPONENT_NAME,
    )
    image_size = _image_size(first)
    _require_image_size(first, detector["reference_size_px"])
    detector_bbox = _scale_bbox(detector["bbox_norm"], image_size)
    analysis_bbox = _scale_bbox(analysis["bbox_norm"], image_size)
    points = _five_points(detector_bbox)

    values: list[float] = []
    for point_id, point in points:
        click_provider(*point)
        wait_provider(float(point_wait_s))
        screenshot = screenshot_provider()
        roi = _crop(screenshot, analysis_bbox)
        raw_tokens = ocr(roi, 2.0)
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        gray_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        gray_tokens = ocr(gray_bgr, 2.0)
        raw_value, raw_text, raw_conf = parse_index_quality(raw_tokens)
        gray_value, gray_text, gray_conf = parse_index_quality(gray_tokens)
        if abs(raw_value - gray_value) > float(ocr_tolerance):
            result.update(
                reason="index_quality_ocr_readers_disagree",
                disagreement={"raw": raw_value, "grayscale": gray_value},
            )
            return result
        value = (raw_value + gray_value) / 2.0
        values.append(value)
        result["points"].append(
            {
                "point_id": point_id,
                "point_px": point,
                "index_quality": round(value, 4),
                "raw_text": raw_text,
                "grayscale_text": gray_text,
                "confidence": round(min(raw_conf, gray_conf), 4),
                "ocr_tokens": [token.to_dict() for token in raw_tokens],
            }
        )

    gate = assess_index_quality_gate(values, threshold=threshold)
    result.update(
        status=gate["status"],
        reason=gate["reason"],
        passed=gate["passed"],
        values=gate["values"],
        mean_index_quality=gate["mean_index_quality"],
        comparison=gate["comparison"],
    )
    return result


def register_xtalview_live_points_tools(
    registry: ToolRegistry,
    *,
    screenshot_provider: ScreenshotProvider,
    click_provider: ClickProvider,
    phase_click_provider: PhaseClickProvider,
    scroll_provider: ScrollProvider,
    ocr_provider: OcrProvider | None = None,
    wait_provider: WaitProvider = time.sleep,
) -> ToolRegistry:
    no_args = {"type": "object", "properties": {}, "additionalProperties": False}
    registry.register(
        ADD_PHASES_TOOL_NAME,
        lambda: add_phases(screenshot_provider=screenshot_provider, click_provider=click_provider),
        description="Click Add Phases once when Live Points Inspection is current.",
        input_schema=no_args,
        tags=("xtalview", "ebsd", "action", "phases"),
    )
    registry.register(
        SELECT_PHASES_TOOL_NAME,
        lambda phases: select_phases(
            phases,
            screenshot_provider=screenshot_provider,
            phase_click_provider=phase_click_provider,
            scroll_provider=scroll_provider,
            ocr_provider=ocr_provider,
            wait_provider=wait_provider,
        ),
        description="OCR-scan the complete phase catalog and select exact unique requested phases.",
        input_schema={
            "type": "object",
            "properties": {"phases": {"type": "array", "items": {"type": "string"}, "minItems": 1}},
            "required": ["phases"],
            "additionalProperties": False,
        },
        tags=("xtalview", "ebsd", "action", "ocr", "phases"),
    )
    registry.register(
        ADD_TO_ACTIVE_PHASES_TOOL_NAME,
        lambda: add_to_active_phases(screenshot_provider=screenshot_provider, click_provider=click_provider),
        description="Click Add to Active Phases once.",
        input_schema=no_args,
        tags=("xtalview", "ebsd", "action", "phases"),
    )
    registry.register(
        CLOSE_ADD_PHASES_TOOL_NAME,
        lambda: close_add_phases(screenshot_provider=screenshot_provider, click_provider=click_provider),
        description="Close the Add Phases dialog once.",
        input_schema=no_args,
        tags=("xtalview", "ebsd", "action", "phases"),
    )
    registry.register(
        SINGLE_PATTERN_ACQUISITION_TOOL_NAME,
        lambda: single_pattern_acquisition(screenshot_provider=screenshot_provider, click_provider=click_provider),
        description="Click Single Pattern Acquisition once when Live Points Inspection is current.",
        input_schema=no_args,
        tags=("xtalview", "ebsd", "action", "acquisition"),
    )
    registry.register(
        COLLECT_FIVE_POINT_IQ_TOOL_NAME,
        lambda: collect_five_point_index_quality(
            screenshot_provider=screenshot_provider,
            click_provider=click_provider,
            ocr_provider=ocr_provider,
            wait_provider=wait_provider,
        ),
        description="Click five detector-view points, OCR five Index Quality values, and apply the >25 mean gate.",
        input_schema=no_args,
        tags=("xtalview", "ebsd", "action", "ocr", "index-quality"),
    )
    registry.register(
        ASSESS_IQ_GATE_TOOL_NAME,
        lambda index_quality_values, threshold=25.0: assess_index_quality_gate(index_quality_values, threshold=threshold),
        description="Pure five-value Index Quality mean gate using strict greater-than comparison.",
        input_schema={
            "type": "object",
            "properties": {
                "index_quality_values": {"type": "array", "items": {"type": "number"}, "minItems": 5, "maxItems": 5},
                "threshold": {"type": "number", "default": 25.0},
            },
            "required": ["index_quality_values"],
            "additionalProperties": False,
        },
        tags=("xtalview", "ebsd", "analysis", "index-quality"),
    )
    return registry


def _stage_guarded_click(
    *,
    function_name: str,
    action: str,
    component_name: str,
    action_components_path: str | Path,
    screenshot_provider: ScreenshotProvider,
    click_provider: ClickProvider | None,
    stage_components_path: str | Path,
    execute: bool,
) -> dict[str, Any]:
    screenshot = screenshot_provider()
    stage = _read_stage(screenshot, stage_components_path)
    profile = _load_component_profile(action_components_path, component_name)
    _require_image_size(screenshot, profile["reference_size_px"])
    target = _scale_point(profile["center_norm"], _image_size(screenshot))
    result = {
        "function": function_name,
        "status": "dry_run",
        "action": action,
        "component_name": component_name,
        "target_center_px": target,
        "target_center_norm": profile["center_norm"],
        "clicked": False,
        "read_only": not execute,
        "precondition": stage.to_dict(),
    }
    if stage.is_current_stage is not True:
        result.update(status="blocked", reason="live_points_inspection_is_not_current")
        return result
    if not execute:
        result["reason"] = "execute_not_requested"
        return result
    if click_provider is None:
        raise ValueError("click_provider is required when execute=True")
    click_provider(*target)
    result.update(status="success", reason="single_left_click_dispatched", clicked=True, read_only=False)
    return result


def _read_stage(image: np.ndarray, stage_components_path: str | Path):
    profile = load_xtalview_stage_profile(stage_components_path)
    return analyze_xtalview_stage(image, profile, "live_points_inspection")


def _load_component_profile(path: str | Path, name: str) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    matches = [item for item in payload.get("components", []) if item.get("name") == name]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one component named {name!r}; found {len(matches)}")
    component = matches[0]
    return _component_payload(payload, component)


def _load_component_by_tag(path: str | Path, tag: str) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    matches = [item for item in payload.get("components", []) if item.get("tag") == tag]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one component tagged {tag!r}; found {len(matches)}")
    return _component_payload(payload, matches[0])


def _component_payload(payload: dict[str, Any], component: dict[str, Any]) -> dict[str, Any]:
    size = payload.get("image_size") or {}
    reference_size = (int(size.get("width_px", 0)), int(size.get("height_px", 0)))
    bbox = tuple(float(value) for value in component.get("interaction_bbox_norm") or ())
    center = tuple(float(value) for value in component.get("center_norm") or ())
    if min(reference_size) <= 0 or len(bbox) != 4 or len(center) != 2:
        raise ValueError("Component profile is incomplete")
    return {"reference_size_px": reference_size, "bbox_norm": bbox, "center_norm": center}


def _scan_catalog_down(
    screenshot_provider: ScreenshotProvider,
    scroll_provider: ScrollProvider,
    ocr: OcrProvider,
    bbox: tuple[int, int, int, int],
    center: tuple[int, int],
    *, wheel_delta: int, max_scrolls: int, settle_s: float, wait_provider: WaitProvider,
) -> tuple[list[PhaseRow], int, bool]:
    catalog: dict[tuple[str, str], PhaseRow] = {}
    previous: np.ndarray | None = None
    pages = 0
    for index in range(max_scrolls + 1):
        image = screenshot_provider()
        roi = _crop(image, bbox)
        rows = parse_phase_rows(ocr(roi, 1.0), (roi.shape[1], roi.shape[0]))
        for row in rows:
            key = (normalize_phase_text(row.name), normalize_phase_text(row.formula or ""))
            catalog.setdefault(key, row)
        pages += 1
        if previous is not None and _same_roi(previous, roi):
            return list(catalog.values()), pages, True
        if index == max_scrolls:
            break
        previous = roi.copy()
        scroll_provider(*center, -abs(int(wheel_delta)))
        wait_provider(settle_s)
    return list(catalog.values()), pages, False


def _scroll_to_boundary(
    screenshot_provider: ScreenshotProvider,
    scroll_provider: ScrollProvider,
    bbox: tuple[int, int, int, int],
    center: tuple[int, int],
    *, direction: int, wheel_delta: int, max_scrolls: int, settle_s: float, wait_provider: WaitProvider,
) -> None:
    previous = _crop(screenshot_provider(), bbox)
    for _ in range(max_scrolls):
        scroll_provider(*center, abs(int(wheel_delta)) * (1 if direction > 0 else -1))
        wait_provider(settle_s)
        current = _crop(screenshot_provider(), bbox)
        if _same_roi(previous, current):
            return
        previous = current.copy()
    raise RuntimeError("Unable to reach phase catalog scroll boundary within max_scrolls")


def _same_roi(left: np.ndarray, right: np.ndarray, tolerance: float = 0.5) -> bool:
    return left.shape == right.shape and float(np.mean(cv2.absdiff(left, right))) <= tolerance


def _same_phase_row(left: PhaseRow, right: PhaseRow) -> bool:
    return (
        normalize_phase_text(left.name) == normalize_phase_text(right.name)
        and normalize_phase_text(left.formula or "") == normalize_phase_text(right.formula or "")
    )


def _five_points(bbox: tuple[int, int, int, int]) -> list[tuple[str, tuple[int, int]]]:
    left, top, right, bottom = bbox
    width, height = right - left, bottom - top
    return [
        ("upper_left", (round(left + width * 0.25), round(top + height * 0.25))),
        ("upper_right", (round(left + width * 0.75), round(top + height * 0.25))),
        ("lower_left", (round(left + width * 0.25), round(top + height * 0.75))),
        ("lower_right", (round(left + width * 0.75), round(top + height * 0.75))),
        ("center", (round(left + width * 0.50), round(top + height * 0.50))),
    ]


def _image_size(image: np.ndarray) -> tuple[int, int]:
    return int(image.shape[1]), int(image.shape[0])


def _require_image_size(image: np.ndarray, expected: tuple[int, int]) -> None:
    actual = _image_size(image)
    if actual != tuple(expected):
        raise ValueError(f"Screenshot size {actual} does not match calibrated profile {expected}")


def _scale_point(point: tuple[float, float], size: tuple[int, int]) -> tuple[int, int]:
    return round(point[0] * size[0]), round(point[1] * size[1])


def _scale_bbox(bbox: tuple[float, float, float, float], size: tuple[int, int]) -> tuple[int, int, int, int]:
    return (
        round(bbox[0] * size[0]), round(bbox[1] * size[1]),
        round(bbox[2] * size[0]), round(bbox[3] * size[1]),
    )


def _bbox_center(bbox: tuple[int, int, int, int]) -> tuple[int, int]:
    return (round((bbox[0] + bbox[2]) / 2), round((bbox[1] + bbox[3]) / 2))


def _crop(image: np.ndarray, bbox: tuple[int, int, int, int]) -> np.ndarray:
    return image[bbox[1]:bbox[3], bbox[0]:bbox[2]]
