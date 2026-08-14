from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np


XTALVIEW_STAGES: tuple[tuple[str, str, str], ...] = (
    ("detector_setup", "ui_001", "DetectorSetup"),
    ("live_points_inspection", "ui_002", "LivePointsInspection"),
    ("map_acquisition", "ui_003", "MapAcquisition"),
    ("map_inspection", "ui_004", "MapInspection"),
)
XTALVIEW_STAGE_IDS = tuple(stage_id for stage_id, _tag, _name in XTALVIEW_STAGES)


@dataclass(frozen=True)
class XtalViewStageConfig:
    """Calibrated selected-tab color thresholds for the xTALView dark theme."""

    blue_hue_min: int = 85
    blue_hue_max: int = 115
    blue_saturation_min: int = 80
    blue_value_min: int = 100
    active_blue_ratio_min: float = 0.35
    active_margin_min: float = 0.20
    roi_inset_fraction: float = 0.08

    def __post_init__(self) -> None:
        if not 0 <= self.blue_hue_min <= self.blue_hue_max <= 179:
            raise ValueError("blue hue range must be within OpenCV's 0..179 range")
        for name in ("blue_saturation_min", "blue_value_min"):
            if not 0 <= int(getattr(self, name)) <= 255:
                raise ValueError(f"{name} must be between 0 and 255")
        for name in ("active_blue_ratio_min", "active_margin_min", "roi_inset_fraction"):
            if not 0 <= float(getattr(self, name)) < 1:
                raise ValueError(f"{name} must be in [0, 1)")


@dataclass(frozen=True)
class XtalViewStageAssessment:
    target_stage: str
    target_tag: str
    verdict: str
    is_current_stage: bool | None
    detected_stage: str | None
    detected_tag: str | None
    reason: str
    blue_ratios: dict[str, float]
    active_blue_ratio_min: float
    active_margin_min: float
    winner_margin: float | None
    confidence: float
    image_size_px: tuple[int, int]
    reference_size_px: tuple[int, int]
    stage_bboxes_px: dict[str, tuple[int, int, int, int]]
    source_sha256: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_xtalview_stage_profile(components_path: str | Path) -> dict[str, Any]:
    """Load and validate the four stage tabs from component-labeler output."""

    source = Path(components_path)
    payload = json.loads(source.read_text(encoding="utf-8"))
    size = payload.get("image_size") or {}
    reference_size = (int(size.get("width_px", 0)), int(size.get("height_px", 0)))
    if reference_size[0] <= 0 or reference_size[1] <= 0:
        raise ValueError("Component profile has no valid image_size")

    components = payload.get("components") or []
    tabs: dict[str, dict[str, Any]] = {}
    for stage_id, tag, expected_name in XTALVIEW_STAGES:
        matches = [item for item in components if item.get("tag") == tag]
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one component tagged {tag!r}; found {len(matches)}")
        component = matches[0]
        if component.get("name") != expected_name:
            raise ValueError(
                f"Component {tag!r} must be named {expected_name!r}, got {component.get('name')!r}"
            )
        bbox = tuple(float(value) for value in component.get("interaction_bbox_norm") or ())
        if len(bbox) != 4 or not (0 <= bbox[0] < bbox[2] <= 1 and 0 <= bbox[1] < bbox[3] <= 1):
            raise ValueError(f"Component {tag!r} has no valid normalized interaction bbox")
        tabs[stage_id] = {"tag": tag, "name": expected_name, "bbox_norm": bbox}

    return {
        "reference_size_px": reference_size,
        "tabs": tabs,
        "source_sha256": payload.get("source_sha256"),
        "components_path": str(source.resolve()),
    }


def analyze_xtalview_stage(
    screenshot_bgr: np.ndarray,
    profile: dict[str, Any],
    target_stage: str,
    *,
    config: XtalViewStageConfig | None = None,
    allow_scaled_profile: bool = False,
) -> XtalViewStageAssessment:
    """Determine whether one requested xTALView stage is uniquely selected.

    A target is current only when exactly one of the four tabs has a calibrated
    blue background and it is the requested tab. Ambiguous evidence returns
    ``unknown`` with ``is_current_stage=None``.
    """

    cfg = config or XtalViewStageConfig()
    if target_stage not in XTALVIEW_STAGE_IDS:
        raise ValueError(f"Unknown xTALView stage {target_stage!r}; expected {XTALVIEW_STAGE_IDS!r}")
    if not isinstance(screenshot_bgr, np.ndarray) or screenshot_bgr.ndim != 3:
        raise ValueError("screenshot_bgr must be a non-empty BGR image")
    if screenshot_bgr.size == 0 or screenshot_bgr.shape[2] != 3:
        raise ValueError("screenshot_bgr must be a non-empty three-channel BGR image")

    image_size = (int(screenshot_bgr.shape[1]), int(screenshot_bgr.shape[0]))
    reference_size = tuple(int(value) for value in profile.get("reference_size_px") or ())
    if len(reference_size) != 2 or min(reference_size) <= 0:
        raise ValueError("Stage profile has no valid reference_size_px")
    if image_size != reference_size and not allow_scaled_profile:
        raise ValueError(
            f"Screenshot size {image_size} does not match calibrated profile {reference_size}"
        )

    ratios: dict[str, float] = {}
    bboxes: dict[str, tuple[int, int, int, int]] = {}
    tags: dict[str, str] = {}
    for stage_id in XTALVIEW_STAGE_IDS:
        tab = dict((profile.get("tabs") or {}).get(stage_id) or {})
        bbox = _scale_bbox(tuple(tab.get("bbox_norm") or ()), image_size)
        roi, inset_bbox = _inset_crop(screenshot_bgr, bbox, cfg.roi_inset_fraction)
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        blue = (
            (hsv[:, :, 0] >= cfg.blue_hue_min)
            & (hsv[:, :, 0] <= cfg.blue_hue_max)
            & (hsv[:, :, 1] >= cfg.blue_saturation_min)
            & (hsv[:, :, 2] >= cfg.blue_value_min)
        )
        ratios[stage_id] = round(float(np.mean(blue)), 6)
        bboxes[stage_id] = inset_bbox
        tags[stage_id] = str(tab.get("tag") or "")

    ordered = sorted(ratios.items(), key=lambda item: item[1], reverse=True)
    winner_stage, winner_ratio = ordered[0]
    runner_up_ratio = ordered[1][1]
    winner_margin = float(winner_ratio - runner_up_ratio)
    above_threshold = [stage_id for stage_id, ratio in ratios.items() if ratio >= cfg.active_blue_ratio_min]

    detected_stage: str | None = None
    reason: str
    if not above_threshold:
        reason = "no_stage_exceeded_blue_ratio_threshold"
    elif len(above_threshold) > 1:
        reason = "multiple_stages_exceeded_blue_ratio_threshold"
    elif winner_margin < cfg.active_margin_min:
        reason = "blue_stage_margin_too_small"
    else:
        detected_stage = winner_stage
        reason = (
            "target_is_unique_blue_stage"
            if detected_stage == target_stage
            else "another_stage_is_unique_blue_stage"
        )

    if detected_stage is None:
        verdict = "unknown"
        is_current: bool | None = None
        confidence = 0.0
    else:
        is_current = detected_stage == target_stage
        verdict = "current" if is_current else "not_current"
        confidence = min(
            1.0,
            winner_ratio,
            max(0.0, winner_margin / max(cfg.active_margin_min, 1e-9)),
        )

    target_tag = tags[target_stage]
    return XtalViewStageAssessment(
        target_stage=target_stage,
        target_tag=target_tag,
        verdict=verdict,
        is_current_stage=is_current,
        detected_stage=detected_stage,
        detected_tag=None if detected_stage is None else tags[detected_stage],
        reason=reason,
        blue_ratios=ratios,
        active_blue_ratio_min=float(cfg.active_blue_ratio_min),
        active_margin_min=float(cfg.active_margin_min),
        winner_margin=round(winner_margin, 6),
        confidence=round(float(confidence), 4),
        image_size_px=image_size,
        reference_size_px=reference_size,
        stage_bboxes_px=bboxes,
        source_sha256=profile.get("source_sha256"),
    )


def _scale_bbox(
    bbox_norm: tuple[float, ...],
    size_px: tuple[int, int],
) -> tuple[int, int, int, int]:
    if len(bbox_norm) != 4:
        raise ValueError("Stage profile contains an invalid bbox")
    width, height = size_px
    left, top, right, bottom = bbox_norm
    bbox = (
        int(round(left * width)),
        int(round(top * height)),
        int(round(right * width)),
        int(round(bottom * height)),
    )
    if not (0 <= bbox[0] < bbox[2] <= width and 0 <= bbox[1] < bbox[3] <= height):
        raise ValueError(f"Scaled stage bbox {bbox!r} is outside screenshot {size_px!r}")
    return bbox


def _inset_crop(
    image: np.ndarray,
    bbox: tuple[int, int, int, int],
    inset_fraction: float,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    left, top, right, bottom = bbox
    inset = max(1, int(round(min(right - left, bottom - top) * inset_fraction)))
    inset_bbox = (left + inset, top + inset, right - inset, bottom - inset)
    if inset_bbox[0] >= inset_bbox[2] or inset_bbox[1] >= inset_bbox[3]:
        raise ValueError(f"Stage bbox {bbox!r} is too small after inset")
    roi = image[inset_bbox[1] : inset_bbox[3], inset_bbox[0] : inset_bbox[2]]
    if roi.size == 0:
        raise ValueError(f"Stage bbox {bbox!r} produced an empty ROI")
    return roi, inset_bbox
