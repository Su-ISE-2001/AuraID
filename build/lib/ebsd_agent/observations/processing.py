from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np


PROCESSING_COMPONENT_NAME = "processing"


@dataclass(frozen=True)
class XtalViewProcessingConfig:
    """Color and geometry thresholds for xTALView's global progress bar."""

    blue_hue_min: int = 85
    blue_hue_max: int = 115
    blue_saturation_min: int = 80
    blue_value_min: int = 100
    min_component_area_fraction: float = 0.007
    min_component_width_fraction: float = 0.008
    min_component_height_fraction: float = 0.55
    min_component_fill_ratio: float = 0.65
    max_left_offset_fraction: float = 0.012

    def __post_init__(self) -> None:
        if not 0 <= self.blue_hue_min <= self.blue_hue_max <= 179:
            raise ValueError("blue hue range must be within OpenCV's 0..179 range")
        for name in ("blue_saturation_min", "blue_value_min"):
            if not 0 <= int(getattr(self, name)) <= 255:
                raise ValueError(f"{name} must be between 0 and 255")
        for name in (
            "min_component_area_fraction",
            "min_component_width_fraction",
            "min_component_height_fraction",
            "min_component_fill_ratio",
            "max_left_offset_fraction",
        ):
            if not 0 <= float(getattr(self, name)) <= 1:
                raise ValueError(f"{name} must be in [0, 1]")


@dataclass(frozen=True)
class XtalViewProcessingAssessment:
    verdict: str
    is_processing: bool
    reason: str
    blue_ratio: float
    progress_width_fraction: float | None
    candidate_bbox_px: tuple[int, int, int, int] | None
    candidate_area_px: int
    candidate_fill_ratio: float | None
    roi_bbox_px: tuple[int, int, int, int]
    image_size_px: tuple[int, int]
    reference_size_px: tuple[int, int]
    confidence: float
    component_name: str = PROCESSING_COMPONENT_NAME
    source_sha256: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_xtalview_processing_profile(components_path: str | Path) -> dict[str, Any]:
    """Load the global processing progress ROI by exact semantic name."""

    source = Path(components_path)
    payload = json.loads(source.read_text(encoding="utf-8"))
    matches = [
        item
        for item in payload.get("components", [])
        if item.get("name") == PROCESSING_COMPONENT_NAME
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one component named {PROCESSING_COMPONENT_NAME!r}; found {len(matches)}"
        )
    bbox = tuple(float(value) for value in matches[0].get("interaction_bbox_norm") or ())
    if len(bbox) != 4 or not (0 <= bbox[0] < bbox[2] <= 1 and 0 <= bbox[1] < bbox[3] <= 1):
        raise ValueError("Processing component has no valid normalized interaction bbox")
    size = payload.get("image_size") or {}
    reference_size = (int(size.get("width_px", 0)), int(size.get("height_px", 0)))
    if min(reference_size) <= 0:
        raise ValueError("Processing component profile has no valid image_size")
    return {
        "component_name": PROCESSING_COMPONENT_NAME,
        "bbox_norm": bbox,
        "reference_size_px": reference_size,
        "source_sha256": payload.get("source_sha256"),
        "components_path": str(source.resolve()),
    }


def analyze_xtalview_processing(
    screenshot_bgr: np.ndarray,
    profile: dict[str, Any],
    *,
    config: XtalViewProcessingConfig | None = None,
    allow_scaled_profile: bool = False,
) -> XtalViewProcessingAssessment:
    """Detect the global blue processing bar independently of the active stage."""

    cfg = config or XtalViewProcessingConfig()
    if not isinstance(screenshot_bgr, np.ndarray) or screenshot_bgr.ndim != 3:
        raise ValueError("screenshot_bgr must be a non-empty BGR image")
    if screenshot_bgr.size == 0 or screenshot_bgr.shape[2] != 3:
        raise ValueError("screenshot_bgr must be a non-empty three-channel BGR image")

    image_size = (int(screenshot_bgr.shape[1]), int(screenshot_bgr.shape[0]))
    reference_size = tuple(int(value) for value in profile.get("reference_size_px") or ())
    if len(reference_size) != 2 or min(reference_size) <= 0:
        raise ValueError("Processing profile has no valid reference_size_px")
    if image_size != reference_size and not allow_scaled_profile:
        raise ValueError(
            f"Screenshot size {image_size} does not match calibrated profile {reference_size}"
        )

    roi_bbox = _scale_bbox(tuple(profile.get("bbox_norm") or ()), image_size)
    left, top, right, bottom = roi_bbox
    roi = screenshot_bgr[top:bottom, left:right]
    if roi.size == 0:
        raise ValueError("Processing profile produced an empty ROI")
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    blue_mask = (
        (hsv[:, :, 0] >= cfg.blue_hue_min)
        & (hsv[:, :, 0] <= cfg.blue_hue_max)
        & (hsv[:, :, 1] >= cfg.blue_saturation_min)
        & (hsv[:, :, 2] >= cfg.blue_value_min)
    ).astype(np.uint8)

    roi_height, roi_width = blue_mask.shape
    roi_area = roi_height * roi_width
    min_area = max(1, int(math.ceil(roi_area * cfg.min_component_area_fraction)))
    min_width = max(1, int(math.ceil(roi_width * cfg.min_component_width_fraction)))
    min_height = max(1, int(math.ceil(roi_height * cfg.min_component_height_fraction)))
    max_left_offset = int(math.floor(roi_width * cfg.max_left_offset_fraction))

    candidates: list[dict[str, Any]] = []
    count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(blue_mask, 8)
    for index in range(1, count):
        x, y, width, height, area = (int(value) for value in stats[index])
        fill_ratio = area / float(max(1, width * height))
        if (
            x <= max_left_offset
            and area >= min_area
            and width >= min_width
            and height >= min_height
            and fill_ratio >= cfg.min_component_fill_ratio
        ):
            candidates.append(
                {
                    "x": x,
                    "y": y,
                    "width": width,
                    "height": height,
                    "area": area,
                    "fill_ratio": fill_ratio,
                }
            )

    candidate = max(candidates, key=lambda item: item["area"], default=None)
    blue_ratio = float(np.mean(blue_mask))
    if candidate is None:
        return XtalViewProcessingAssessment(
            verdict="idle",
            is_processing=False,
            reason="no_left_anchored_blue_progress_component",
            blue_ratio=round(blue_ratio, 6),
            progress_width_fraction=None,
            candidate_bbox_px=None,
            candidate_area_px=0,
            candidate_fill_ratio=None,
            roi_bbox_px=roi_bbox,
            image_size_px=image_size,
            reference_size_px=reference_size,
            confidence=round(min(1.0, max(0.0, 1.0 - blue_ratio)), 4),
            source_sha256=profile.get("source_sha256"),
        )

    candidate_bbox = (
        left + candidate["x"],
        top + candidate["y"],
        left + candidate["x"] + candidate["width"],
        top + candidate["y"] + candidate["height"],
    )
    progress_width_fraction = candidate["width"] / float(roi_width)
    confidence = min(
        1.0,
        candidate["fill_ratio"],
        candidate["height"] / float(roi_height),
        candidate["area"] / float(min_area * 2),
    )
    return XtalViewProcessingAssessment(
        verdict="processing",
        is_processing=True,
        reason="left_anchored_blue_progress_component_detected",
        blue_ratio=round(blue_ratio, 6),
        progress_width_fraction=round(progress_width_fraction, 6),
        candidate_bbox_px=candidate_bbox,
        candidate_area_px=int(candidate["area"]),
        candidate_fill_ratio=round(float(candidate["fill_ratio"]), 6),
        roi_bbox_px=roi_bbox,
        image_size_px=image_size,
        reference_size_px=reference_size,
        confidence=round(float(confidence), 4),
        source_sha256=profile.get("source_sha256"),
    )


def _scale_bbox(
    bbox_norm: tuple[float, ...],
    size_px: tuple[int, int],
) -> tuple[int, int, int, int]:
    if len(bbox_norm) != 4:
        raise ValueError("Processing profile contains an invalid bbox")
    width, height = size_px
    left, top, right, bottom = bbox_norm
    bbox = (
        int(round(left * width)),
        int(round(top * height)),
        int(round(right * width)),
        int(round(bottom * height)),
    )
    if not (0 <= bbox[0] < bbox[2] <= width and 0 <= bbox[1] < bbox[3] <= height):
        raise ValueError(f"Scaled processing bbox {bbox!r} is outside screenshot {size_px!r}")
    return bbox
