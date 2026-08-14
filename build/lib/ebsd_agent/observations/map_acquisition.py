from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .ocr import OcrProvider, OcrToken, normalize_phase_text


MAP_ACQUISITION_COMPONENT_NAMES = (
    "Map Acquisition fixed right-click position",
    "Full-screen map",
    "Fixed Map Size",
    "Step Size",
    "Retract EBSD Detector After Acquisition",
    "Map Acquisition info",
    "Map Acquisition Start",
)


@dataclass(frozen=True)
class FullScreenMapAssessment:
    verdict: str
    is_selected: bool | None
    reason: str
    recognized_text: str
    text_confidence: float | None
    blue_ratio: float
    white_ratio: float
    bbox_px: tuple[int, int, int, int]
    blue_ratio_min: float
    white_ratio_min: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SelectionControlAssessment:
    component_name: str
    verdict: str
    is_checked: bool
    cyan_pixel_count: int
    cyan_ratio: float
    bbox_px: tuple[int, int, int, int]
    cyan_pixel_count_min: int
    cyan_ratio_min: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class MapAcquisitionReadout:
    total_acquisition_time_text: str
    total_acquisition_time_s: int
    total_acquisition_time_minutes: float
    step_size_text: str
    step_size_value: float
    step_size_unit: str
    step_size_nm: float
    info_ocr_tokens: tuple[dict[str, Any], ...]
    step_size_ocr_tokens: tuple[dict[str, Any], ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_map_acquisition_profile(components_path: str | Path) -> dict[str, Any]:
    """Load exactly the seven semantically named Map Acquisition components."""

    source = Path(components_path)
    import json

    payload = json.loads(source.read_text(encoding="utf-8"))
    size = payload.get("image_size") or {}
    reference_size = (int(size.get("width_px", 0)), int(size.get("height_px", 0)))
    if min(reference_size) <= 0:
        raise ValueError("Map Acquisition component profile has no valid image_size")

    components: dict[str, dict[str, Any]] = {}
    for name in MAP_ACQUISITION_COMPONENT_NAMES:
        matches = [item for item in payload.get("components", []) if item.get("name") == name]
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one component named {name!r}; found {len(matches)}")
        item = matches[0]
        frame_bbox = tuple(float(value) for value in item.get("frame_bbox_norm") or ())
        interaction_bbox = tuple(
            float(value) for value in item.get("interaction_bbox_norm") or ()
        )
        center = tuple(float(value) for value in item.get("center_norm") or ())
        if not _valid_bbox(frame_bbox) or not _valid_bbox(interaction_bbox) or len(center) != 2:
            raise ValueError(f"Component {name!r} has incomplete calibrated coordinates")
        components[name] = {
            "tag": item.get("tag"),
            "frame_bbox_norm": frame_bbox,
            "interaction_bbox_norm": interaction_bbox,
            "center_norm": center,
        }
    if len(payload.get("components", [])) != len(MAP_ACQUISITION_COMPONENT_NAMES):
        raise ValueError("Map Acquisition profile must contain exactly seven components")
    return {
        "reference_size_px": reference_size,
        "components": components,
        "source_sha256": payload.get("source_sha256"),
        "components_path": str(source.resolve()),
    }


def analyze_full_screen_map_option(
    screenshot_bgr: np.ndarray,
    profile: dict[str, Any],
    ocr_provider: OcrProvider,
    *,
    allow_scaled_profile: bool = False,
    blue_ratio_min: float = 0.45,
    white_ratio_min: float = 0.05,
    ocr_confidence_min: float = 0.80,
) -> FullScreenMapAssessment:
    """Require exact OCR text and the selected blue/white menu appearance."""

    size = _validate_image(screenshot_bgr, profile, allow_scaled_profile)
    bbox = _component_bbox(profile, "Full-screen map", size, "frame_bbox_norm")
    roi = _crop(screenshot_bgr, bbox)
    tokens = ocr_provider(roi, 3.0)
    matches = [
        token
        for token in tokens
        if normalize_phase_text(token.text) == "fullscreenmap"
        and token.confidence >= float(ocr_confidence_min)
    ]
    text = " | ".join(token.text for token in tokens)
    confidence = max((token.confidence for token in matches), default=None)

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    blue = (
        (hsv[:, :, 0] >= 85)
        & (hsv[:, :, 0] <= 115)
        & (hsv[:, :, 1] >= 80)
        & (hsv[:, :, 2] >= 100)
    )
    white = (hsv[:, :, 1] <= 60) & (hsv[:, :, 2] >= 175)
    blue_ratio = float(np.mean(blue))
    white_ratio = float(np.mean(white))

    if not matches:
        verdict, selected, reason = "unknown", None, "full_screen_map_text_not_uniquely_recognized"
    elif blue_ratio < blue_ratio_min or white_ratio < white_ratio_min:
        verdict, selected, reason = "not_selected", False, "menu_text_found_without_selected_colors"
    else:
        verdict, selected, reason = "selected", True, "exact_text_on_blue_background_with_white_text"
    return FullScreenMapAssessment(
        verdict=verdict,
        is_selected=selected,
        reason=reason,
        recognized_text=text,
        text_confidence=None if confidence is None else round(float(confidence), 4),
        blue_ratio=round(blue_ratio, 6),
        white_ratio=round(white_ratio, 6),
        bbox_px=bbox,
        blue_ratio_min=float(blue_ratio_min),
        white_ratio_min=float(white_ratio_min),
    )


def analyze_selection_control(
    screenshot_bgr: np.ndarray,
    profile: dict[str, Any],
    component_name: str,
    *,
    allow_scaled_profile: bool = False,
    cyan_pixel_count_min: int = 6,
    cyan_ratio_min: float = 0.04,
) -> SelectionControlAssessment:
    """Read xTALView radio/checkbox selection from its cyan mark."""

    if component_name not in {"Fixed Map Size", "Retract EBSD Detector After Acquisition"}:
        raise ValueError(f"Unsupported selection component: {component_name!r}")
    size = _validate_image(screenshot_bgr, profile, allow_scaled_profile)
    bbox = _component_bbox(profile, component_name, size, "frame_bbox_norm")
    roi = _crop(screenshot_bgr, bbox)
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    cyan = (
        (hsv[:, :, 0] >= 85)
        & (hsv[:, :, 0] <= 115)
        & (hsv[:, :, 1] >= 80)
        & (hsv[:, :, 2] >= 100)
    )
    count = int(np.count_nonzero(cyan))
    ratio = float(np.mean(cyan))
    checked = count >= int(cyan_pixel_count_min) and ratio >= float(cyan_ratio_min)
    return SelectionControlAssessment(
        component_name=component_name,
        verdict="checked" if checked else "unchecked",
        is_checked=checked,
        cyan_pixel_count=count,
        cyan_ratio=round(ratio, 6),
        bbox_px=bbox,
        cyan_pixel_count_min=int(cyan_pixel_count_min),
        cyan_ratio_min=float(cyan_ratio_min),
    )


def read_map_acquisition_readout(
    screenshot_bgr: np.ndarray,
    profile: dict[str, Any],
    ocr_provider: OcrProvider,
    *,
    allow_scaled_profile: bool = False,
) -> MapAcquisitionReadout:
    """OCR Total Acquisition Time and the currently displayed Step Size/unit."""

    size = _validate_image(screenshot_bgr, profile, allow_scaled_profile)
    info_bbox = _component_bbox(profile, "Map Acquisition info", size, "frame_bbox_norm")
    step_bbox = _component_bbox(profile, "Step Size", size, "frame_bbox_norm")
    info_tokens = ocr_provider(_crop(screenshot_bgr, info_bbox), 2.0)
    step_tokens = ocr_provider(_crop(screenshot_bgr, step_bbox), 3.0)
    time_text, total_s = parse_total_acquisition_time(info_tokens)
    step_text, step_value, step_unit, step_nm = parse_step_size(step_tokens)
    return MapAcquisitionReadout(
        total_acquisition_time_text=time_text,
        total_acquisition_time_s=total_s,
        total_acquisition_time_minutes=round(total_s / 60.0, 4),
        step_size_text=step_text,
        step_size_value=step_value,
        step_size_unit=step_unit,
        step_size_nm=round(step_nm, 6),
        info_ocr_tokens=tuple(token.to_dict() for token in info_tokens),
        step_size_ocr_tokens=tuple(token.to_dict() for token in step_tokens),
    )


def parse_total_acquisition_time(tokens: list[OcrToken]) -> tuple[str, int]:
    text = " ".join(token.text.strip() for token in tokens if token.text.strip())
    match = re.search(
        r"total\s*acquisition\s*time\s*[:=]?\s*(\d{1,3}:\d{2}:\d{2}|\d{1,3}:\d{2})",
        text,
        flags=re.IGNORECASE,
    )
    if match:
        raw = match.group(1)
        parts = [int(value) for value in raw.split(":")]
        if len(parts) == 3:
            hours, minutes, seconds = parts
        else:
            hours, minutes, seconds = 0, parts[0], parts[1]
        if minutes >= 60 and len(parts) == 3 or seconds >= 60:
            raise ValueError(f"Invalid Total Acquisition Time: {raw!r}")
        return raw, hours * 3600 + minutes * 60 + seconds

    unit_match = re.search(
        r"total\s*acquisition\s*time\s*[:=]?\s*(\d+(?:[.,]\d+)?)\s*(hours?|hrs?|h|minutes?|mins?|m|seconds?|secs?|s)\b",
        text,
        flags=re.IGNORECASE,
    )
    if not unit_match:
        raise ValueError("Expected exactly one readable Total Acquisition Time")
    value = float(unit_match.group(1).replace(",", "."))
    unit = unit_match.group(2).casefold()
    multiplier = 3600 if unit.startswith(("h", "hr")) else 60 if unit.startswith(("m", "min")) else 1
    seconds = int(round(value * multiplier))
    if seconds < 0:
        raise ValueError("Total Acquisition Time must be nonnegative")
    return unit_match.group(0), seconds


def parse_step_size(tokens: list[OcrToken]) -> tuple[str, float, str, float]:
    text = " ".join(token.text.strip() for token in tokens if token.text.strip())
    direct_matches = []
    for token in tokens:
        direct_matches.extend(
            re.findall(
                r"(\d+(?:[.,]\d+)?)\s*(nm|[uμµ]m)\b",
                token.text,
                flags=re.IGNORECASE,
            )
        )
    if len(direct_matches) == 1:
        raw_value, raw_unit = direct_matches[0]
    elif direct_matches:
        raise ValueError(f"Expected exactly one Step Size value and unit; found {len(direct_matches)}")
    else:
        unit_tokens = [
            token
            for token in tokens
            if re.fullmatch(r"nm|[uμµ]m", token.text.strip(), flags=re.IGNORECASE)
        ]
        if len(unit_tokens) != 1:
            raise ValueError(f"Expected exactly one Step Size unit; found {len(unit_tokens)}")
        unit_token = unit_tokens[0]
        number_tokens = [
            token
            for token in tokens
            if re.fullmatch(r"\d+(?:[.,]\d+)?", token.text.strip())
            and token.bbox_px[0] < unit_token.bbox_px[0]
            and abs(token.center_px[1] - unit_token.center_px[1]) <= 10
        ]
        if not number_tokens:
            raise ValueError("Expected a numeric Step Size before its unit")
        number_tokens.sort(key=lambda token: token.bbox_px[0])
        raw_value = _merge_numeric_ocr_fragments(number_tokens)
        raw_unit = unit_token.text.strip()
    value = float(raw_value.replace(",", "."))
    if not math.isfinite(value) or value <= 0:
        raise ValueError("Step Size must be a finite positive number")
    unit = "nm" if raw_unit.casefold() == "nm" else "μm"
    value_nm = value if unit == "nm" else value * 1000.0
    return text, value, unit, value_nm


def _merge_numeric_ocr_fragments(tokens: list[OcrToken]) -> str:
    merged = tokens[0].text.strip().replace(",", ".")
    previous = tokens[0]
    for token in tokens[1:]:
        fragment = token.text.strip().replace(",", ".")
        # RapidOCR may split a decimal into overlapping boxes (for example
        # ``275.6`` and ``61``).  Merge the largest shared suffix/prefix only
        # when the boxes overlap or touch; separated tokens remain ambiguous.
        if token.bbox_px[0] > previous.bbox_px[2] + 2:
            raise ValueError("Separated numeric OCR tokens cannot form one Step Size")
        overlap = 0
        for width in range(min(len(merged), len(fragment)), 0, -1):
            if merged[-width:] == fragment[:width]:
                overlap = width
                break
        merged += fragment[overlap:]
        previous = token
    if not re.fullmatch(r"\d+(?:\.\d+)?", merged):
        raise ValueError(f"Merged Step Size is not numeric: {merged!r}")
    return merged


def format_step_size_entry(step_size_nm: float, displayed_unit: str) -> str:
    value_nm = float(step_size_nm)
    if not math.isfinite(value_nm) or value_nm <= 0:
        raise ValueError("step_size_nm must be finite and positive")
    unit = str(displayed_unit).strip().casefold().replace("µ", "μ")
    if unit == "nm":
        return str(int(round(value_nm))) if value_nm.is_integer() else f"{value_nm:g}"
    if unit in {"μm", "um"}:
        return f"{value_nm / 1000.0:.1f}"
    raise ValueError(f"Unsupported displayed Step Size unit: {displayed_unit!r}")


def _validate_image(
    image: np.ndarray,
    profile: dict[str, Any],
    allow_scaled_profile: bool,
) -> tuple[int, int]:
    if not isinstance(image, np.ndarray) or image.ndim != 3 or image.size == 0 or image.shape[2] != 3:
        raise ValueError("screenshot_bgr must be a non-empty three-channel BGR image")
    size = (int(image.shape[1]), int(image.shape[0]))
    reference = tuple(int(value) for value in profile.get("reference_size_px") or ())
    if len(reference) != 2 or min(reference) <= 0:
        raise ValueError("Map Acquisition profile has no valid reference_size_px")
    if size != reference and not allow_scaled_profile:
        raise ValueError(f"Screenshot size {size} does not match calibrated profile {reference}")
    return size


def _component_bbox(
    profile: dict[str, Any],
    name: str,
    size: tuple[int, int],
    key: str,
) -> tuple[int, int, int, int]:
    component = dict((profile.get("components") or {}).get(name) or {})
    bbox = tuple(float(value) for value in component.get(key) or ())
    if not _valid_bbox(bbox):
        raise ValueError(f"Component {name!r} has no valid {key}")
    width, height = size
    scaled = (
        int(round(bbox[0] * width)),
        int(round(bbox[1] * height)),
        int(round(bbox[2] * width)),
        int(round(bbox[3] * height)),
    )
    if not (0 <= scaled[0] < scaled[2] <= width and 0 <= scaled[1] < scaled[3] <= height):
        raise ValueError(f"Scaled component bbox {scaled!r} is outside screenshot {size!r}")
    return scaled


def _crop(image: np.ndarray, bbox: tuple[int, int, int, int]) -> np.ndarray:
    left, top, right, bottom = bbox
    roi = image[top:bottom, left:right]
    if roi.size == 0:
        raise ValueError(f"Component bbox {bbox!r} produced an empty ROI")
    return roi


def _valid_bbox(value: tuple[float, ...]) -> bool:
    return len(value) == 4 and 0 <= value[0] < value[2] <= 1 and 0 <= value[1] < value[3] <= 1


__all__ = [
    "FullScreenMapAssessment",
    "MAP_ACQUISITION_COMPONENT_NAMES",
    "MapAcquisitionReadout",
    "SelectionControlAssessment",
    "analyze_full_screen_map_option",
    "analyze_selection_control",
    "format_step_size_entry",
    "load_map_acquisition_profile",
    "parse_step_size",
    "parse_total_acquisition_time",
    "read_map_acquisition_readout",
]
