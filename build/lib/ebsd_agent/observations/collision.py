from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np


@dataclass(frozen=True)
class FullInsertCollisionConfig:
    """Calibrated detector-preview parameters, relative to the CCD crop."""

    safety_margin_px: float = 3.0
    red_min: int = 160
    red_dominance: int = 50
    red_saturation_min: int = 100
    red_value_min: int = 100
    min_indicator_pixels: int = 300
    min_indicator_width_fraction: float = 0.05
    min_indicator_height_fraction: float = 0.10
    dark_threshold: int = 75
    sample_search_bbox_norm: tuple[float, float, float, float] = (0.20, 0.28, 0.56, 0.90)
    sample_seed_norm: tuple[float, float] = (0.405, 0.60)
    sample_min_area_fraction: float = 0.01
    sample_max_seed_distance_fraction: float = 0.25

    def __post_init__(self) -> None:
        if self.safety_margin_px < 0:
            raise ValueError("safety_margin_px cannot be negative")
        if not 0 <= self.dark_threshold <= 255:
            raise ValueError("dark_threshold must be between 0 and 255")
        for name in ("red_min", "red_dominance", "red_saturation_min", "red_value_min"):
            if not 0 <= int(getattr(self, name)) <= 255:
                raise ValueError(f"{name} must be between 0 and 255")
        left, top, right, bottom = self.sample_search_bbox_norm
        if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
            raise ValueError("sample_search_bbox_norm must be a normalized bbox")
        seed_x, seed_y = self.sample_seed_norm
        if not 0 <= seed_x <= 1 or not 0 <= seed_y <= 1:
            raise ValueError("sample_seed_norm must be normalized")


@dataclass(frozen=True)
class FullInsertCollisionAssessment:
    verdict: str
    safe_to_move: bool
    reason: str
    clearance_px: float | None
    signed_row_clearance_px: float | None
    clearance_p01_px: float | None
    clearance_p05_px: float | None
    safety_margin_px: float
    indicator_bbox_px: tuple[int, int, int, int] | None
    indicator_pixels: int
    sample_bbox_px: tuple[int, int, int, int] | None
    sample_pixels: int
    nearest_indicator_point_px: tuple[int, int] | None
    nearest_sample_point_px: tuple[int, int] | None
    confidence: float
    ccd_bbox_px: tuple[int, int, int, int] | None = None
    evidence_paths: dict[str, str] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CollisionAnalysisArtifacts:
    ccd_bgr: np.ndarray
    indicator_mask: np.ndarray
    sample_mask: np.ndarray
    overlay_bgr: np.ndarray


def analyze_full_insert_collision(
    ccd_bgr: np.ndarray,
    config: FullInsertCollisionConfig | None = None,
) -> tuple[FullInsertCollisionAssessment, CollisionAnalysisArtifacts]:
    """Measure the gap between the Full-position red line and the sample.

    Missing or ambiguous evidence is returned as ``unknown`` and never permits
    movement. The red component touching the CCD crop border is deliberately
    ignored because the supplied labeling fixture contains a red annotation
    rectangle around the CCD; xTALView's real preview is an internal polyline.
    """

    cfg = config or FullInsertCollisionConfig()
    if not isinstance(ccd_bgr, np.ndarray) or ccd_bgr.ndim != 3 or ccd_bgr.shape[2] != 3:
        raise ValueError("ccd_bgr must be a non-empty BGR image")
    if ccd_bgr.size == 0:
        raise ValueError("ccd_bgr cannot be empty")

    indicator_mask, indicator = _extract_indicator(ccd_bgr, cfg)
    if indicator is None:
        assessment = _unknown(cfg, "full_position_indicator_not_detected")
        return assessment, _artifacts(ccd_bgr, indicator_mask, np.zeros_like(indicator_mask), assessment)

    sample_mask, sample = _extract_sample(ccd_bgr, indicator_mask, cfg)
    if sample is None:
        assessment = _unknown(
            cfg,
            "sample_not_detected_in_calibrated_search_region",
            indicator_bbox=indicator["bbox"],
            indicator_pixels=indicator["pixels"],
        )
        return assessment, _artifacts(ccd_bgr, indicator_mask, sample_mask, assessment)

    distance_map = cv2.distanceTransform((sample_mask == 0).astype(np.uint8), cv2.DIST_L2, 5)
    indicator_points = np.argwhere(indicator_mask > 0)
    values = distance_map[indicator_mask > 0]
    if values.size == 0 or not np.all(np.isfinite(values)):
        assessment = _unknown(
            cfg,
            "clearance_could_not_be_measured",
            indicator_bbox=indicator["bbox"],
            indicator_pixels=indicator["pixels"],
            sample_bbox=sample["bbox"],
            sample_pixels=sample["pixels"],
        )
        return assessment, _artifacts(ccd_bgr, indicator_mask, sample_mask, assessment)

    index = int(np.argmin(values))
    indicator_y, indicator_x = (int(value) for value in indicator_points[index])
    euclidean_clearance = float(values[index])
    sample_point = _nearest_mask_point(sample_mask, indicator_x, indicator_y, euclidean_clearance)
    signed_clearance, signed_points = _signed_row_clearance(indicator_mask, sample_mask)
    clearance = euclidean_clearance
    if signed_clearance is not None:
        clearance = min(clearance, max(0.0, signed_clearance))
        if signed_points is not None and signed_clearance <= euclidean_clearance:
            indicator_x, indicator_y, sample_x, sample_y = signed_points
            sample_point = (sample_x, sample_y)
    # Treat the configured threshold as a strict lower bound: a clearance
    # exactly equal to the threshold is allowed.
    collision_risk = clearance < float(cfg.safety_margin_px)
    assessment = FullInsertCollisionAssessment(
        verdict="collision_risk" if collision_risk else "clear",
        safe_to_move=not collision_risk,
        reason=(
            "clearance_strictly_below_safety_margin"
            if collision_risk
            else "clearance_at_or_above_safety_margin"
        ),
        clearance_px=round(clearance, 3),
        signed_row_clearance_px=(
            None if signed_clearance is None else round(float(signed_clearance), 3)
        ),
        clearance_p01_px=round(float(np.percentile(values, 1)), 3),
        clearance_p05_px=round(float(np.percentile(values, 5)), 3),
        safety_margin_px=float(cfg.safety_margin_px),
        indicator_bbox_px=indicator["bbox"],
        indicator_pixels=indicator["pixels"],
        sample_bbox_px=sample["bbox"],
        sample_pixels=sample["pixels"],
        nearest_indicator_point_px=(indicator_x, indicator_y),
        nearest_sample_point_px=sample_point,
        confidence=round(min(indicator["confidence"], sample["confidence"]), 4),
    )
    return assessment, _artifacts(ccd_bgr, indicator_mask, sample_mask, assessment)


def analyze_full_hover_screenshot(
    screenshot_bgr: np.ndarray,
    ccd_bbox_px: tuple[int, int, int, int],
    *,
    config: FullInsertCollisionConfig | None = None,
) -> tuple[FullInsertCollisionAssessment, CollisionAnalysisArtifacts]:
    """Crop the calibrated CCD region from a full xTALView screenshot."""

    if not isinstance(screenshot_bgr, np.ndarray) or screenshot_bgr.ndim != 3:
        raise ValueError("screenshot_bgr must be a BGR image")
    left, top, right, bottom = (int(value) for value in ccd_bbox_px)
    height, width = screenshot_bgr.shape[:2]
    if not (0 <= left < right <= width and 0 <= top < bottom <= height):
        raise ValueError(f"CCD bbox {ccd_bbox_px!r} is outside screenshot {width}x{height}")
    assessment, artifacts = analyze_full_insert_collision(screenshot_bgr[top:bottom, left:right], config)
    assessment = _replace_assessment(assessment, ccd_bbox_px=(left, top, right, bottom))
    artifacts.overlay_bgr = _draw_overlay(
        artifacts.ccd_bgr,
        artifacts.indicator_mask,
        artifacts.sample_mask,
        assessment,
    )
    return assessment, artifacts


def save_collision_evidence(
    artifacts: CollisionAnalysisArtifacts,
    assessment: FullInsertCollisionAssessment,
    output_dir: str | Path,
    *,
    prefix: str = "full_hover_collision",
) -> FullInsertCollisionAssessment:
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    paths = {
        "ccd": target / f"{prefix}_ccd.png",
        "indicator_mask": target / f"{prefix}_indicator_mask.png",
        "sample_mask": target / f"{prefix}_sample_mask.png",
        "overlay": target / f"{prefix}_overlay.png",
    }
    _write_image(paths["ccd"], artifacts.ccd_bgr)
    _write_image(paths["indicator_mask"], artifacts.indicator_mask)
    _write_image(paths["sample_mask"], artifacts.sample_mask)
    _write_image(paths["overlay"], artifacts.overlay_bgr)
    return _replace_assessment(
        assessment,
        evidence_paths={name: str(path) for name, path in paths.items()},
    )


def _extract_indicator(
    image: np.ndarray,
    cfg: FullInsertCollisionConfig,
) -> tuple[np.ndarray, dict[str, Any] | None]:
    height, width = image.shape[:2]
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    hsv_red = cv2.bitwise_or(
        cv2.inRange(hsv, (0, cfg.red_saturation_min, cfg.red_value_min), (12, 255, 255)),
        cv2.inRange(hsv, (168, cfg.red_saturation_min, cfg.red_value_min), (179, 255, 255)),
    )
    blue, green, red = cv2.split(image)
    red_i16 = red.astype(np.int16)
    dominant = (
        (red_i16 >= cfg.red_min)
        & ((red_i16 - green.astype(np.int16)) >= cfg.red_dominance)
        & ((red_i16 - blue.astype(np.int16)) >= cfg.red_dominance)
    )
    raw = cv2.bitwise_and(hsv_red, dominant.astype(np.uint8) * 255)
    raw = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8), iterations=1)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(raw, connectivity=8)
    candidates: list[tuple[float, int]] = []
    border_margin = max(3, int(round(min(width, height) * 0.01)))
    for label in range(1, count):
        x, y, component_width, component_height, area = (int(value) for value in stats[label])
        if area < cfg.min_indicator_pixels:
            continue
        if component_width < width * cfg.min_indicator_width_fraction:
            continue
        if component_height < height * cfg.min_indicator_height_fraction:
            continue
        if (
            x <= border_margin
            or y <= border_margin
            or x + component_width >= width - border_margin
            or y + component_height >= height - border_margin
        ):
            continue
        score = float(area) * (1.0 + component_height / max(1.0, height))
        candidates.append((score, label))
    mask = np.zeros_like(raw)
    if not candidates:
        return mask, None
    _, selected = max(candidates)
    mask[labels == selected] = 255
    x, y, component_width, component_height, area = (int(value) for value in stats[selected])
    confidence = 0.5 + 0.25 * min(1.0, area / max(1.0, cfg.min_indicator_pixels * 3.0))
    confidence += 0.25 * min(1.0, component_height / max(1.0, height * 0.30))
    return mask, {
        "bbox": (x, y, x + component_width, y + component_height),
        "pixels": area,
        "confidence": float(confidence),
    }


def _extract_sample(
    image: np.ndarray,
    indicator_mask: np.ndarray,
    cfg: FullInsertCollisionConfig,
) -> tuple[np.ndarray, dict[str, Any] | None]:
    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    dark = (gray < cfg.dark_threshold).astype(np.uint8) * 255
    indicator_guard = cv2.dilate(indicator_mask, np.ones((3, 3), np.uint8), iterations=1)
    dark[indicator_guard > 0] = 0

    left_n, top_n, right_n, bottom_n = cfg.sample_search_bbox_norm
    left, top = int(round(left_n * width)), int(round(top_n * height))
    right, bottom = int(round(right_n * width)), int(round(bottom_n * height))
    search_mask = np.zeros_like(dark)
    search_mask[top:bottom, left:right] = 255
    dark = cv2.bitwise_and(dark, search_mask)
    dark = cv2.morphologyEx(
        dark,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
        iterations=2,
    )
    dark = cv2.morphologyEx(
        dark,
        cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
        iterations=1,
    )
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(dark, connectivity=8)
    seed_x, seed_y = cfg.sample_seed_norm[0] * width, cfg.sample_seed_norm[1] * height
    diagonal = float(np.hypot(width, height))
    minimum_area = max(50, int(round(width * height * cfg.sample_min_area_fraction)))
    candidates: list[tuple[float, int, float]] = []
    for label in range(1, count):
        area = int(stats[label, cv2.CC_STAT_AREA])
        if area < minimum_area:
            continue
        center_x, center_y = (float(value) for value in centroids[label])
        distance = float(np.hypot(center_x - seed_x, center_y - seed_y))
        if distance > diagonal * cfg.sample_max_seed_distance_fraction:
            continue
        candidates.append((area / (1.0 + distance * distance), label, distance))
    mask = np.zeros_like(dark)
    if not candidates:
        return mask, None
    _, selected, seed_distance = max(candidates)
    mask[labels == selected] = 255
    x, y, component_width, component_height, area = (int(value) for value in stats[selected])
    area_score = min(1.0, area / max(1.0, minimum_area * 5.0))
    seed_score = max(
        0.0,
        1.0 - seed_distance / max(1.0, diagonal * cfg.sample_max_seed_distance_fraction),
    )
    return mask, {
        "bbox": (x, y, x + component_width, y + component_height),
        "pixels": area,
        "confidence": float(0.5 + 0.25 * area_score + 0.25 * seed_score),
    }


def _nearest_mask_point(
    mask: np.ndarray,
    x: int,
    y: int,
    distance: float,
) -> tuple[int, int] | None:
    radius = max(3, int(np.ceil(distance)) + 3)
    top, bottom = max(0, y - radius), min(mask.shape[0], y + radius + 1)
    left, right = max(0, x - radius), min(mask.shape[1], x + radius + 1)
    points = np.argwhere(mask[top:bottom, left:right] > 0)
    if points.size:
        points[:, 0] += top
        points[:, 1] += left
    else:
        points = np.argwhere(mask > 0)
    if points.size == 0:
        return None
    squared = (points[:, 1] - x) ** 2 + (points[:, 0] - y) ** 2
    selected = points[int(np.argmin(squared))]
    return int(selected[1]), int(selected[0])


def _unknown(
    cfg: FullInsertCollisionConfig,
    reason: str,
    *,
    indicator_bbox: tuple[int, int, int, int] | None = None,
    indicator_pixels: int = 0,
    sample_bbox: tuple[int, int, int, int] | None = None,
    sample_pixels: int = 0,
) -> FullInsertCollisionAssessment:
    return FullInsertCollisionAssessment(
        verdict="unknown",
        safe_to_move=False,
        reason=reason,
        clearance_px=None,
        signed_row_clearance_px=None,
        clearance_p01_px=None,
        clearance_p05_px=None,
        safety_margin_px=float(cfg.safety_margin_px),
        indicator_bbox_px=indicator_bbox,
        indicator_pixels=int(indicator_pixels),
        sample_bbox_px=sample_bbox,
        sample_pixels=int(sample_pixels),
        nearest_indicator_point_px=None,
        nearest_sample_point_px=None,
        confidence=0.0,
    )


def _signed_row_clearance(
    indicator_mask: np.ndarray,
    sample_mask: np.ndarray,
) -> tuple[float | None, tuple[int, int, int, int] | None]:
    """Return red-left minus sample-right on rows containing both objects.

    A zero/negative value means the sample touches or crosses the preview's
    sample-facing edge. Point order: indicator_x, indicator_y, sample_x, sample_y.
    """

    best: tuple[float, tuple[int, int, int, int]] | None = None
    for y in range(indicator_mask.shape[0]):
        indicator_xs = np.flatnonzero(indicator_mask[y] > 0)
        sample_xs = np.flatnonzero(sample_mask[y] > 0)
        if indicator_xs.size == 0 or sample_xs.size == 0:
            continue
        indicator_x = int(indicator_xs.min())
        left_sample = sample_xs[sample_xs <= indicator_x]
        sample_x = int(left_sample.max()) if left_sample.size else int(sample_xs.min())
        clearance = float(indicator_x - sample_x - 1)
        points = (indicator_x, y, sample_x, y)
        if best is None or clearance < best[0]:
            best = (clearance, points)
    return (None, None) if best is None else best


def _replace_assessment(
    assessment: FullInsertCollisionAssessment,
    **updates: Any,
) -> FullInsertCollisionAssessment:
    values = assessment.to_dict()
    values.update(updates)
    return FullInsertCollisionAssessment(**values)


def _artifacts(
    image: np.ndarray,
    indicator_mask: np.ndarray,
    sample_mask: np.ndarray,
    assessment: FullInsertCollisionAssessment,
) -> CollisionAnalysisArtifacts:
    return CollisionAnalysisArtifacts(
        ccd_bgr=image.copy(),
        indicator_mask=indicator_mask.copy(),
        sample_mask=sample_mask.copy(),
        overlay_bgr=_draw_overlay(image, indicator_mask, sample_mask, assessment),
    )


def _draw_overlay(
    image: np.ndarray,
    indicator_mask: np.ndarray,
    sample_mask: np.ndarray,
    assessment: FullInsertCollisionAssessment,
) -> np.ndarray:
    overlay = image.copy()
    sample_contours, _ = cv2.findContours(sample_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    indicator_contours, _ = cv2.findContours(indicator_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, sample_contours, -1, (255, 255, 0), 2)
    cv2.drawContours(overlay, indicator_contours, -1, (0, 0, 255), 2)
    if assessment.nearest_indicator_point_px and assessment.nearest_sample_point_px:
        cv2.line(
            overlay,
            assessment.nearest_indicator_point_px,
            assessment.nearest_sample_point_px,
            (0, 255, 255),
            2,
        )
    color = (0, 180, 0) if assessment.safe_to_move else (0, 0, 255)
    clearance = "n/a" if assessment.clearance_px is None else f"{assessment.clearance_px:.1f}px"
    cv2.rectangle(overlay, (0, 0), (min(overlay.shape[1] - 1, 560), 58), (0, 0, 0), -1)
    cv2.putText(
        overlay,
        f"{assessment.verdict} clearance={clearance} margin={assessment.safety_margin_px:.1f}px",
        (10, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        color,
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        overlay,
        assessment.reason,
        (10, 49),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        color,
        1,
        cv2.LINE_AA,
    )
    return overlay


def _write_image(path: Path, image: np.ndarray) -> None:
    ok, encoded = cv2.imencode(path.suffix or ".png", image)
    if not ok:
        raise OSError(f"Unable to encode image: {path}")
    path.write_bytes(encoded.tobytes())
