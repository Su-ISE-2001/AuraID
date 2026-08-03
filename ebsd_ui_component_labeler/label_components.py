from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import cv2
import numpy as np


@dataclass(frozen=True)
class DetectionConfig:
    """Parameters for detecting user-drawn red rectangular frames."""

    line_thickness: int = 3
    min_width: int = 12
    min_height: int = 12
    red_min: int = 160
    saturation_min: int = 100
    value_min: int = 100
    red_dominance: int = 50
    close_kernel: int = 3
    min_side_coverage: float = 0.72
    min_rectangularity: float = 0.85

    def validate(self) -> None:
        if self.line_thickness < 1:
            raise ValueError("line_thickness must be at least 1")
        if self.min_width < 2 * self.line_thickness + 1:
            raise ValueError("min_width is too small for the configured line thickness")
        if self.min_height < 2 * self.line_thickness + 1:
            raise ValueError("min_height is too small for the configured line thickness")
        if self.close_kernel < 1 or self.close_kernel % 2 == 0:
            raise ValueError("close_kernel must be a positive odd number")
        for name, value in (
            ("red_min", self.red_min),
            ("saturation_min", self.saturation_min),
            ("value_min", self.value_min),
            ("red_dominance", self.red_dominance),
        ):
            if not 0 <= value <= 255:
                raise ValueError(f"{name} must be between 0 and 255")
        for name, value in (
            ("min_side_coverage", self.min_side_coverage),
            ("min_rectangularity", self.min_rectangularity),
        ):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1")


@dataclass(frozen=True)
class DetectedFrame:
    """A frame bounding box using right/bottom-exclusive pixel coordinates."""

    left: int
    top: int
    right: int
    bottom: int
    interaction_left: int
    interaction_top: int
    interaction_right: int
    interaction_bottom: int
    component_area: int
    side_coverage: float
    border_area_ratio: float
    interior_ratio: float
    interior_span: float
    rectangularity: float

    @property
    def width(self) -> int:
        return self.right - self.left

    @property
    def height(self) -> int:
        return self.bottom - self.top

    @property
    def center_x(self) -> float:
        return (self.left + self.right) / 2.0

    @property
    def center_y(self) -> float:
        return (self.top + self.bottom) / 2.0

    def interaction_bbox(self) -> tuple[int, int, int, int]:
        return (
            self.interaction_left,
            self.interaction_top,
            self.interaction_right,
            self.interaction_bottom,
        )


def read_image(path: str | Path) -> np.ndarray:
    """Read an image while supporting Unicode paths on Windows."""

    image_path = Path(path)
    if not image_path.is_file():
        raise FileNotFoundError(f"Screenshot not found: {image_path}")
    encoded = np.fromfile(str(image_path), dtype=np.uint8)
    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Unsupported or damaged image: {image_path}")
    return image


def write_image(path: str | Path, image: np.ndarray) -> Path:
    """Write an image while supporting Unicode paths on Windows."""

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = output_path.suffix.lower() or ".png"
    ok, encoded = cv2.imencode(suffix, image)
    if not ok:
        raise ValueError(f"OpenCV cannot encode image format: {suffix}")
    encoded.tofile(str(output_path))
    return output_path


def build_red_mask(image: np.ndarray, config: DetectionConfig) -> np.ndarray:
    """Build a binary mask for saturated red pixels."""

    config.validate()
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected a BGR image with three channels")

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    lower_red = cv2.inRange(
        hsv,
        np.array([0, config.saturation_min, config.value_min], dtype=np.uint8),
        np.array([12, 255, 255], dtype=np.uint8),
    )
    upper_red = cv2.inRange(
        hsv,
        np.array([168, config.saturation_min, config.value_min], dtype=np.uint8),
        np.array([179, 255, 255], dtype=np.uint8),
    )
    hsv_mask = cv2.bitwise_or(lower_red, upper_red)

    blue = image[:, :, 0].astype(np.int16)
    green = image[:, :, 1].astype(np.int16)
    red = image[:, :, 2].astype(np.int16)
    dominant_red = (
        (red >= config.red_min)
        & ((red - green) >= config.red_dominance)
        & ((red - blue) >= config.red_dominance)
    )
    mask = cv2.bitwise_and(hsv_mask, (dominant_red.astype(np.uint8) * 255))

    if config.close_kernel > 1:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (config.close_kernel, config.close_kernel),
        )
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    return mask


def _line_coverage(component: np.ndarray, band: int) -> tuple[float, tuple[float, ...]]:
    height, width = component.shape
    band_y = min(band, height)
    band_x = min(band, width)

    top = float(np.mean(np.any(component[:band_y, :], axis=0)))
    bottom = float(np.mean(np.any(component[height - band_y :, :], axis=0)))
    left = float(np.mean(np.any(component[:, :band_x], axis=1)))
    right = float(np.mean(np.any(component[:, width - band_x :], axis=1)))
    sides = (top, bottom, left, right)
    return min(sides), sides


def _interior_metrics(component: np.ndarray, band: int) -> tuple[float, float]:
    height, width = component.shape
    if height <= 2 * band or width <= 2 * band:
        return 0.0, 0.0
    if band > 0:
        interior = component[band : height - band, band : width - band]
    else:
        interior = component
    ratio = float(np.mean(interior))
    vertical_span = float(np.mean(np.any(interior, axis=1)))
    horizontal_span = float(np.mean(np.any(interior, axis=0)))
    return ratio, max(vertical_span, horizontal_span)


def _contour_depth(hierarchy: np.ndarray, contour_index: int) -> int:
    depth = 0
    parent = int(hierarchy[0, contour_index, 3])
    while parent != -1:
        depth += 1
        parent = int(hierarchy[0, parent, 3])
    return depth


def detect_red_frames(
    image: np.ndarray,
    config: DetectionConfig | None = None,
) -> tuple[list[DetectedFrame], np.ndarray]:
    """Detect closed red frames, including frames that share borders."""

    config = config or DetectionConfig()
    mask = build_red_mask(image, config)
    contours, hierarchy = cv2.findContours(
        mask,
        cv2.RETR_TREE,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    frames: list[DetectedFrame] = []
    if hierarchy is None:
        return frames, mask

    image_height, image_width = mask.shape
    border_extension = max(0, config.line_thickness - 1)

    for contour_index, contour in enumerate(contours):
        # In OpenCV's contour tree, odd depths are holes in the red foreground.
        # Every closed rectangular frame contributes one such interior region,
        # even when multiple frames touch or share a border.
        if _contour_depth(hierarchy, contour_index) % 2 != 1:
            continue

        x, y, width, height = cv2.boundingRect(contour)
        if width <= 2 or height <= 2:
            continue

        contour_area = float(cv2.contourArea(contour))
        rectangularity = contour_area / max(1, width * height)
        if rectangularity < config.min_rectangularity:
            continue

        frame_left = max(0, x - border_extension)
        frame_top = max(0, y - border_extension)
        frame_right = min(image_width, x + width + border_extension)
        frame_bottom = min(image_height, y + height + border_extension)
        if (
            frame_right - frame_left < config.min_width
            or frame_bottom - frame_top < config.min_height
        ):
            continue

        contour_region = mask[y : y + height, x : x + width] > 0
        side_band = max(1, min(config.line_thickness, width, height))
        min_coverage, _ = _line_coverage(contour_region, side_band)
        if min_coverage < config.min_side_coverage:
            continue

        # boundingRect(contour) includes the one-pixel contour boundary.
        # Shrinking it by one pixel yields the red-free interaction region.
        interaction_left = x + 1
        interaction_top = y + 1
        interaction_right = x + width - 1
        interaction_bottom = y + height - 1
        if (
            interaction_right <= interaction_left
            or interaction_bottom <= interaction_top
        ):
            continue

        interaction_mask = (
            mask[
                interaction_top:interaction_bottom,
                interaction_left:interaction_right,
            ]
            > 0
        )
        interior_ratio, interior_span = _interior_metrics(
            interaction_mask,
            band=0,
        )

        frame_region = mask[
            frame_top:frame_bottom,
            frame_left:frame_right,
        ]
        expected_border_area = (
            (frame_right - frame_left) * (frame_bottom - frame_top)
            - (interaction_right - interaction_left)
            * (interaction_bottom - interaction_top)
        )
        border_area_ratio = float(np.count_nonzero(frame_region)) / max(
            1,
            expected_border_area,
        )

        frames.append(
            DetectedFrame(
                left=frame_left,
                top=frame_top,
                right=frame_right,
                bottom=frame_bottom,
                interaction_left=interaction_left,
                interaction_top=interaction_top,
                interaction_right=interaction_right,
                interaction_bottom=interaction_bottom,
                component_area=int(round(contour_area)),
                side_coverage=min_coverage,
                border_area_ratio=border_area_ratio,
                interior_ratio=interior_ratio,
                interior_span=interior_span,
                rectangularity=rectangularity,
            )
        )

    return sort_in_reading_order(frames), mask


def sort_in_reading_order(frames: Iterable[DetectedFrame]) -> list[DetectedFrame]:
    """Sort frames by visual rows, then from left to right."""

    rows: list[list[DetectedFrame]] = []
    for frame in sorted(frames, key=lambda item: (item.top, item.left)):
        matching_row: list[DetectedFrame] | None = None
        best_distance = float("inf")
        for row in rows:
            row_top = float(np.median([member.top for member in row]))
            row_height = float(np.median([member.height for member in row]))
            tolerance = max(4.0, 0.25 * min(frame.height, row_height))
            distance = abs(frame.top - row_top)
            if distance <= tolerance and distance < best_distance:
                matching_row = row
                best_distance = distance
        if matching_row is None:
            rows.append([frame])
        else:
            matching_row.append(frame)

    rows.sort(key=lambda row: float(np.median([item.top for item in row])))
    ordered: list[DetectedFrame] = []
    for row in rows:
        ordered.extend(sorted(row, key=lambda item: (item.left, item.top)))
    return ordered


def load_tags(path: str | Path) -> list[str]:
    """Load one component tag per line; blank lines and comments are ignored."""

    tag_path = Path(path)
    if not tag_path.is_file():
        raise FileNotFoundError(f"Tags file not found: {tag_path}")
    tags = [
        line.strip()
        for line in tag_path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if len(tags) != len(set(tags)):
        raise ValueError("Tags must be unique")
    return tags


def load_component_names(path: str | Path) -> dict[str, str | None]:
    """Load an optional tag-to-display-name mapping from a UTF-8 JSON file."""

    names_path = Path(path)
    if not names_path.is_file():
        raise FileNotFoundError(f"Component names file not found: {names_path}")
    try:
        raw_names = json.loads(names_path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Invalid component names JSON in {names_path}: {exc.msg}"
        ) from exc
    if not isinstance(raw_names, dict):
        raise ValueError("Component names JSON must be an object keyed by tag")

    names: dict[str, str | None] = {}
    for raw_tag, raw_name in raw_names.items():
        if not isinstance(raw_tag, str) or not raw_tag.strip():
            raise ValueError("Component name keys must be non-empty strings")
        tag = raw_tag.strip()
        if tag in names:
            raise ValueError(f"Duplicate component name key: {tag}")
        if raw_name is None:
            names[tag] = None
            continue
        if not isinstance(raw_name, str) or not raw_name.strip():
            raise ValueError(
                f"Component name for {tag} must be a non-empty string or null"
            )
        names[tag] = raw_name.strip()
    return names


def make_tags(
    count: int,
    provided_tags: Sequence[str] | None = None,
    prefix: str = "ui",
) -> list[str]:
    if provided_tags is not None:
        if len(provided_tags) != count:
            raise ValueError(
                f"Detected {count} components, but received "
                f"{len(provided_tags)} custom tags"
            )
        tags = [str(tag).strip() for tag in provided_tags]
        if any(not tag for tag in tags):
            raise ValueError("Tags cannot be empty")
        if len(tags) != len(set(tags)):
            raise ValueError("Tags must be unique")
        return tags
    clean_prefix = prefix.strip()
    if not clean_prefix:
        raise ValueError("tag prefix cannot be empty")
    width = max(3, len(str(max(1, count))))
    return [f"{clean_prefix}_{index:0{width}d}" for index in range(1, count + 1)]


def normalize_component_names(
    tags: Sequence[str],
    provided_names: Mapping[str, str | None] | None = None,
) -> dict[str, str | None]:
    """Return one optional display name per tag and reject stale tag keys."""

    names = dict(provided_names or {})
    unknown_tags = sorted(set(names) - set(tags))
    if unknown_tags:
        raise ValueError(
            "Component names contain unknown tags: " + ", ".join(unknown_tags)
        )

    normalized: dict[str, str | None] = {}
    for tag in tags:
        name = names.get(tag)
        if name is not None:
            if not isinstance(name, str) or not name.strip():
                raise ValueError(
                    f"Component name for {tag} must be a non-empty string or null"
                )
            name = name.strip()
        normalized[tag] = name
    return normalized


def _normalize_box(
    box: tuple[int, int, int, int],
    image_width: int,
    image_height: int,
) -> list[float]:
    left, top, right, bottom = box
    return [
        round(left / image_width, 6),
        round(top / image_height, 6),
        round(right / image_width, 6),
        round(bottom / image_height, 6),
    ]


def build_result(
    image_path: str | Path,
    image: np.ndarray,
    frames: Sequence[DetectedFrame],
    tags: Sequence[str],
    line_thickness: int,
    component_names: Mapping[str, str | None] | None = None,
) -> dict:
    if len(frames) != len(tags):
        raise ValueError("The number of frames and tags must match")

    height, width = image.shape[:2]
    components = []
    controls: dict[str, list[float]] = {}
    names = normalize_component_names(tags, component_names)

    for frame, tag in zip(frames, tags):
        frame_box = (frame.left, frame.top, frame.right, frame.bottom)
        interaction_box = frame.interaction_bbox()
        frame_norm = _normalize_box(frame_box, width, height)
        interaction_norm = _normalize_box(interaction_box, width, height)
        center_px = [
            round((interaction_box[0] + interaction_box[2]) / 2.0, 2),
            round((interaction_box[1] + interaction_box[3]) / 2.0, 2),
        ]
        center_norm = [
            round(center_px[0] / width, 6),
            round(center_px[1] / height, 6),
        ]

        components.append(
            {
                "tag": tag,
                "name": names[tag],
                "frame_bbox_px": list(frame_box),
                "frame_bbox_norm": frame_norm,
                "interaction_bbox_px": list(interaction_box),
                "interaction_bbox_norm": interaction_norm,
                "center_px": center_px,
                "center_norm": center_norm,
                "width_px": interaction_box[2] - interaction_box[0],
                "height_px": interaction_box[3] - interaction_box[1],
                "detection": {
                    "side_coverage": round(frame.side_coverage, 6),
                    "border_area_ratio": round(frame.border_area_ratio, 6),
                    "interior_ratio": round(frame.interior_ratio, 6),
                    "interior_span": round(frame.interior_span, 6),
                    "rectangularity": round(frame.rectangularity, 6),
                    "method": "enclosed_red_frame",
                },
            }
        )
        controls[tag] = interaction_norm

    source = Path(image_path).resolve()
    source_digest = hashlib.sha256(source.read_bytes()).hexdigest()
    return {
        "schema_version": "1.1",
        "source_image": str(source),
        "source_sha256": source_digest,
        "image_size": {"width_px": width, "height_px": height},
        "coordinate_convention": {
            "origin": "top_left",
            "pixel_bbox": "[left, top, right, bottom], right/bottom exclusive",
            "normalized_bbox": "pixel coordinates divided by image width/height",
            "tag_order": "top-to-bottom rows, then left-to-right",
        },
        "line_thickness_px": line_thickness,
        "component_count": len(components),
        "components": components,
        "controls": controls,
    }


def render_preview(
    image: np.ndarray,
    frames: Sequence[DetectedFrame],
    tags: Sequence[str],
) -> np.ndarray:
    preview = image.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX

    for frame, tag in zip(frames, tags):
        cv2.rectangle(
            preview,
            (frame.left, frame.top),
            (frame.right - 1, frame.bottom - 1),
            (0, 255, 0),
            2,
        )
        text_thickness = 1
        text_scale = 0.55
        (natural_width, _), _ = cv2.getTextSize(
            tag,
            font,
            text_scale,
            text_thickness,
        )
        available_width = max(22, frame.width - 4)
        if natural_width > available_width:
            text_scale = max(
                0.28,
                text_scale * available_width / natural_width,
            )
        (text_width, text_height), baseline = cv2.getTextSize(
            tag,
            font,
            text_scale,
            text_thickness,
        )
        label_top = frame.top - text_height - baseline - 6
        if label_top < 0:
            label_top = frame.top + 3
            preferred_left = int(frame.center_x - (text_width + 4) / 2)
        else:
            preferred_left = frame.left
        label_left = max(
            0,
            min(preferred_left, preview.shape[1] - text_width - 4),
        )
        label_bottom = min(
            preview.shape[0],
            label_top + text_height + baseline + 4,
        )
        cv2.rectangle(
            preview,
            (label_left, label_top),
            (label_left + text_width + 4, label_bottom),
            (0, 0, 0),
            -1,
        )
        cv2.putText(
            preview,
            tag,
            (label_left + 2, label_top + text_height + 1),
            font,
            text_scale,
            (0, 255, 255),
            text_thickness,
            cv2.LINE_AA,
        )
    return preview


def process_screenshot(
    image_path: str | Path,
    output_dir: str | Path,
    config: DetectionConfig | None = None,
    provided_tags: Sequence[str] | None = None,
    tag_prefix: str = "ui",
    component_names: Mapping[str, str | None] | None = None,
) -> tuple[dict, dict[str, Path]]:
    config = config or DetectionConfig()
    image_path = Path(image_path)
    image = read_image(image_path)
    frames, mask = detect_red_frames(image, config)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    stem = image_path.stem
    mask_path = destination / f"{stem}_red_mask.png"
    if not frames:
        write_image(mask_path, mask)
        raise ValueError(
            "No valid red frames were detected. Use closed, axis-aligned, "
            f"{config.line_thickness}px red rectangles and prefer a PNG image. "
            f"Diagnostic mask: {mask_path.resolve()}"
        )

    tags = make_tags(len(frames), provided_tags, tag_prefix)
    result = build_result(
        image_path=image_path,
        image=image,
        frames=frames,
        tags=tags,
        line_thickness=config.line_thickness,
        component_names=component_names,
    )

    result_path = destination / f"{stem}_components.json"
    controls_path = destination / f"{stem}_controls.json"
    preview_path = destination / f"{stem}_annotated.png"

    result_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    controls_path.write_text(
        json.dumps({"controls": result["controls"]}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_image(preview_path, render_preview(image, frames, tags))
    write_image(mask_path, mask)

    return result, {
        "result": result_path,
        "controls": controls_path,
        "preview": preview_path,
        "mask": mask_path,
    }


def build_parser() -> argparse.ArgumentParser:
    project_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description=(
            "Detect 3px red UI selection frames, assign tags, and export "
            "pixel/normalized coordinates."
        )
    )
    parser.add_argument("image", type=Path, help="Screenshot containing red frames")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_dir / "output",
        help="Output directory (default: this project's output directory)",
    )
    parser.add_argument(
        "--tags-file",
        type=Path,
        help="Optional UTF-8 text file with one tag per detected component",
    )
    parser.add_argument(
        "--tag-prefix",
        default="ui",
        help="Prefix for automatic tags (default: ui)",
    )
    parser.add_argument(
        "--names-file",
        type=Path,
        help=(
            "Optional UTF-8 JSON object mapping tags to display names; "
            "use null for components that are not named yet"
        ),
    )
    parser.add_argument(
        "--line-thickness",
        type=int,
        default=3,
        help="Expected red frame thickness in pixels (default: 3)",
    )
    parser.add_argument("--min-width", type=int, default=12)
    parser.add_argument("--min-height", type=int, default=12)
    parser.add_argument(
        "--red-min",
        type=int,
        default=160,
        help="Minimum red channel value (default: 160)",
    )
    parser.add_argument(
        "--red-dominance",
        type=int,
        default=50,
        help="Minimum R-G and R-B difference (default: 50)",
    )
    parser.add_argument(
        "--min-side-coverage",
        type=float,
        default=0.72,
        help="Minimum continuity for every rectangle side (default: 0.72)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        tags = load_tags(args.tags_file) if args.tags_file else None
        component_names = (
            load_component_names(args.names_file) if args.names_file else None
        )
        config = DetectionConfig(
            line_thickness=args.line_thickness,
            min_width=args.min_width,
            min_height=args.min_height,
            red_min=args.red_min,
            red_dominance=args.red_dominance,
            min_side_coverage=args.min_side_coverage,
        )
        result, paths = process_screenshot(
            image_path=args.image,
            output_dir=args.output_dir,
            config=config,
            provided_tags=tags,
            tag_prefix=args.tag_prefix,
            component_names=component_names,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    print(
        json.dumps(
            {
                "status": "success",
                "component_count": result["component_count"],
                "outputs": {name: str(path.resolve()) for name, path in paths.items()},
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
