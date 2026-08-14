from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path, PureWindowsPath
from typing import Any

import cv2
import numpy as np

from .ocr import OcrProvider, normalize_phase_text


FILE_EXPORT_COMPONENT_NAMES = {
    "file_menu": ("export_ang", "export_hdf5"),
    "ang_dialog": ("export_ang_file_name_input", "export_ang_export_save_button"),
    "hdf5_dialog": ("export_hdf5_confirm",),
    "success_dialog": ("export_ang_or_hdf5_ok",),
}


@dataclass(frozen=True)
class LocatedTextControl:
    text: str
    confidence: float
    center_px: tuple[int, int]
    bbox_px: tuple[int, int, int, int]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ExportMenuOptionAssessment:
    export_format: str
    component_name: str
    verdict: str
    is_selected: bool | None
    reason: str
    recognized_text: str
    text_confidence: float | None
    blue_ratio: float
    white_ratio: float
    bbox_px: tuple[int, int, int, int]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Hdf5SaveLocationReadout:
    save_location: str
    file_name: str
    file_name_without_extension: str
    suffix: str
    path_ocr_confidence: float
    dialog_text: str
    ocr_tokens: tuple[dict[str, Any], ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AngSaveDialogAssessment:
    verdict: str
    is_ang_save_dialog: bool
    reason: str
    recognized_text: str
    ocr_tokens: tuple[dict[str, Any], ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ExportSuccessAssessment:
    export_format: str
    verdict: str
    is_success: bool
    reason: str
    export_path: str | None
    recognized_text: str
    ocr_tokens: tuple[dict[str, Any], ...]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_file_export_profile(
    file_components_path: str | Path,
    ang_components_path: str | Path,
    hdf5_components_path: str | Path,
    success_components_path: str | Path,
) -> dict[str, Any]:
    """Load the four supplied component profiles as one calibrated export profile."""

    import json

    sources = {
        "file_menu": Path(file_components_path),
        "ang_dialog": Path(ang_components_path),
        "hdf5_dialog": Path(hdf5_components_path),
        "success_dialog": Path(success_components_path),
    }
    reference_size: tuple[int, int] | None = None
    groups: dict[str, dict[str, dict[str, Any]]] = {}
    hashes: dict[str, str | None] = {}
    for group_name, source in sources.items():
        payload = json.loads(source.read_text(encoding="utf-8"))
        size = payload.get("image_size") or {}
        current_size = (int(size.get("width_px", 0)), int(size.get("height_px", 0)))
        if min(current_size) <= 0:
            raise ValueError(f"{group_name} profile has no valid image_size")
        if reference_size is None:
            reference_size = current_size
        elif current_size != reference_size:
            raise ValueError(f"Export profiles use different image sizes: {current_size} != {reference_size}")

        expected_names = FILE_EXPORT_COMPONENT_NAMES[group_name]
        if len(payload.get("components", [])) != len(expected_names):
            raise ValueError(f"{group_name} profile must contain exactly {len(expected_names)} components")
        group: dict[str, dict[str, Any]] = {}
        for name in expected_names:
            matches = [row for row in payload.get("components", []) if row.get("name") == name]
            if len(matches) != 1:
                raise ValueError(f"Expected exactly one component named {name!r}; found {len(matches)}")
            row = matches[0]
            frame_bbox = tuple(float(value) for value in row.get("frame_bbox_norm") or ())
            interaction_bbox = tuple(float(value) for value in row.get("interaction_bbox_norm") or ())
            center = tuple(float(value) for value in row.get("center_norm") or ())
            if not _valid_bbox(frame_bbox) or not _valid_bbox(interaction_bbox) or len(center) != 2:
                raise ValueError(f"Component {name!r} has incomplete calibrated coordinates")
            group[name] = {
                "tag": row.get("tag"),
                "frame_bbox_norm": frame_bbox,
                "interaction_bbox_norm": interaction_bbox,
                "center_norm": center,
            }
        groups[group_name] = group
        hashes[group_name] = payload.get("source_sha256")
    assert reference_size is not None
    return {
        "reference_size_px": reference_size,
        "groups": groups,
        "source_sha256": hashes,
        "components_paths": {name: str(path.resolve()) for name, path in sources.items()},
    }


def locate_file_menu(
    screenshot_bgr: np.ndarray,
    profile: dict[str, Any],
    ocr_provider: OcrProvider,
    *,
    allow_scaled_profile: bool = False,
    confidence_min: float = 0.80,
) -> LocatedTextControl:
    """OCR-locate the unlabelled File menu in the xTALView top menu bar."""

    size = _validate_image(screenshot_bgr, profile, allow_scaled_profile)
    search_bbox = _scale_bbox((0.0, 0.026667, 0.1875, 0.06), size)
    tokens = ocr_provider(_crop(screenshot_bgr, search_bbox), 2.0)
    matches = [
        token
        for token in tokens
        if normalize_phase_text(token.text) == "file" and token.confidence >= confidence_min
    ]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one OCR File menu token; found {len(matches)}")
    token = matches[0]
    left, top, _right, _bottom = search_bbox
    token_bbox = (
        left + token.bbox_px[0],
        top + token.bbox_px[1],
        left + token.bbox_px[2],
        top + token.bbox_px[3],
    )
    return LocatedTextControl(
        text=token.text,
        confidence=round(float(token.confidence), 4),
        center_px=(
            int(round((token_bbox[0] + token_bbox[2]) / 2)),
            int(round((token_bbox[1] + token_bbox[3]) / 2)),
        ),
        bbox_px=token_bbox,
    )


def analyze_export_menu_option(
    screenshot_bgr: np.ndarray,
    profile: dict[str, Any],
    export_format: str,
    ocr_provider: OcrProvider,
    *,
    allow_scaled_profile: bool = False,
    blue_ratio_min: float = 0.45,
    white_ratio_min: float = 0.04,
    confidence_min: float = 0.80,
) -> ExportMenuOptionAssessment:
    """Require the requested export item text on the blue hover background."""

    fmt = _normalize_format(export_format)
    component_name = "export_hdf5" if fmt == "hdf5" else "export_ang"
    expected_text = "exportashdf5" if fmt == "hdf5" else "exportasang"
    size = _validate_image(screenshot_bgr, profile, allow_scaled_profile)
    bbox = _component_bbox(profile, "file_menu", component_name, size, "frame_bbox_norm")
    roi = _crop(screenshot_bgr, bbox)
    tokens = ocr_provider(roi, 3.0)
    recognized = " | ".join(token.text for token in tokens)
    normalized_recognized = normalize_phase_text(recognized)
    required_format = "hdf5" if fmt == "hdf5" else "ang"
    text_matches = (
        "export" in normalized_recognized
        and required_format in normalized_recognized
        and all(token.confidence >= confidence_min for token in tokens if token.text.strip())
    )
    # Prefer an exact one-token match, but accept RapidOCR's ordered fragments
    # when their combined semantic words still identify only this export item.
    exact = [token for token in tokens if normalize_phase_text(token.text) == expected_text]
    confidence = (
        max(token.confidence for token in exact)
        if exact
        else min((token.confidence for token in tokens if token.text.strip()), default=None)
    )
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
    if not text_matches:
        verdict, selected, reason = "unknown", None, "export_menu_text_not_recognized"
    elif blue_ratio < blue_ratio_min or white_ratio < white_ratio_min:
        verdict, selected, reason = "not_selected", False, "export_menu_item_not_blue_selected"
    else:
        verdict, selected, reason = "selected", True, "exact_export_text_on_blue_hover_background"
    return ExportMenuOptionAssessment(
        export_format=fmt,
        component_name=component_name,
        verdict=verdict,
        is_selected=selected,
        reason=reason,
        recognized_text=recognized,
        text_confidence=None if confidence is None else round(float(confidence), 4),
        blue_ratio=round(blue_ratio, 6),
        white_ratio=round(white_ratio, 6),
        bbox_px=bbox,
    )


def read_hdf5_save_location(
    screenshot_bgr: np.ndarray,
    profile: dict[str, Any],
    ocr_provider: OcrProvider,
    *,
    allow_scaled_profile: bool = False,
    confidence_min: float = 0.80,
) -> Hdf5SaveLocationReadout:
    """OCR and validate the unlabelled HDF5 Save location absolute path."""

    size = _validate_image(screenshot_bgr, profile, allow_scaled_profile)
    dialog_bbox = _scale_bbox((0.30, 0.354167, 0.70, 0.60), size)
    tokens = ocr_provider(_crop(screenshot_bgr, dialog_bbox), 2.0)
    dialog_text = " | ".join(token.text for token in tokens)
    normalized = normalize_phase_text(dialog_text)
    if "doyoureallywanttoexport" not in normalized or "savelocation" not in normalized:
        raise ValueError("HDF5 export confirmation dialog identity was not recognized")
    path_tokens = [
        token
        for token in tokens
        if token.confidence >= confidence_min
        and re.fullmatch(r"[A-Za-z]:\\.+\.(?:hdf5|h5)", token.text.strip(), flags=re.IGNORECASE)
    ]
    if len(path_tokens) != 1:
        raise ValueError(f"Expected exactly one HDF5 Save location path; found {len(path_tokens)}")
    token = path_tokens[0]
    save_location = token.text.strip()
    path = PureWindowsPath(save_location)
    if not path.is_absolute() or path.suffix.casefold() not in {".hdf5", ".h5"}:
        raise ValueError(f"Invalid HDF5 Save location: {save_location!r}")
    file_name_without_extension = path.stem
    if not file_name_without_extension:
        raise ValueError("HDF5 Save location has no file name")
    return Hdf5SaveLocationReadout(
        save_location=str(path),
        file_name=path.name,
        file_name_without_extension=file_name_without_extension,
        suffix=path.suffix,
        path_ocr_confidence=round(float(token.confidence), 4),
        dialog_text=dialog_text,
        ocr_tokens=tuple(row.to_dict() for row in tokens),
    )


def analyze_ang_save_dialog(
    screenshot_bgr: np.ndarray,
    profile: dict[str, Any],
    ocr_provider: OcrProvider,
    *,
    allow_scaled_profile: bool = False,
) -> AngSaveDialogAssessment:
    size = _validate_image(screenshot_bgr, profile, allow_scaled_profile)
    dialog_bbox = _scale_bbox((0.0, 0.0, 0.50, 0.50), size)
    tokens = ocr_provider(_crop(screenshot_bgr, dialog_bbox), 1.5)
    text = " | ".join(token.text for token in tokens)
    normalized = normalize_phase_text(text)
    checks = (
        "exportingtheprojecttoangfile" in normalized,
        "filename" in normalized,
        "angfiles" in normalized,
        "save" in normalized,
    )
    valid = all(checks)
    return AngSaveDialogAssessment(
        verdict="ang_save_dialog" if valid else "unknown",
        is_ang_save_dialog=valid,
        reason="ang_dialog_title_type_and_controls_recognized" if valid else "ang_dialog_identity_incomplete",
        recognized_text=text,
        ocr_tokens=tuple(row.to_dict() for row in tokens),
    )


def read_ang_file_name_input(
    screenshot_bgr: np.ndarray,
    profile: dict[str, Any],
    ocr_provider: OcrProvider,
    *,
    allow_scaled_profile: bool = False,
) -> str:
    size = _validate_image(screenshot_bgr, profile, allow_scaled_profile)
    bbox = _component_bbox(
        profile,
        "ang_dialog",
        "export_ang_file_name_input",
        size,
        "frame_bbox_norm",
    )
    tokens = ocr_provider(_crop(screenshot_bgr, bbox), 3.0)
    if not tokens:
        raise ValueError("ANG file name input is empty or unreadable")
    ordered = sorted(tokens, key=lambda token: (token.bbox_px[1], token.bbox_px[0]))
    return "".join(token.text.strip() for token in ordered if token.text.strip())


def analyze_export_success_dialog(
    screenshot_bgr: np.ndarray,
    profile: dict[str, Any],
    export_format: str,
    ocr_provider: OcrProvider,
    *,
    allow_scaled_profile: bool = False,
) -> ExportSuccessAssessment:
    fmt = _normalize_format(export_format)
    suffix = ".hdf5" if fmt == "hdf5" else ".ang"
    size = _validate_image(screenshot_bgr, profile, allow_scaled_profile)
    dialog_bbox = _scale_bbox((0.40, 0.429167, 0.61, 0.575), size)
    tokens = ocr_provider(_crop(screenshot_bgr, dialog_bbox), 2.0)
    text = " ".join(token.text.strip() for token in tokens if token.text.strip())
    normalized = normalize_phase_text(text)
    success_text = "successfullyexportedto" in normalized
    path_matches = re.findall(
        rf"[A-Za-z]:\\.+?{re.escape(suffix)}",
        text,
        flags=re.IGNORECASE,
    )
    export_path: str | None = None
    if len(path_matches) == 1:
        candidate = path_matches[0].strip(" '\"")
        path = PureWindowsPath(candidate)
        if path.is_absolute() and path.suffix.casefold() == suffix:
            export_path = str(path)
    expected_suffix_seen = suffix.lstrip(".") in normalized
    ok_seen = any(normalize_phase_text(token.text) == "ok" for token in tokens)
    success = success_text and expected_suffix_seen and ok_seen
    return ExportSuccessAssessment(
        export_format=fmt,
        verdict="success" if success else "unknown",
        is_success=success,
        reason=(
            "success_message_expected_suffix_and_ok_recognized"
            if success
            else "export_success_evidence_incomplete"
        ),
        export_path=export_path,
        recognized_text=text,
        ocr_tokens=tuple(row.to_dict() for row in tokens),
    )


def validate_export_base_name(value: str) -> str:
    """Validate a file name without the final ANG extension or any path portion."""

    name = str(value).strip()
    if not name:
        raise ValueError("ANG base file name cannot be blank")
    if any(character in name for character in '<>:"/\\|?*'):
        raise ValueError("ANG base file name contains a path or invalid Windows character")
    if name.endswith((" ", ".")):
        raise ValueError("ANG base file name cannot end with a space or period")
    if name.casefold().endswith(".ang"):
        raise ValueError("ANG base file name must not include the .ang extension")
    reserved = {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(1, 10)), *(f"lpt{i}" for i in range(1, 10))}
    if name.split(".", 1)[0].casefold() in reserved:
        raise ValueError("ANG base file name is a reserved Windows device name")
    return name


def _normalize_format(value: str) -> str:
    fmt = str(value).strip().casefold().lstrip(".")
    if fmt not in {"ang", "hdf5"}:
        raise ValueError("export_format must be 'ang' or 'hdf5'")
    return fmt


def _validate_image(image: np.ndarray, profile: dict[str, Any], allow_scaled: bool) -> tuple[int, int]:
    if not isinstance(image, np.ndarray) or image.ndim != 3 or image.size == 0 or image.shape[2] != 3:
        raise ValueError("screenshot_bgr must be a non-empty three-channel BGR image")
    size = (int(image.shape[1]), int(image.shape[0]))
    reference = tuple(int(value) for value in profile.get("reference_size_px") or ())
    if len(reference) != 2 or min(reference) <= 0:
        raise ValueError("File export profile has no valid reference_size_px")
    if size != reference and not allow_scaled:
        raise ValueError(f"Screenshot size {size} does not match calibrated profile {reference}")
    return size


def _component_bbox(
    profile: dict[str, Any],
    group: str,
    name: str,
    size: tuple[int, int],
    key: str,
) -> tuple[int, int, int, int]:
    component = dict((((profile.get("groups") or {}).get(group) or {}).get(name) or {}))
    bbox = tuple(float(value) for value in component.get(key) or ())
    if not _valid_bbox(bbox):
        raise ValueError(f"Component {name!r} has no valid {key}")
    return _scale_bbox(bbox, size)


def _scale_bbox(bbox: tuple[float, ...], size: tuple[int, int]) -> tuple[int, int, int, int]:
    if not _valid_bbox(bbox):
        raise ValueError(f"Invalid normalized bbox: {bbox!r}")
    width, height = size
    scaled = (
        int(round(bbox[0] * width)),
        int(round(bbox[1] * height)),
        int(round(bbox[2] * width)),
        int(round(bbox[3] * height)),
    )
    if not (0 <= scaled[0] < scaled[2] <= width and 0 <= scaled[1] < scaled[3] <= height):
        raise ValueError(f"Scaled bbox {scaled!r} is outside screenshot {size!r}")
    return scaled


def _crop(image: np.ndarray, bbox: tuple[int, int, int, int]) -> np.ndarray:
    left, top, right, bottom = bbox
    roi = image[top:bottom, left:right]
    if roi.size == 0:
        raise ValueError(f"BBox {bbox!r} produced an empty ROI")
    return roi


def _valid_bbox(value: tuple[float, ...]) -> bool:
    return len(value) == 4 and 0 <= value[0] < value[2] <= 1 and 0 <= value[1] < value[3] <= 1


__all__ = [
    "AngSaveDialogAssessment",
    "ExportMenuOptionAssessment",
    "ExportSuccessAssessment",
    "FILE_EXPORT_COMPONENT_NAMES",
    "Hdf5SaveLocationReadout",
    "LocatedTextControl",
    "analyze_ang_save_dialog",
    "analyze_export_menu_option",
    "analyze_export_success_dialog",
    "load_file_export_profile",
    "locate_file_menu",
    "read_ang_file_name_input",
    "read_hdf5_save_location",
    "validate_export_base_name",
]
