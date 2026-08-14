from __future__ import annotations

import re
import time
from pathlib import Path, PureWindowsPath
from typing import Any, Callable

import numpy as np

from ..observations import (
    OcrProvider,
    RapidOcrReader,
    analyze_ang_save_dialog,
    analyze_export_menu_option,
    analyze_export_success_dialog,
    analyze_xtalview_stage,
    load_file_export_profile,
    load_xtalview_stage_profile,
    locate_file_menu,
    read_ang_file_name_input,
    read_hdf5_save_location,
    validate_export_base_name,
)
from ..profiles import profile_path
from ..registry import ToolRegistry

from .runtime import DEFAULT_XTALVIEW_STAGE_COMPONENTS


DEFAULT_XTALVIEW_FILE_EXPORT_COMPONENTS = profile_path(
    "EBSD_interface_MapAcquisition_File_components.json"
)
DEFAULT_XTALVIEW_ANG_EXPORT_COMPONENTS = profile_path(
    "EBSD_interface_MapAcquisition_File_ANG_components.json"
)
DEFAULT_XTALVIEW_HDF5_EXPORT_COMPONENTS = profile_path(
    "EBSD_interface_MapAcquisition_File_HDF5_components.json"
)
DEFAULT_XTALVIEW_EXPORT_SUCCESS_COMPONENTS = profile_path(
    "EBSD_interface_MapAcquisition_File_Save_OK_components.json"
)

SELECT_EXPORT_HDF5_TOOL_NAME = "xtal_select_export_hdf5"
READ_HDF5_SAVE_LOCATION_AND_CONFIRM_TOOL_NAME = (
    "xtal_read_hdf5_save_location_and_confirm"
)
ACKNOWLEDGE_EXPORT_SUCCESS_TOOL_NAME = "xtal_acknowledge_export_success"
SELECT_EXPORT_ANG_TOOL_NAME = "xtal_select_export_ang"
SAVE_ANG_USING_HDF5_FILENAME_TOOL_NAME = "xtal_save_ang_using_hdf5_filename"

ScreenshotProvider = Callable[[], np.ndarray]
PointProvider = Callable[[int, int], None]
TextProvider = Callable[[str], None]
PasteProvider = Callable[[int, int, str], None]
WaitProvider = Callable[[float], None]


def select_export_hdf5(**kwargs) -> dict[str, Any]:
    return _select_file_export("hdf5", SELECT_EXPORT_HDF5_TOOL_NAME, **kwargs)


def select_export_ang(**kwargs) -> dict[str, Any]:
    return _select_file_export("ang", SELECT_EXPORT_ANG_TOOL_NAME, **kwargs)


def read_hdf5_save_location_and_confirm(
    *,
    screenshot_provider: ScreenshotProvider,
    copy_provider: TextProvider | None = None,
    click_provider: PointProvider | None = None,
    ocr_provider: OcrProvider | None = None,
    stage_components_path: str | Path = DEFAULT_XTALVIEW_STAGE_COMPONENTS,
    file_components_path: str | Path = DEFAULT_XTALVIEW_FILE_EXPORT_COMPONENTS,
    ang_components_path: str | Path = DEFAULT_XTALVIEW_ANG_EXPORT_COMPONENTS,
    hdf5_components_path: str | Path = DEFAULT_XTALVIEW_HDF5_EXPORT_COMPONENTS,
    success_components_path: str | Path = DEFAULT_XTALVIEW_EXPORT_SUCCESS_COMPONENTS,
    execute: bool = True,
    allow_scaled_profile: bool = False,
) -> dict[str, Any]:
    """OCR/copy HDF5 Save location, then click its Confirm button once."""

    image = screenshot_provider()
    stage = _read_map_inspection_stage(image, stage_components_path, allow_scaled_profile)
    profile = _load_profile(
        file_components_path,
        ang_components_path,
        hdf5_components_path,
        success_components_path,
    )
    target = _component_point(profile, "hdf5_dialog", "export_hdf5_confirm", _image_size(image))
    result: dict[str, Any] = {
        "function": READ_HDF5_SAVE_LOCATION_AND_CONFIRM_TOOL_NAME,
        "status": "dry_run",
        "action": "read_hdf5_save_location_copy_and_confirm",
        "target_center_px": target,
        "copied": False,
        "clicked": False,
        "read_only": not execute,
        "precondition": stage.to_dict(),
    }
    if stage.is_current_stage is not True:
        result.update(status="blocked", reason="map_inspection_is_not_current")
        return result
    try:
        readout = read_hdf5_save_location(
            image,
            profile,
            ocr_provider or RapidOcrReader(),
            allow_scaled_profile=allow_scaled_profile,
        )
    except (RuntimeError, ValueError) as exc:
        result.update(
            status="blocked",
            reason="hdf5_save_location_ocr_failed",
            error=f"{type(exc).__name__}: {exc}",
        )
        return result
    result.update(readout.to_dict())
    if not execute:
        result["reason"] = "execute_not_requested_save_location_verified"
        return result
    if copy_provider is None or click_provider is None:
        raise ValueError("copy_provider and click_provider are required when execute=True")
    copy_provider(readout.save_location)
    result["copied"] = True
    click_provider(*target)
    result.update(
        status="success",
        reason="save_location_ocr_verified_copied_and_confirm_clicked",
        clicked=True,
        read_only=False,
    )
    return result


def save_ang_using_hdf5_filename(
    hdf5_save_location: str,
    *,
    screenshot_provider: ScreenshotProvider,
    paste_provider: PasteProvider | None = None,
    click_provider: PointProvider | None = None,
    ocr_provider: OcrProvider | None = None,
    wait_provider: WaitProvider = time.sleep,
    file_components_path: str | Path = DEFAULT_XTALVIEW_FILE_EXPORT_COMPONENTS,
    ang_components_path: str | Path = DEFAULT_XTALVIEW_ANG_EXPORT_COMPONENTS,
    hdf5_components_path: str | Path = DEFAULT_XTALVIEW_HDF5_EXPORT_COMPONENTS,
    success_components_path: str | Path = DEFAULT_XTALVIEW_EXPORT_SUCCESS_COMPONENTS,
    execute: bool = True,
    paste_settle_s: float = 0.5,
    allow_scaled_profile: bool = False,
) -> dict[str, Any]:
    """Paste the HDF5 file name without its last suffix into the ANG dialog."""

    if paste_settle_s < 0:
        raise ValueError("paste_settle_s cannot be negative")
    source_path = PureWindowsPath(str(hdf5_save_location).strip())
    if not source_path.is_absolute() or source_path.suffix.casefold() not in {".hdf5", ".h5"}:
        raise ValueError("hdf5_save_location must be an absolute .hdf5/.h5 Windows path")
    base_name = validate_export_base_name(source_path.stem)

    image = screenshot_provider()
    profile = _load_profile(
        file_components_path,
        ang_components_path,
        hdf5_components_path,
        success_components_path,
    )
    size = _image_size(image)
    input_point = _component_point(profile, "ang_dialog", "export_ang_file_name_input", size)
    save_point = _component_point(profile, "ang_dialog", "export_ang_export_save_button", size)
    reader = ocr_provider or RapidOcrReader()
    dialog = analyze_ang_save_dialog(
        image, profile, reader, allow_scaled_profile=allow_scaled_profile
    )
    result: dict[str, Any] = {
        "function": SAVE_ANG_USING_HDF5_FILENAME_TOOL_NAME,
        "status": "dry_run",
        "action": "paste_hdf5_base_name_and_save_ang",
        "hdf5_save_location": str(source_path),
        "file_name_without_extension": base_name,
        "ang_output_file_name": f"{base_name}.ang",
        "input_center_px": input_point,
        "save_center_px": save_point,
        "pasted": False,
        "clicked": False,
        "read_only": not execute,
        "dialog_observation": dialog.to_dict(),
    }
    if not dialog.is_ang_save_dialog:
        result.update(status="blocked", reason="ang_save_dialog_not_verified")
        return result
    if not execute:
        result["reason"] = "execute_not_requested_ang_name_planned"
        return result
    if paste_provider is None or click_provider is None:
        raise ValueError("paste_provider and click_provider are required when execute=True")

    paste_provider(*input_point, base_name)
    result["pasted"] = True
    result["read_only"] = False
    wait_provider(paste_settle_s)
    after_image = screenshot_provider()
    after_dialog = analyze_ang_save_dialog(
        after_image, profile, reader, allow_scaled_profile=allow_scaled_profile
    )
    result["post_paste_dialog_observation"] = after_dialog.to_dict()
    try:
        recognized_name = read_ang_file_name_input(
            after_image,
            profile,
            reader,
            allow_scaled_profile=allow_scaled_profile,
        )
    except (RuntimeError, ValueError) as exc:
        result.update(
            status="blocked",
            reason="ang_file_name_ocr_failed_after_paste",
            error=f"{type(exc).__name__}: {exc}",
        )
        return result
    result["recognized_file_name"] = recognized_name
    if not after_dialog.is_ang_save_dialog or _compact(recognized_name) != _compact(base_name):
        result.update(status="blocked", reason="ang_file_name_does_not_match_hdf5_base_name")
        return result
    click_provider(*save_point)
    result.update(
        status="success",
        reason="hdf5_base_name_verified_and_ang_save_clicked",
        clicked=True,
    )
    return result


def acknowledge_export_success(
    export_format: str,
    *,
    screenshot_provider: ScreenshotProvider,
    click_provider: PointProvider | None = None,
    ocr_provider: OcrProvider | None = None,
    wait_provider: WaitProvider = time.sleep,
    stage_components_path: str | Path = DEFAULT_XTALVIEW_STAGE_COMPONENTS,
    file_components_path: str | Path = DEFAULT_XTALVIEW_FILE_EXPORT_COMPONENTS,
    ang_components_path: str | Path = DEFAULT_XTALVIEW_ANG_EXPORT_COMPONENTS,
    hdf5_components_path: str | Path = DEFAULT_XTALVIEW_HDF5_EXPORT_COMPONENTS,
    success_components_path: str | Path = DEFAULT_XTALVIEW_EXPORT_SUCCESS_COMPONENTS,
    execute: bool = True,
    dialog_poll_interval_s: float = 1.0,
    dialog_timeout_s: float = 120.0,
    allow_scaled_profile: bool = False,
) -> dict[str, Any]:
    """Verify the export-success message/extension, then click the shared OK."""

    fmt = str(export_format).strip().casefold().lstrip(".")
    if fmt not in {"hdf5", "ang"}:
        raise ValueError("export_format must be 'hdf5' or 'ang'")
    if dialog_poll_interval_s <= 0 or dialog_timeout_s < 0:
        raise ValueError("dialog polling parameters are invalid")
    image = screenshot_provider()
    stage = _read_map_inspection_stage(image, stage_components_path, allow_scaled_profile)
    profile = _load_profile(
        file_components_path,
        ang_components_path,
        hdf5_components_path,
        success_components_path,
    )
    target = _component_point(
        profile,
        "success_dialog",
        "export_ang_or_hdf5_ok",
        _image_size(image),
    )
    reader = ocr_provider or RapidOcrReader()
    observation = analyze_export_success_dialog(
        image,
        profile,
        fmt,
        reader,
        allow_scaled_profile=allow_scaled_profile,
    )
    polls = 1
    if execute and stage.is_current_stage is True and not observation.is_success:
        extra_polls = int(dialog_timeout_s // dialog_poll_interval_s)
        for _index in range(extra_polls):
            wait_provider(dialog_poll_interval_s)
            image = screenshot_provider()
            stage = _read_map_inspection_stage(
                image, stage_components_path, allow_scaled_profile
            )
            observation = analyze_export_success_dialog(
                image,
                profile,
                fmt,
                reader,
                allow_scaled_profile=allow_scaled_profile,
            )
            polls += 1
            if stage.is_current_stage is not True or observation.is_success:
                break
    result: dict[str, Any] = {
        "function": ACKNOWLEDGE_EXPORT_SUCCESS_TOOL_NAME,
        "status": "dry_run",
        "action": "acknowledge_export_success",
        "export_format": fmt,
        "target_center_px": target,
        "clicked": False,
        "read_only": not execute,
        "precondition": stage.to_dict(),
        "success_observation": observation.to_dict(),
        "observation_polls": polls,
    }
    if stage.is_current_stage is not True:
        result.update(status="blocked", reason="map_inspection_is_not_current")
        return result
    if not observation.is_success:
        result.update(status="blocked", reason="export_success_dialog_not_verified")
        return result
    if not execute:
        result["reason"] = "execute_not_requested_success_verified"
        return result
    if click_provider is None:
        raise ValueError("click_provider is required when execute=True")
    click_provider(*target)
    result.update(status="success", reason="verified_export_success_ok_clicked", clicked=True, read_only=False)
    return result


def register_xtalview_file_export_tools(
    registry: ToolRegistry,
    *,
    screenshot_provider: ScreenshotProvider,
    hover_provider: PointProvider,
    click_provider: PointProvider,
    copy_provider: TextProvider,
    paste_provider: PasteProvider,
    ocr_provider: OcrProvider | None = None,
    wait_provider: WaitProvider = time.sleep,
) -> ToolRegistry:
    no_args = {"type": "object", "properties": {}, "additionalProperties": False}
    registry.register(
        SELECT_EXPORT_HDF5_TOOL_NAME,
        lambda: select_export_hdf5(
            screenshot_provider=screenshot_provider,
            hover_provider=hover_provider,
            click_provider=click_provider,
            ocr_provider=ocr_provider,
            wait_provider=wait_provider,
        ),
        description="OCR-locate File, hover and verify blue Export as HDF5, then click once.",
        input_schema=no_args,
        tags=("xtalview", "ebsd", "export", "hdf5", "action"),
    )
    registry.register(
        READ_HDF5_SAVE_LOCATION_AND_CONFIRM_TOOL_NAME,
        lambda: read_hdf5_save_location_and_confirm(
            screenshot_provider=screenshot_provider,
            copy_provider=copy_provider,
            click_provider=click_provider,
            ocr_provider=ocr_provider,
        ),
        description="OCR/copy the absolute HDF5 Save location and click Confirm.",
        input_schema=no_args,
        tags=("xtalview", "ebsd", "export", "hdf5", "ocr", "action"),
    )
    registry.register(
        ACKNOWLEDGE_EXPORT_SUCCESS_TOOL_NAME,
        lambda export_format: acknowledge_export_success(
            export_format,
            screenshot_provider=screenshot_provider,
            click_provider=click_provider,
            ocr_provider=ocr_provider,
            wait_provider=wait_provider,
        ),
        description="Verify ANG/HDF5 success text and extension, then click the shared OK.",
        input_schema={
            "type": "object",
            "properties": {"export_format": {"type": "string", "enum": ["hdf5", "ang"]}},
            "required": ["export_format"],
            "additionalProperties": False,
        },
        tags=("xtalview", "ebsd", "export", "verification", "action"),
    )
    registry.register(
        SELECT_EXPORT_ANG_TOOL_NAME,
        lambda: select_export_ang(
            screenshot_provider=screenshot_provider,
            hover_provider=hover_provider,
            click_provider=click_provider,
            ocr_provider=ocr_provider,
            wait_provider=wait_provider,
        ),
        description="OCR-locate File, hover and verify blue Export as ANG, then click once.",
        input_schema=no_args,
        tags=("xtalview", "ebsd", "export", "ang", "action"),
    )
    registry.register(
        SAVE_ANG_USING_HDF5_FILENAME_TOOL_NAME,
        lambda hdf5_save_location: save_ang_using_hdf5_filename(
            hdf5_save_location,
            screenshot_provider=screenshot_provider,
            paste_provider=paste_provider,
            click_provider=click_provider,
            ocr_provider=ocr_provider,
            wait_provider=wait_provider,
        ),
        description="Paste the HDF5 base file name without .hdf5 into ANG File name, verify, and Save.",
        input_schema={
            "type": "object",
            "properties": {"hdf5_save_location": {"type": "string", "minLength": 1}},
            "required": ["hdf5_save_location"],
            "additionalProperties": False,
        },
        tags=("xtalview", "ebsd", "export", "ang", "action"),
    )
    return registry


def _select_file_export(
    export_format: str,
    function_name: str,
    *,
    screenshot_provider: ScreenshotProvider,
    hover_provider: PointProvider | None = None,
    click_provider: PointProvider | None = None,
    ocr_provider: OcrProvider | None = None,
    wait_provider: WaitProvider = time.sleep,
    stage_components_path: str | Path = DEFAULT_XTALVIEW_STAGE_COMPONENTS,
    file_components_path: str | Path = DEFAULT_XTALVIEW_FILE_EXPORT_COMPONENTS,
    ang_components_path: str | Path = DEFAULT_XTALVIEW_ANG_EXPORT_COMPONENTS,
    hdf5_components_path: str | Path = DEFAULT_XTALVIEW_HDF5_EXPORT_COMPONENTS,
    success_components_path: str | Path = DEFAULT_XTALVIEW_EXPORT_SUCCESS_COMPONENTS,
    execute: bool = True,
    menu_wait_s: float = 0.5,
    allow_scaled_profile: bool = False,
) -> dict[str, Any]:
    if menu_wait_s < 0:
        raise ValueError("menu_wait_s cannot be negative")
    fmt = str(export_format).strip().casefold()
    if fmt not in {"hdf5", "ang"}:
        raise ValueError("export_format must be 'hdf5' or 'ang'")
    first = screenshot_provider()
    stage = _read_map_inspection_stage(first, stage_components_path, allow_scaled_profile)
    profile = _load_profile(
        file_components_path,
        ang_components_path,
        hdf5_components_path,
        success_components_path,
    )
    reader = ocr_provider or RapidOcrReader()
    component_name = "export_hdf5" if fmt == "hdf5" else "export_ang"
    option_point = _component_point(profile, "file_menu", component_name, _image_size(first))
    result: dict[str, Any] = {
        "function": function_name,
        "status": "dry_run",
        "action": f"select_export_{fmt}",
        "export_format": fmt,
        "option_center_px": option_point,
        "file_hovered": False,
        "option_hovered": False,
        "clicked": False,
        "read_only": not execute,
        "precondition": stage.to_dict(),
    }
    if stage.is_current_stage is not True:
        result.update(status="blocked", reason="map_inspection_is_not_current")
        return result
    try:
        file_menu = locate_file_menu(
            first, profile, reader, allow_scaled_profile=allow_scaled_profile
        )
    except (RuntimeError, ValueError) as exc:
        result.update(
            status="blocked",
            reason="file_menu_ocr_failed",
            error=f"{type(exc).__name__}: {exc}",
        )
        return result
    result["file_menu"] = file_menu.to_dict()
    if not execute:
        observation = analyze_export_menu_option(
            first,
            profile,
            fmt,
            reader,
            allow_scaled_profile=allow_scaled_profile,
        )
        result["menu_observation"] = observation.to_dict()
        result["reason"] = (
            "execute_not_requested_menu_option_verified"
            if observation.is_selected is True
            else "execute_not_requested_hover_required"
        )
        return result
    if hover_provider is None or click_provider is None:
        raise ValueError("hover_provider and click_provider are required when execute=True")

    hover_provider(*file_menu.center_px)
    result["file_hovered"] = True
    wait_provider(menu_wait_s)
    hover_provider(*option_point)
    result["option_hovered"] = True
    wait_provider(menu_wait_s)
    selected_image = screenshot_provider()
    selected_stage = _read_map_inspection_stage(
        selected_image, stage_components_path, allow_scaled_profile
    )
    try:
        observation = analyze_export_menu_option(
            selected_image,
            profile,
            fmt,
            reader,
            allow_scaled_profile=allow_scaled_profile,
        )
    except (RuntimeError, ValueError) as exc:
        result.update(
            status="blocked",
            reason="export_menu_option_ocr_failed",
            error=f"{type(exc).__name__}: {exc}",
        )
        return result
    result["post_hover_precondition"] = selected_stage.to_dict()
    result["menu_observation"] = observation.to_dict()
    if selected_stage.is_current_stage is not True or observation.is_selected is not True:
        result.update(status="blocked", reason=f"export_{fmt}_blue_hover_verification_failed")
        return result
    click_provider(*option_point)
    result.update(status="success", reason=f"verified_export_{fmt}_clicked", clicked=True, read_only=False)
    wait_provider(menu_wait_s)
    return result


def _load_profile(file_path, ang_path, hdf5_path, success_path):
    return load_file_export_profile(file_path, ang_path, hdf5_path, success_path)


def _read_map_inspection_stage(image: np.ndarray, path: str | Path, allow_scaled: bool):
    return analyze_xtalview_stage(
        image,
        load_xtalview_stage_profile(path),
        "map_inspection",
        allow_scaled_profile=allow_scaled,
    )


def _component_point(profile: dict[str, Any], group: str, name: str, size: tuple[int, int]) -> tuple[int, int]:
    component = dict((((profile.get("groups") or {}).get(group) or {}).get(name) or {}))
    center = tuple(float(value) for value in component.get("center_norm") or ())
    if len(center) != 2:
        raise ValueError(f"Component {name!r} has no calibrated center")
    return int(round(center[0] * size[0])), int(round(center[1] * size[1]))


def _image_size(image: np.ndarray) -> tuple[int, int]:
    if not isinstance(image, np.ndarray) or image.ndim != 3 or image.size == 0:
        raise ValueError("Screenshot must be a non-empty BGR image")
    return int(image.shape[1]), int(image.shape[0])


def _compact(value: str) -> str:
    return re.sub(r"\s+", "", str(value)).casefold()


__all__ = [
    "ACKNOWLEDGE_EXPORT_SUCCESS_TOOL_NAME",
    "DEFAULT_XTALVIEW_ANG_EXPORT_COMPONENTS",
    "DEFAULT_XTALVIEW_EXPORT_SUCCESS_COMPONENTS",
    "DEFAULT_XTALVIEW_FILE_EXPORT_COMPONENTS",
    "DEFAULT_XTALVIEW_HDF5_EXPORT_COMPONENTS",
    "READ_HDF5_SAVE_LOCATION_AND_CONFIRM_TOOL_NAME",
    "SAVE_ANG_USING_HDF5_FILENAME_TOOL_NAME",
    "SELECT_EXPORT_ANG_TOOL_NAME",
    "SELECT_EXPORT_HDF5_TOOL_NAME",
    "acknowledge_export_success",
    "read_hdf5_save_location_and_confirm",
    "register_xtalview_file_export_tools",
    "save_ang_using_hdf5_filename",
    "select_export_ang",
    "select_export_hdf5",
]
