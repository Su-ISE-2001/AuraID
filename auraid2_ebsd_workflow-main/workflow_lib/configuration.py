from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import os
from pathlib import Path
from typing import Any


VALID_REGIONS = (
    "Flat Region",
    "Edge1",
    "Edge2",
    "Pre-tilted Region",
)

HARD_STAGE_Z_MIN_MM = 13.0
HARD_STAGE_Z_MAX_MM = 15.0
HARD_INDEX_QUALITY_MIN_EXCLUSIVE = 28.0

LIVE_POINT_SAMPLES = (
    ("center", 0.5, 0.5),
    ("upper_left", 0.25, 0.25),
    ("upper_right", 0.75, 0.25),
    ("lower_left", 0.25, 0.75),
    ("lower_right", 0.75, 0.75),
)

REGION_COMBO_INDEX = {name: index for index, name in enumerate(VALID_REGIONS)}

REQUIRED_CONTROLS = (
    "apreo_ebsd_mode_toggle",
    "apreo_detector_magnification_input",
    "apreo_detector_voltage_input",
    "apreo_detector_current_input",
    "apreo_region_dropdown",
    "apreo_region_go_to",
    "apreo_link_z_to_fwd",
    "apreo_position_ebsd",
    "apreo_move_to_ebsd_ok",
    "apreo_detector_view_1_wd",
    "apreo_tilt_correction",
    "xtal_detector_setup_tab",
    "xtal_move_safe_inserted",
    "xtal_move_full_inserted",
    "xtal_stop_detector_movement",
    "xtal_acquire_new_image",
    "xtal_live_points_tab",
    "xtal_single_pattern_acquisition",
    "xtal_add_phases",
    "phase_dialog_main_frame",
    "phase_dialog_add_phase_button",
    "phase_dialog_close_button",
    "xtal_map_acquisition_tab",
    "xtal_fixed_map_size",
    "xtal_step_size_input",
    "xtal_full_screen_map_menu_item",
    "xtal_map_start",
    "xtal_file_menu",
    "xtal_export_ang_menu_item",
    "xtal_export_hdf5_menu_item",
    "xtal_export_ang_filename_input",
    "xtal_export_ang_save_button",
    "xtal_export_hdf5_confirm_button",
    "xtal_export_result_ok_button",
)

REQUIRED_REGIONS = (
    "detector_view_1",
    "detector_view_2",
    "ebsd_parameter_panel",
    "chamber_top_view",
    "chamber_front_view",
    "apreo_stage_z_value",
    "xtal_detector_pattern_view",
    "xtal_chamber_front_view",
    "xtal_detector_insertion_status",
    "xtal_active_phases_table",
    "xtal_phase_analysis_results",
    "xtal_map_view",
    "xtal_total_acquisition_time",
)


@dataclass(frozen=True)
class EbsdRunSettings:
    hardware_actions_enabled: bool
    ui_calibration_confirmed: bool
    operator_input_enabled: bool
    operator_refocus_mode: str
    sample_name: str
    region: str
    material_phases: tuple[str, ...]
    existing_phases: tuple[str, ...]
    setup_magnification_x: int
    sample_magnification_x: int
    focus_magnification_factor: float
    accelerating_voltage_kv: float
    beam_current_na: float
    navigation_region: str
    navigation_x: float | None
    navigation_y: float | None
    top_view_rotation_deg: int
    playback_confirmed: bool
    apreo_foreground_confirmed: bool
    xtalview_foreground_mode: str
    confirmed_stage_z_mm: float | None
    stage_z_min_mm: float
    stage_z_max_mm: float
    index_quality_min_exclusive: float
    map_step_size_nm: float
    total_acquisition_time_s: float | None
    acquisition_wait_buffer_s: float
    focus_parameters_calibrated: bool
    focus_scroll_clicks: int
    focus_max_steps_per_direction: int
    focus_settle_s: float
    focus_min_improvement_ratio: float
    focus_min_sharpness: float | None
    control_wait_s: float
    stage_move_wait_s: float
    auto_exposure_wait_s: float
    xtalview_transition_wait_s: float
    detector_hover_preview_wait_s: float
    detector_move_wait_s: float
    detector_image_wait_s: float
    live_point_wait_s: float
    export_dialog_wait_s: float
    export_dir: str
    hdf5_extension: str
    expected_screen_width: int
    expected_screen_height: int

    @classmethod
    def from_config(cls, config) -> "EbsdRunSettings":
        defaults = config.data.get("defaults", {})
        navigation = defaults.get("navigation", {}) or {}
        focus = defaults.get("focus", {}) or {}
        live_points = defaults.get("live_points", {}) or {}
        timing = defaults.get("timing", {}) or {}
        export = defaults.get("export", {}) or {}
        screen = defaults.get("expected_screen", {}) or {}

        return cls(
            hardware_actions_enabled=_strict_bool(
                defaults.get("hardware_actions_enabled", False),
                "defaults.hardware_actions_enabled",
            ),
            ui_calibration_confirmed=_strict_bool(
                defaults.get("ui_calibration_confirmed", False),
                "defaults.ui_calibration_confirmed",
            ),
            operator_input_enabled=_strict_bool(
                defaults.get("operator_input_enabled", False),
                "defaults.operator_input_enabled",
            ),
            operator_refocus_mode=str(
                defaults.get("operator_refocus_mode", "unknown")
            ).strip(),
            sample_name=str(defaults.get("sample_name", "")).strip(),
            region=str(defaults.get("region", "Flat Region")).strip(),
            material_phases=_clean_strings(defaults.get("material_phases", [])),
            existing_phases=_clean_strings(defaults.get("existing_phases", [])),
            setup_magnification_x=int(defaults.get("setup_magnification_x", 300)),
            sample_magnification_x=int(
                defaults.get("sample_magnification_x", 600)
            ),
            focus_magnification_factor=float(
                defaults.get("focus_magnification_factor", 2.0)
            ),
            accelerating_voltage_kv=float(
                defaults.get("accelerating_voltage_kv", 10.0)
            ),
            beam_current_na=float(defaults.get("beam_current_na", 3.2)),
            navigation_region=str(
                navigation.get("click_region", "chamber_front_view")
            ),
            navigation_x=_optional_float(navigation.get("x")),
            navigation_y=_optional_float(navigation.get("y")),
            top_view_rotation_deg=int(navigation.get("top_view_rotation_deg", 0)),
            playback_confirmed=_strict_bool(
                navigation.get("playback_confirmed", False),
                "defaults.navigation.playback_confirmed",
            ),
            apreo_foreground_confirmed=_strict_bool(
                defaults.get("apreo_foreground_confirmed", False),
                "defaults.apreo_foreground_confirmed",
            ),
            xtalview_foreground_mode=str(
                defaults.get("xtalview_foreground_mode", "unknown")
            ).strip(),
            confirmed_stage_z_mm=_optional_float(
                defaults.get("confirmed_stage_z_mm")
            ),
            stage_z_min_mm=float(defaults.get("stage_z_min_mm", 13.0)),
            stage_z_max_mm=float(defaults.get("stage_z_max_mm", 15.0)),
            index_quality_min_exclusive=float(
                live_points.get("index_quality_min_exclusive", 28.0)
            ),
            map_step_size_nm=float(defaults.get("map_step_size_nm", 500.0)),
            total_acquisition_time_s=_optional_float(
                defaults.get("total_acquisition_time_s")
            ),
            acquisition_wait_buffer_s=float(
                timing.get("acquisition_wait_buffer_s", 30.0)
            ),
            focus_parameters_calibrated=_strict_bool(
                focus.get("parameters_calibrated", False),
                "defaults.focus.parameters_calibrated",
            ),
            focus_scroll_clicks=int(focus.get("scroll_clicks", 100)),
            focus_max_steps_per_direction=int(
                focus.get("max_steps_per_direction", 12)
            ),
            focus_settle_s=float(focus.get("settle_s", 1.0)),
            focus_min_improvement_ratio=float(
                focus.get("min_improvement_ratio", 0.01)
            ),
            focus_min_sharpness=_optional_float(focus.get("min_sharpness")),
            control_wait_s=float(timing.get("control_wait_s", 1.0)),
            stage_move_wait_s=float(timing.get("stage_move_wait_s", 10.0)),
            auto_exposure_wait_s=float(
                timing.get("auto_exposure_wait_s", 5.0)
            ),
            xtalview_transition_wait_s=float(
                timing.get("xtalview_transition_wait_s", 5.0)
            ),
            detector_hover_preview_wait_s=float(
                timing.get("detector_hover_preview_wait_s", 2.0)
            ),
            detector_move_wait_s=float(
                timing.get("detector_move_wait_s", 10.0)
            ),
            detector_image_wait_s=float(
                timing.get("detector_image_wait_s", 5.0)
            ),
            live_point_wait_s=float(
                timing.get("live_point_wait_s", 2.0)
            ),
            export_dialog_wait_s=float(
                timing.get("export_dialog_wait_s", 2.0)
            ),
            export_dir=str(export.get("directory", "exports")).strip(),
            hdf5_extension=str(export.get("hdf5_extension", ".hdf5")).strip(),
            expected_screen_width=int(screen.get("width", 1920)),
            expected_screen_height=int(screen.get("height", 1200)),
        )

    @property
    def focus_magnification_x(self) -> int:
        return int(round(self.sample_magnification_x * self.focus_magnification_factor))

    @property
    def phases_to_add(self) -> tuple[str, ...]:
        existing = {phase.casefold() for phase in self.existing_phases}
        return tuple(
            phase for phase in self.material_phases if phase.casefold() not in existing
        )

    def state_snapshot(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["focus_magnification_x"] = self.focus_magnification_x
        payload["phases_to_add"] = list(self.phases_to_add)
        return payload

    def resolve_export_dir(self, workspace_root: str | Path) -> Path:
        path = Path(self.export_dir)
        if not path.is_absolute():
            path = Path(workspace_root) / path
        return path.resolve()


def validate_run_configuration(config, settings: EbsdRunSettings) -> list[str]:
    issues: list[str] = []
    if not settings.hardware_actions_enabled:
        issues.append("defaults.hardware_actions_enabled must be true")
    if not settings.ui_calibration_confirmed:
        issues.append(
            "defaults.ui_calibration_confirmed must be true after every semantic "
            "control has been verified against the live 1920x1200 layout"
        )
    if not settings.operator_input_enabled:
        issues.append(
            "defaults.operator_input_enabled must be true because live Stage Z, "
            "application focus, phases, acquisition time, and completion cannot "
            "be verified automatically"
        )
    if settings.operator_refocus_mode != "target_then_terminal_alt_tab":
        issues.append(
            "defaults.operator_refocus_mode must be "
            "target_then_terminal_alt_tab"
        )
    if not settings.sample_name or settings.sample_name.upper() == "CHANGE_ME":
        issues.append("defaults.sample_name must identify the sample")
    if settings.region not in VALID_REGIONS:
        issues.append(
            "defaults.region must be one of: " + ", ".join(VALID_REGIONS)
        )
    if not settings.material_phases:
        issues.append("defaults.material_phases must contain at least one phase")
    if settings.setup_magnification_x <= 0:
        issues.append("defaults.setup_magnification_x must be positive")
    if settings.sample_magnification_x <= 0:
        issues.append("defaults.sample_magnification_x must be positive")
    if (
        not math.isfinite(settings.focus_magnification_factor)
        or settings.focus_magnification_factor <= 0
    ):
        issues.append("defaults.focus_magnification_factor must be positive")
    if (
        not math.isfinite(settings.accelerating_voltage_kv)
        or settings.accelerating_voltage_kv <= 0
    ):
        issues.append("defaults.accelerating_voltage_kv must be positive")
    if not math.isfinite(settings.beam_current_na) or settings.beam_current_na <= 0:
        issues.append("defaults.beam_current_na must be positive")
    if settings.navigation_region not in config.data.get("regions", {}):
        issues.append("defaults.navigation.click_region is not configured")
    if settings.navigation_region == "chamber_top_view":
        issues.append(
            "chamber_top_view is observation-only; choose chamber_front_view, "
            "detector_view_1, or detector_view_2 for movement"
        )
    if settings.navigation_region not in {
        "chamber_front_view",
        "detector_view_1",
        "detector_view_2",
    }:
        issues.append("defaults.navigation.click_region is not an allowed move view")
    if settings.navigation_x is None or not 0.0 <= settings.navigation_x <= 1.0:
        issues.append("defaults.navigation.x must be between 0 and 1")
    if settings.navigation_y is None or not 0.0 <= settings.navigation_y <= 1.0:
        issues.append("defaults.navigation.y must be between 0 and 1")
    if settings.top_view_rotation_deg not in {0, 90, 180, 270}:
        issues.append("defaults.navigation.top_view_rotation_deg must be 0/90/180/270")
    if settings.xtalview_foreground_mode != "operator_assisted":
        issues.append(
            "defaults.xtalview_foreground_mode must be operator_assisted"
        )
    if (
        not math.isfinite(settings.stage_z_min_mm)
        or not math.isfinite(settings.stage_z_max_mm)
    ):
        issues.append("stage Z bounds must be finite")
    elif settings.stage_z_min_mm > settings.stage_z_max_mm:
        issues.append("stage Z minimum cannot exceed maximum")
    elif (
        settings.stage_z_min_mm < HARD_STAGE_Z_MIN_MM
        or settings.stage_z_max_mm > HARD_STAGE_Z_MAX_MM
    ):
        issues.append(
            "configured stage Z bounds may narrow but cannot exceed the hard "
            f"{HARD_STAGE_Z_MIN_MM:g}-{HARD_STAGE_Z_MAX_MM:g} mm safety window"
        )
    if settings.confirmed_stage_z_mm is None and not settings.operator_input_enabled:
        issues.append(
            "defaults.confirmed_stage_z_mm must be provided or "
            "operator_input_enabled must be true"
        )
    elif (
        settings.confirmed_stage_z_mm is not None
        and (
            not math.isfinite(settings.confirmed_stage_z_mm)
            or not settings.stage_z_min_mm
            <= settings.confirmed_stage_z_mm
            <= settings.stage_z_max_mm
        )
    ):
        issues.append(
            f"confirmed stage Z must be within {settings.stage_z_min_mm:g}-"
            f"{settings.stage_z_max_mm:g} mm"
        )
    if (
        not math.isfinite(settings.index_quality_min_exclusive)
        or settings.index_quality_min_exclusive
        < HARD_INDEX_QUALITY_MIN_EXCLUSIVE
    ):
        issues.append(
            "defaults.live_points.index_quality_min_exclusive may raise but "
            f"cannot be below the hard > {HARD_INDEX_QUALITY_MIN_EXCLUSIVE:g} gate"
        )
    if not math.isfinite(settings.map_step_size_nm) or settings.map_step_size_nm <= 0:
        issues.append("defaults.map_step_size_nm must be positive")
    if settings.total_acquisition_time_s is None and not settings.operator_input_enabled:
        issues.append(
            "defaults.total_acquisition_time_s must be provided or "
            "operator_input_enabled must be true"
        )
    elif (
        settings.total_acquisition_time_s is not None
        and (
            not math.isfinite(settings.total_acquisition_time_s)
            or settings.total_acquisition_time_s <= 0
        )
    ):
        issues.append("defaults.total_acquisition_time_s must be positive")
    if not settings.focus_parameters_calibrated:
        issues.append(
            "defaults.focus.parameters_calibrated must be true after WD scroll "
            "direction, step size, search range, and sharpness threshold are calibrated"
        )
    if settings.focus_scroll_clicks <= 0:
        issues.append("defaults.focus.scroll_clicks must be positive")
    if settings.focus_max_steps_per_direction <= 0:
        issues.append("defaults.focus.max_steps_per_direction must be positive")
    if not math.isfinite(settings.focus_settle_s) or settings.focus_settle_s < 0:
        issues.append("defaults.focus.settle_s cannot be negative")
    if (
        not math.isfinite(settings.focus_min_improvement_ratio)
        or settings.focus_min_improvement_ratio < 0
    ):
        issues.append("defaults.focus.min_improvement_ratio cannot be negative")
    if settings.focus_min_sharpness is None:
        issues.append("defaults.focus.min_sharpness must be calibrated")
    elif (
        not math.isfinite(settings.focus_min_sharpness)
        or settings.focus_min_sharpness <= 0
    ):
        issues.append("defaults.focus.min_sharpness must be positive")
    if not settings.export_dir:
        issues.append("defaults.export.directory cannot be empty")
    else:
        export_path = settings.resolve_export_dir(
            getattr(config, "root", Path.cwd())
        )
        if not export_path.exists():
            issues.append(
                f"defaults.export.directory must already exist: {export_path}"
            )
        elif not export_path.is_dir():
            issues.append(
                f"defaults.export.directory is not a directory: {export_path}"
            )
        elif not os.access(export_path, os.W_OK):
            issues.append(
                f"defaults.export.directory is not writable: {export_path}"
            )
    if settings.hdf5_extension.casefold() not in {".h5", ".hdf5"}:
        issues.append("defaults.export.hdf5_extension must be .h5 or .hdf5")
    for name, value in (
        ("defaults.timing.control_wait_s", settings.control_wait_s),
        ("defaults.timing.stage_move_wait_s", settings.stage_move_wait_s),
        ("defaults.timing.auto_exposure_wait_s", settings.auto_exposure_wait_s),
        (
            "defaults.timing.xtalview_transition_wait_s",
            settings.xtalview_transition_wait_s,
        ),
        (
            "defaults.timing.acquisition_wait_buffer_s",
            settings.acquisition_wait_buffer_s,
        ),
        ("defaults.timing.detector_move_wait_s", settings.detector_move_wait_s),
        (
            "defaults.timing.detector_hover_preview_wait_s",
            settings.detector_hover_preview_wait_s,
        ),
        (
            "defaults.timing.detector_image_wait_s",
            settings.detector_image_wait_s,
        ),
        ("defaults.timing.live_point_wait_s", settings.live_point_wait_s),
        ("defaults.timing.export_dialog_wait_s", settings.export_dialog_wait_s),
    ):
        if not math.isfinite(value) or value < 0:
            issues.append(f"{name} must be finite and non-negative")
    if settings.expected_screen_width <= 0 or settings.expected_screen_height <= 0:
        issues.append("defaults.expected_screen width and height must be positive")

    controls = config.data.get("controls", {})
    for name in REQUIRED_CONTROLS:
        if not _is_normalized_rect(controls.get(name)):
            issues.append(f"control is not configured: {name}")

    regions = config.data.get("regions", {})
    for name in REQUIRED_REGIONS:
        if not _is_normalized_rect(regions.get(name)):
            issues.append(f"region is not configured: {name}")
    if not _is_normalized_rect(regions.get(settings.navigation_region)):
        issues.append(f"navigation region is not configured: {settings.navigation_region}")
    return issues


def _clean_strings(values: Any) -> tuple[str, ...]:
    if not isinstance(values, (list, tuple)):
        return ()
    result = []
    seen = set()
    for value in values:
        text = str(value).strip()
        key = text.casefold()
        if text and key not in seen:
            seen.add(key)
            result.append(text)
    return tuple(result)


def _optional_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    return float(value)


def _strict_bool(value: Any, name: str) -> bool:
    if isinstance(value, bool):
        return value
    raise ValueError(f"{name} must be a JSON boolean")


def _is_normalized_rect(value: Any) -> bool:
    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return False
    try:
        left, top, right, bottom = (float(item) for item in value)
    except (TypeError, ValueError):
        return False
    return (
        0.0 <= left < right <= 1.0
        and 0.0 <= top < bottom <= 1.0
    )
