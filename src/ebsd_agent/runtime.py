from __future__ import annotations

import time
from pathlib import Path

from .config import AgentConfig
from .desktop import LiveDesktop
from .observations import RapidOcrReader, load_xtalview_stage_profile
from .profiles import profile_path
from .registry import ToolRegistry
from .tools import (
    register_xtalview_acquire_new_image_tool,
    register_xtalview_detector_tools,
    register_xtalview_file_export_tools,
    register_xtalview_flat_field_calibration_run_tool,
    register_xtalview_live_points_tools,
    register_xtalview_map_acquisition_tools,
    register_xtalview_processing_tool,
    register_xtalview_stage_navigation_tool,
    register_xtalview_stage_tools,
)


def prepare_live_registry(config: AgentConfig) -> tuple[ToolRegistry, dict]:
    """Verify the live layout and register every standalone xTALView function."""

    stage_profile = load_xtalview_stage_profile(
        profile_path("EBSD_interface_DetectorSetup_components.json")
    )
    desktop = LiveDesktop(config.window_title)
    preflight = desktop.prepare(
        tuple(stage_profile["reference_size_px"]),
        allow_scaled_profile=config.safety.allow_scaled_profile,
    )
    registry = ToolRegistry()
    reader = RapidOcrReader()
    scaled = config.safety.allow_scaled_profile

    register_xtalview_stage_tools(
        registry, screenshot_provider=desktop.screenshot, allow_scaled_profile=scaled
    )
    register_xtalview_stage_navigation_tool(
        registry,
        screenshot_provider=desktop.screenshot,
        click_provider=desktop.click,
        wait_provider=time.sleep,
        allow_scaled_profile=scaled,
    )
    register_xtalview_detector_tools(
        registry,
        screenshot_provider=desktop.screenshot,
        hover_provider=desktop.hover,
        click_provider=desktop.click,
        wait_provider=time.sleep,
        evidence_dir=Path(config.artifacts_dir) / "collision",
        safety_margin_px=config.safety.collision_threshold_px,
        allow_scaled_profile=scaled,
    )
    register_xtalview_acquire_new_image_tool(
        registry,
        screenshot_provider=desktop.screenshot,
        click_provider=desktop.click,
        allow_scaled_profile=scaled,
    )
    register_xtalview_flat_field_calibration_run_tool(
        registry,
        screenshot_provider=desktop.screenshot,
        click_provider=desktop.click,
        allow_scaled_profile=scaled,
    )
    register_xtalview_processing_tool(
        registry, screenshot_provider=desktop.screenshot, allow_scaled_profile=scaled
    )
    register_xtalview_live_points_tools(
        registry,
        screenshot_provider=desktop.screenshot,
        click_provider=desktop.click,
        phase_click_provider=desktop.phase_click,
        scroll_provider=desktop.scroll,
        ocr_provider=reader,
        wait_provider=time.sleep,
    )
    register_xtalview_map_acquisition_tools(
        registry,
        screenshot_provider=desktop.screenshot,
        click_provider=desktop.click,
        right_click_provider=desktop.right_click,
        hover_provider=desktop.hover,
        text_entry_provider=desktop.enter_numeric,
        ocr_provider=reader,
        wait_provider=time.sleep,
    )
    register_xtalview_file_export_tools(
        registry,
        screenshot_provider=desktop.screenshot,
        hover_provider=desktop.hover,
        click_provider=desktop.click,
        copy_provider=desktop.copy_text,
        paste_provider=desktop.paste_text,
        ocr_provider=reader,
        wait_provider=time.sleep,
    )
    return registry, preflight


__all__ = ["prepare_live_registry"]
