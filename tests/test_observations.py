from __future__ import annotations

from pathlib import Path

from ebsd_agent.gui import load_component_profile, read_bgr, scale_bbox
from ebsd_agent.observations import (
    FullInsertCollisionConfig,
    analyze_full_hover_screenshot,
    analyze_xtalview_processing,
    analyze_xtalview_stage,
    load_xtalview_processing_profile,
    load_xtalview_stage_profile,
)
from ebsd_agent.profiles import profile_path


FIXTURES = Path(__file__).resolve().parent / "fixtures"


def test_four_real_screenshots_detect_their_unique_stage() -> None:
    profile = load_xtalview_stage_profile(
        profile_path("EBSD_interface_DetectorSetup_components.json")
    )
    cases = {
        "EBSD_interface_DetectorSetup.png": "detector_setup",
        "EBSD_interface_LivePointsInspection.png": "live_points_inspection",
        "EBSD_interface_MapAcquisition.png": "map_acquisition",
        "EBSD_interface_MapAcquisition_File.png": "map_inspection",
    }
    for file_name, stage in cases.items():
        result = analyze_xtalview_stage(read_bgr(FIXTURES / file_name), profile, stage)
        assert result.is_current_stage is True
        assert result.detected_stage == stage


def test_global_processing_reader_distinguishes_idle_and_processing() -> None:
    profile = load_xtalview_processing_profile(
        profile_path("EBSD_interface_MapAcquisition_processing_components.json")
    )
    idle = analyze_xtalview_processing(
        read_bgr(FIXTURES / "EBSD_interface_MapAcquisition.png"), profile
    )
    active = analyze_xtalview_processing(
        read_bgr(FIXTURES / "EBSD_interface_MapAcquisition_processing.png"), profile
    )
    assert idle.is_processing is False
    assert active.is_processing is True


def test_exact_three_pixel_clearance_is_allowed() -> None:
    profile = load_component_profile(
        profile_path("EBSD_interface_DetectorSetup_components.json"),
        profile_path("EBSD_interface_DetectorSetup_Full_components.json"),
    )
    image = read_bgr(FIXTURES / "EBSD_interface_DetectorSetup_Full.png")
    bbox = scale_bbox(profile["ccd_bbox_norm"], (image.shape[1], image.shape[0]))
    result, _artifacts = analyze_full_hover_screenshot(
        image,
        bbox,
        config=FullInsertCollisionConfig(safety_margin_px=3.0),
    )
    assert result.clearance_px == 3.0
    assert result.verdict == "clear"
    assert result.safe_to_move is True
