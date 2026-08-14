from __future__ import annotations

import unittest
from pathlib import Path

import cv2
import numpy as np

from ebsd_agent.observations import (
    analyze_xtalview_processing,
    load_xtalview_processing_profile,
)
from ebsd_agent.profiles import profile_path
from ebsd_agent.registry import ToolRegistry
from ebsd_agent.tools.runtime import (
    IS_PROCESSING_TOOL_NAME,
    check_xtalview_processing,
    register_xtalview_processing_tool,
)


class XtalViewProcessingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.package_root = Path(__file__).resolve().parents[1]
        cls.components = profile_path("EBSD_interface_MapAcquisition_processing_components.json")
        cls.profile = load_xtalview_processing_profile(cls.components)

    def test_processing_fixture_detects_global_blue_progress_bar(self) -> None:
        image = self._fixture("EBSD_interface_MapAcquisition_processing.png")
        result = analyze_xtalview_processing(image, self.profile)
        self.assertEqual("processing", result.verdict)
        self.assertTrue(result.is_processing)
        self.assertGreater(result.blue_ratio, 0.40)
        self.assertGreater(result.progress_width_fraction or 0, 0.30)
        self.assertEqual("processing", result.component_name)

    def test_annotated_processing_fixture_is_supported(self) -> None:
        image = _read_bgr(
            self.package_root
            / "fixtures"
            / "EBSD_interface_MapAcquisition_processing_annotated.png"
        )
        result = analyze_xtalview_processing(image, self.profile)
        self.assertTrue(result.is_processing)

    def test_non_processing_fixtures_from_different_stages_are_idle(self) -> None:
        fixtures = (
            "EBSD_interface_DetectorSetup.png",
            "EBSD_interface_DetectorSetup_Full.png",
            "EBSD_interface_LivePointsInspection.png",
            "EBSD_interface_MapAcquisition.png",
        )
        for fixture in fixtures:
            with self.subTest(fixture=fixture):
                result = analyze_xtalview_processing(self._fixture(fixture), self.profile)
                self.assertEqual("idle", result.verdict)
                self.assertFalse(result.is_processing)

    def test_processing_detection_does_not_depend_on_current_stage(self) -> None:
        image = self._fixture("EBSD_interface_DetectorSetup.png")
        left, top, right, bottom = _profile_bbox(self.profile)
        cv2.rectangle(image, (left, top), (left + 54, bottom - 1), (236, 162, 46), -1)
        result = analyze_xtalview_processing(image, self.profile)
        self.assertTrue(result.is_processing)
        self.assertEqual("processing", result.verdict)

    def test_short_left_anchored_progress_bar_is_detected(self) -> None:
        image = self._fixture("EBSD_interface_DetectorSetup.png")
        left, top, _right, bottom = _profile_bbox(self.profile)
        cv2.rectangle(image, (left, top), (left + 2, bottom - 1), (236, 162, 46), -1)
        result = analyze_xtalview_processing(image, self.profile)
        self.assertTrue(result.is_processing)
        self.assertLess(result.progress_width_fraction or 1, 0.02)

    def test_blue_component_not_anchored_at_left_is_ignored(self) -> None:
        image = self._fixture("EBSD_interface_DetectorSetup.png")
        left, top, _right, bottom = _profile_bbox(self.profile)
        cv2.rectangle(image, (left + 40, top), (left + 100, bottom - 1), (236, 162, 46), -1)
        result = analyze_xtalview_processing(image, self.profile)
        self.assertFalse(result.is_processing)
        self.assertEqual("idle", result.verdict)

    def test_read_only_no_argument_function_call_is_registered(self) -> None:
        image = self._fixture("EBSD_interface_MapAcquisition_processing.png")
        registry = register_xtalview_processing_tool(
            ToolRegistry(),
            screenshot_provider=lambda: image.copy(),
            components_path=self.components,
        )
        prompt = registry.prompt_tools()
        self.assertEqual([IS_PROCESSING_TOOL_NAME], [item["name"] for item in prompt])
        self.assertEqual({}, prompt[0]["input_schema"]["properties"])
        self.assertIn("read-only", prompt[0]["tags"])
        result = registry.invoke(IS_PROCESSING_TOOL_NAME, {})
        self.assertTrue(result["is_processing"])
        self.assertTrue(result["stage_independent"])

    def test_independent_script_exposes_is_processing_function(self) -> None:
        path = self.package_root / "fixtures" / "EBSD_interface_MapAcquisition_processing.png"
        result = check_xtalview_processing(image_path=path, components_path=self.components)
        self.assertTrue(result["is_processing"])
        self.assertEqual(IS_PROCESSING_TOOL_NAME, result["function"])

    def _fixture(self, name: str) -> np.ndarray:
        return _read_bgr(self.package_root / "fixtures" / name)


def _profile_bbox(profile: dict) -> tuple[int, int, int, int]:
    width, height = profile["reference_size_px"]
    left, top, right, bottom = profile["bbox_norm"]
    return (
        int(round(left * width)),
        int(round(top * height)),
        int(round(right * width)),
        int(round(bottom * height)),
    )


def _read_bgr(path: Path) -> np.ndarray:
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise OSError(path)
    return image
