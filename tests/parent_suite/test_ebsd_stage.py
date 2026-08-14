from __future__ import annotations

import unittest
from pathlib import Path

import cv2
import numpy as np

from ebsd_agent.observations import (
    XTALVIEW_STAGE_IDS,
    analyze_xtalview_stage,
    load_xtalview_stage_profile,
)
from ebsd_agent.profiles import profile_path
from ebsd_agent.registry import ToolRegistry
from ebsd_agent.tools.runtime import (
    XTALVIEW_STAGE_TOOL_NAMES,
    check_xtalview_stage,
    register_xtalview_stage_tools,
)


class XtalViewStageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        fixture_root = Path(__file__).resolve().parents[1] / "fixtures"
        cls.components = profile_path("EBSD_interface_DetectorSetup_components.json")
        cls.fixture = fixture_root / "EBSD_interface_DetectorSetup.png"
        cls.annotated_fixture = fixture_root / "EBSD_interface_DetectorSetup_annotated.png"
        cls.profile = load_xtalview_stage_profile(cls.components)

    def test_supplied_fixture_detects_ui001_as_detector_setup(self) -> None:
        image = _read_bgr(self.fixture)
        current = analyze_xtalview_stage(image, self.profile, "detector_setup")
        self.assertEqual("current", current.verdict)
        self.assertTrue(current.is_current_stage)
        self.assertEqual("detector_setup", current.detected_stage)
        self.assertEqual("ui_001", current.detected_tag)
        self.assertGreater(current.blue_ratios["detector_setup"], 0.8)
        for stage_id in XTALVIEW_STAGE_IDS[1:]:
            result = analyze_xtalview_stage(image, self.profile, stage_id)
            self.assertEqual("not_current", result.verdict)
            self.assertFalse(result.is_current_stage)
            self.assertEqual("detector_setup", result.detected_stage)

    def test_annotated_fixture_excludes_label_borders_and_detects_ui001(self) -> None:
        result = analyze_xtalview_stage(
            _read_bgr(self.annotated_fixture), self.profile, "detector_setup"
        )
        self.assertTrue(result.is_current_stage)
        self.assertEqual("detector_setup", result.detected_stage)

    def test_each_stage_can_be_detected_independently(self) -> None:
        for stage_id in XTALVIEW_STAGE_IDS:
            with self.subTest(stage_id=stage_id):
                result = analyze_xtalview_stage(
                    _synthetic_stage_image(self.profile, (stage_id,)),
                    self.profile,
                    stage_id,
                )
                self.assertTrue(result.is_current_stage)
                self.assertEqual(stage_id, result.detected_stage)

    def test_two_blue_stages_are_unknown(self) -> None:
        image = _synthetic_stage_image(
            self.profile, ("detector_setup", "live_points_inspection")
        )
        result = analyze_xtalview_stage(image, self.profile, "detector_setup")
        self.assertEqual("unknown", result.verdict)
        self.assertIsNone(result.is_current_stage)
        self.assertIsNone(result.detected_stage)
        self.assertEqual("multiple_stages_exceeded_blue_ratio_threshold", result.reason)

    def test_no_blue_stage_is_unknown(self) -> None:
        result = analyze_xtalview_stage(
            _synthetic_stage_image(self.profile, ()), self.profile, "detector_setup"
        )
        self.assertEqual("unknown", result.verdict)
        self.assertIsNone(result.is_current_stage)
        self.assertEqual("no_stage_exceeded_blue_ratio_threshold", result.reason)

    def test_four_function_calls_are_registered_as_read_only_no_argument_tools(self) -> None:
        image = _read_bgr(self.fixture)
        registry = register_xtalview_stage_tools(
            ToolRegistry(),
            screenshot_provider=lambda: image.copy(),
            components_path=self.components,
        )
        tools = {row["name"]: row for row in registry.prompt_tools()}
        self.assertEqual(set(XTALVIEW_STAGE_TOOL_NAMES.values()), set(tools))
        for stage_id, tool_name in XTALVIEW_STAGE_TOOL_NAMES.items():
            with self.subTest(tool=tool_name):
                self.assertIn("read-only", tools[tool_name]["tags"])
                self.assertEqual({}, tools[tool_name]["input_schema"]["properties"])
                result = registry.invoke(tool_name, {})
                self.assertEqual(stage_id, result["target_stage"])
                self.assertEqual(stage_id == "detector_setup", result["is_current_stage"])

    def test_four_independent_script_modules_expose_function_call(self) -> None:
        for stage_id in XTALVIEW_STAGE_IDS:
            with self.subTest(stage=stage_id):
                result = check_xtalview_stage(
                    stage_id,
                    image_path=self.fixture,
                    components_path=self.components,
                )
                self.assertEqual(stage_id, result["target_stage"])
                self.assertEqual(stage_id == "detector_setup", result["is_current_stage"])


def _synthetic_stage_image(
    profile: dict,
    active_stages: tuple[str, ...],
) -> np.ndarray:
    width, height = profile["reference_size_px"]
    image = np.full((height, width, 3), (48, 70, 81), dtype=np.uint8)
    for stage_id, tab in profile["tabs"].items():
        left, top, right, bottom = _scale_bbox(tab["bbox_norm"], (width, height))
        color = (255, 200, 46) if stage_id in active_stages else (81, 70, 48)
        cv2.rectangle(image, (left, top), (right - 1, bottom - 1), color, -1)
    return image


def _scale_bbox(bbox_norm, size):
    width, height = size
    left, top, right, bottom = bbox_norm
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
