from __future__ import annotations

import unittest
from pathlib import Path

import cv2
import numpy as np

from ebsd_agent.observations import load_xtalview_stage_profile
from ebsd_agent.profiles import profile_path
from ebsd_agent.registry import ToolRegistry
from ebsd_agent.tools.runtime import (
    FLAT_FIELD_CALIBRATION_RUN_TOOL_NAME,
    flat_field_calibration_run,
    register_xtalview_flat_field_calibration_run_tool,
)


class XtalViewFlatFieldCalibrationRunTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.stage_components = profile_path("EBSD_interface_DetectorSetup_components.json")
        cls.action_components = profile_path("EBSD_interface_DetectorSetup_Full_components.json")
        cls.fixture = Path(__file__).resolve().parents[1] / "fixtures" / "EBSD_interface_DetectorSetup_Full.png"
        cls.image = _read_bgr(cls.fixture)
        cls.stage_profile = load_xtalview_stage_profile(cls.stage_components)

    def test_dry_run_resolves_semantic_control_without_clicking(self) -> None:
        clicks: list[tuple[int, int]] = []
        result = flat_field_calibration_run(
            screenshot_provider=lambda: self.image.copy(),
            click_provider=lambda x, y: clicks.append((x, y)),
            stage_components_path=self.stage_components,
            action_components_path=self.action_components,
            execute=False,
        )
        self.assertEqual("dry_run", result["status"])
        self.assertEqual("Flat-Field Calibration Run", result["component_name"])
        self.assertEqual("flat_field_calibration_run", result["action"])
        self.assertEqual((676, 673), tuple(result["target_center_px"]))
        self.assertFalse(result["clicked"])
        self.assertEqual([], clicks)

    def test_execute_dispatches_exactly_one_click(self) -> None:
        clicks: list[tuple[int, int]] = []
        result = flat_field_calibration_run(
            screenshot_provider=lambda: self.image.copy(),
            click_provider=lambda x, y: clicks.append((x, y)),
            stage_components_path=self.stage_components,
            action_components_path=self.action_components,
            execute=True,
        )
        self.assertEqual("success", result["status"])
        self.assertTrue(result["clicked"])
        self.assertEqual([(676, 673)], clicks)

    def test_action_is_blocked_outside_detector_setup(self) -> None:
        clicks: list[tuple[int, int]] = []
        image = _image_with_live_points_selected(self.image, self.stage_profile)
        result = flat_field_calibration_run(
            screenshot_provider=lambda: image,
            click_provider=lambda x, y: clicks.append((x, y)),
            stage_components_path=self.stage_components,
            action_components_path=self.action_components,
            execute=True,
        )
        self.assertEqual("blocked", result["status"])
        self.assertFalse(result["clicked"])
        self.assertEqual([], clicks)
        self.assertEqual("live_points_inspection", result["precondition"]["detected_stage"])

    def test_semantically_named_function_call_is_registered(self) -> None:
        clicks: list[tuple[int, int]] = []
        registry = register_xtalview_flat_field_calibration_run_tool(
            ToolRegistry(),
            screenshot_provider=lambda: self.image.copy(),
            click_provider=lambda x, y: clicks.append((x, y)),
            stage_components_path=self.stage_components,
            action_components_path=self.action_components,
        )
        prompt = registry.prompt_tools()
        self.assertEqual(
            [FLAT_FIELD_CALIBRATION_RUN_TOOL_NAME],
            [item["name"] for item in prompt],
        )
        self.assertNotIn("001", FLAT_FIELD_CALIBRATION_RUN_TOOL_NAME)
        self.assertEqual({}, prompt[0]["input_schema"]["properties"])
        result = registry.invoke(FLAT_FIELD_CALIBRATION_RUN_TOOL_NAME, {})
        self.assertTrue(result["clicked"])
        self.assertEqual([(676, 673)], clicks)

    def test_independent_script_exposes_semantically_named_function(self) -> None:
        result = flat_field_calibration_run(
            screenshot_provider=lambda: self.image.copy(),
            stage_components_path=self.stage_components,
            action_components_path=self.action_components,
            execute=False,
        )
        self.assertEqual("dry_run", result["status"])
        self.assertFalse(result["clicked"])


def _image_with_live_points_selected(image: np.ndarray, profile: dict) -> np.ndarray:
    changed = image.copy()
    colors = {
        "detector_setup": (81, 70, 48),
        "live_points_inspection": (255, 200, 46),
    }
    width, height = profile["reference_size_px"]
    for stage_id, color in colors.items():
        left, top, right, bottom = profile["tabs"][stage_id]["bbox_norm"]
        bbox = (
            int(round(left * width)),
            int(round(top * height)),
            int(round(right * width)),
            int(round(bottom * height)),
        )
        cv2.rectangle(changed, (bbox[0], bbox[1]), (bbox[2] - 1, bbox[3] - 1), color, -1)
    return changed


def _read_bgr(path: Path) -> np.ndarray:
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise OSError(path)
    return image
