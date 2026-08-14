from __future__ import annotations

import unittest
from pathlib import Path

import cv2
import numpy as np

from ebsd_agent.observations import load_xtalview_stage_profile
from ebsd_agent.profiles import profile_path
from ebsd_agent.registry import ToolRegistry
from ebsd_agent.tools.runtime import (
    ACQUIRE_NEW_IMAGE_TOOL_NAME,
    acquire_new_image,
    register_xtalview_acquire_new_image_tool,
)


class XtalViewAcquireNewImageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.components = profile_path("EBSD_interface_DetectorSetup_components.json")
        cls.fixture = Path(__file__).resolve().parents[1] / "fixtures" / "EBSD_interface_DetectorSetup.png"
        cls.image = _read_bgr(cls.fixture)
        cls.profile = load_xtalview_stage_profile(cls.components)

    def test_dry_run_resolves_named_control_without_clicking(self) -> None:
        clicks: list[tuple[int, int]] = []
        result = acquire_new_image(
            screenshot_provider=lambda: self.image.copy(),
            click_provider=lambda x, y: clicks.append((x, y)),
            components_path=self.components,
            execute=False,
        )
        self.assertEqual("dry_run", result["status"])
        self.assertEqual("acquire new image", result["component_name"])
        self.assertEqual("acquire_new_image", result["action"])
        self.assertEqual((741, 224), tuple(result["target_center_px"]))
        self.assertFalse(result["clicked"])
        self.assertEqual([], clicks)

    def test_execute_dispatches_exactly_one_click(self) -> None:
        clicks: list[tuple[int, int]] = []
        result = acquire_new_image(
            screenshot_provider=lambda: self.image.copy(),
            click_provider=lambda x, y: clicks.append((x, y)),
            components_path=self.components,
            execute=True,
        )
        self.assertEqual("success", result["status"])
        self.assertTrue(result["clicked"])
        self.assertEqual([(741, 224)], clicks)

    def test_action_is_blocked_outside_detector_setup(self) -> None:
        clicks: list[tuple[int, int]] = []
        image = _image_with_live_points_selected(self.image, self.profile)
        result = acquire_new_image(
            screenshot_provider=lambda: image,
            click_provider=lambda x, y: clicks.append((x, y)),
            components_path=self.components,
            execute=True,
        )
        self.assertEqual("blocked", result["status"])
        self.assertFalse(result["clicked"])
        self.assertEqual([], clicks)
        self.assertEqual("live_points_inspection", result["precondition"]["detected_stage"])

    def test_semantically_named_function_call_is_registered(self) -> None:
        clicks: list[tuple[int, int]] = []
        registry = register_xtalview_acquire_new_image_tool(
            ToolRegistry(),
            screenshot_provider=lambda: self.image.copy(),
            click_provider=lambda x, y: clicks.append((x, y)),
            components_path=self.components,
        )
        prompt = registry.prompt_tools()
        self.assertEqual([ACQUIRE_NEW_IMAGE_TOOL_NAME], [item["name"] for item in prompt])
        self.assertNotIn("011", ACQUIRE_NEW_IMAGE_TOOL_NAME)
        self.assertEqual({}, prompt[0]["input_schema"]["properties"])
        result = registry.invoke(ACQUIRE_NEW_IMAGE_TOOL_NAME, {})
        self.assertTrue(result["clicked"])
        self.assertEqual([(741, 224)], clicks)

    def test_independent_script_exposes_acquire_new_image_function(self) -> None:
        result = acquire_new_image(
            screenshot_provider=lambda: self.image.copy(),
            components_path=self.components,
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
