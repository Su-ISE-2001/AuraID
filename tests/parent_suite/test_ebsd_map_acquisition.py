from __future__ import annotations

import importlib
import json
import unittest
from pathlib import Path

import cv2
import numpy as np

from ebsd_agent.observations import (
    OcrToken,
    RapidOcrReader,
    analyze_full_screen_map_option,
    analyze_selection_control,
    format_step_size_entry,
    load_map_acquisition_profile,
    read_map_acquisition_readout,
)
from ebsd_agent.registry import ToolRegistry
from ebsd_agent.tools.map_acquisition import (
    ADJUST_MAP_STEP_SIZE_TOOL_NAME,
    DEFAULT_XTALVIEW_MAP_ACQUISITION_COMPONENTS,
    ENABLE_FIXED_MAP_SIZE_TOOL_NAME,
    ENABLE_RETRACT_AFTER_ACQUISITION_TOOL_NAME,
    READ_MAP_ACQUISITION_INFO_TOOL_NAME,
    SELECT_FULL_SCREEN_MAP_TOOL_NAME,
    START_MAP_ACQUISITION_TOOL_NAME,
    adjust_map_step_size_for_time,
    enable_fixed_map_size,
    enable_retract_ebsd_detector_after_acquisition,
    recommend_step_size_candidate,
    register_xtalview_map_acquisition_tools,
    select_full_screen_map,
    start_map_acquisition,
)


class XtalViewMapAcquisitionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.package_root = Path(__file__).resolve().parents[1]
        cls.image = _read_bgr(cls.package_root / "fixtures" / "EBSD_interface_MapAcquisition.png")
        cls.profile = load_map_acquisition_profile(DEFAULT_XTALVIEW_MAP_ACQUISITION_COMPONENTS)

    def test_reextracted_profile_has_exact_seven_semantic_names(self) -> None:
        payload = json.loads(
            Path(DEFAULT_XTALVIEW_MAP_ACQUISITION_COMPONENTS).read_text(encoding="utf-8")
        )
        self.assertEqual(7, payload["component_count"])
        self.assertEqual(
            [
                "Map Acquisition fixed right-click position",
                "Full-screen map",
                "Fixed Map Size",
                "Step Size",
                "Retract EBSD Detector After Acquisition",
                "Map Acquisition info",
                "Map Acquisition Start",
            ],
            [row["name"] for row in payload["components"]],
        )

    def test_real_ocr_and_visual_readers_match_fixture(self) -> None:
        reader = RapidOcrReader()
        menu = analyze_full_screen_map_option(self.image, self.profile, reader)
        self.assertTrue(menu.is_selected)
        self.assertGreater(menu.blue_ratio, 0.45)
        self.assertGreater(menu.white_ratio, 0.05)

        readout = read_map_acquisition_readout(self.image, self.profile, reader)
        self.assertEqual(1457, readout.total_acquisition_time_s)
        self.assertAlmostEqual(275.61, readout.step_size_nm, places=2)
        self.assertEqual("nm", readout.step_size_unit)

        for name in ("Fixed Map Size", "Retract EBSD Detector After Acquisition"):
            with self.subTest(component=name):
                self.assertFalse(analyze_selection_control(self.image, self.profile, name).is_checked)

    def test_full_screen_action_has_required_right_click_hover_verify_click_order(self) -> None:
        events: list[tuple] = []
        result = select_full_screen_map(
            screenshot_provider=lambda: self.image.copy(),
            right_click_provider=lambda x, y: events.append(("right", x, y)),
            hover_provider=lambda x, y: events.append(("hover", x, y)),
            click_provider=lambda x, y: events.append(("left", x, y)),
            ocr_provider=RapidOcrReader(),
            wait_provider=lambda seconds: events.append(("wait", seconds)),
            execute=True,
        )
        self.assertEqual("success", result["status"])
        self.assertEqual(
            [
                ("right", 410, 379),
                ("wait", 0.5),
                ("hover", 487, 419),
                ("wait", 0.5),
                ("left", 487, 419),
            ],
            events,
        )

    def test_fixed_map_size_click_is_verified_from_fresh_screenshot(self) -> None:
        state = {"image": self.image.copy()}
        clicks: list[tuple[int, int]] = []

        def click(x: int, y: int) -> None:
            clicks.append((x, y))
            cv2.circle(state["image"], (x, y), 4, (255, 200, 46), -1)

        result = enable_fixed_map_size(
            screenshot_provider=lambda: state["image"].copy(),
            click_provider=click,
            wait_provider=lambda _seconds: None,
            execute=True,
        )
        self.assertEqual("success", result["status"])
        self.assertEqual([(1081, 686)], clicks)
        self.assertTrue(result["is_checked"])
        self.assertTrue(result["after"]["is_checked"])

    def test_unit_aware_feedback_adjusts_275_nm_to_500_nm(self) -> None:
        state = {"time": "00:24:17", "step": 275.61, "unit": "nm"}
        entries: list[tuple[int, int, str]] = []

        def ocr(roi: np.ndarray, _scale: float) -> list[OcrToken]:
            if roi.shape[0] >= 40:
                return [OcrToken(f"Total Acquisition Time: {state['time']}", 0.99, (0, 0, 220, 20))]
            return [OcrToken(f"{state['step']} {state['unit']}", 0.99, (0, 0, 90, 20))]

        def enter(x: int, y: int, text: str) -> None:
            entries.append((x, y, text))
            state.update(time="00:07:30", step=500.0)

        result = adjust_map_step_size_for_time(
            screenshot_provider=lambda: self.image.copy(),
            text_entry_provider=enter,
            ocr_provider=ocr,
            wait_provider=lambda _seconds: None,
            execute=True,
        )
        self.assertEqual("success", result["status"])
        self.assertEqual([(923, 814, "500")], entries)
        self.assertEqual(450, result["final_readout"]["total_acquisition_time_s"])
        self.assertEqual(500.0, result["final_readout"]["step_size_nm"])
        self.assertEqual("0.5", format_step_size_entry(500, "μm"))
        self.assertEqual(500.0, recommend_step_size_candidate(1457, 275.61))
        self.assertEqual(200.0, recommend_step_size_candidate(120, 500.0))

    def test_retract_is_idempotently_enabled_and_verified(self) -> None:
        state = {"image": self.image.copy()}
        clicks: list[tuple[int, int]] = []

        def click(x: int, y: int) -> None:
            clicks.append((x, y))
            cv2.rectangle(state["image"], (x - 4, y - 4), (x + 4, y + 4), (255, 200, 46), -1)

        result = enable_retract_ebsd_detector_after_acquisition(
            screenshot_provider=lambda: state["image"].copy(),
            click_provider=click,
            wait_provider=lambda _seconds: None,
            execute=True,
        )
        self.assertEqual("success", result["status"])
        self.assertEqual([(1281, 878)], clicks)
        self.assertTrue(result["is_checked"])

    def test_start_is_blocked_on_fixture_then_passes_all_fresh_gates(self) -> None:
        blocked = start_map_acquisition(
            screenshot_provider=lambda: self.image.copy(),
            ocr_provider=RapidOcrReader(),
            click_provider=lambda _x, _y: self.fail("must not click"),
            execute=True,
        )
        self.assertEqual("blocked", blocked["status"])
        self.assertEqual("total_acquisition_time_outside_hard_start_range", blocked["reason"])

        ready = self.image.copy()
        cv2.rectangle(ready, (1277, 874), (1285, 882), (255, 200, 46), -1)
        clicks: list[tuple[int, int]] = []
        result = start_map_acquisition(
            screenshot_provider=lambda: ready.copy(),
            ocr_provider=_fixed_map_ocr("00:08:00", "500 nm"),
            click_provider=lambda x, y: clicks.append((x, y)),
            execute=True,
        )
        self.assertEqual("success", result["status"])
        self.assertEqual([(1416, 935)], clicks)
        self.assertTrue(result["retract_after_acquisition"]["is_checked"])
        self.assertFalse(result["processing"]["is_processing"])

    def test_registry_and_scripts_use_semantic_names(self) -> None:
        registry = register_xtalview_map_acquisition_tools(
            ToolRegistry(),
            screenshot_provider=lambda: self.image.copy(),
            click_provider=lambda _x, _y: None,
            right_click_provider=lambda _x, _y: None,
            hover_provider=lambda _x, _y: None,
            text_entry_provider=lambda _x, _y, _value: None,
            ocr_provider=_fixed_map_ocr("00:08:00", "500 nm"),
            wait_provider=lambda _seconds: None,
        )
        names = {row["name"] for row in registry.prompt_tools()}
        self.assertEqual(
            {
                SELECT_FULL_SCREEN_MAP_TOOL_NAME,
                ENABLE_FIXED_MAP_SIZE_TOOL_NAME,
                READ_MAP_ACQUISITION_INFO_TOOL_NAME,
                ADJUST_MAP_STEP_SIZE_TOOL_NAME,
                ENABLE_RETRACT_AFTER_ACQUISITION_TOOL_NAME,
                START_MAP_ACQUISITION_TOOL_NAME,
            },
            names,
        )
        self.assertTrue(all("ui_" not in name for name in names))
        module = importlib.import_module("ebsd_agent.tools.map_acquisition")
        functions = (
            "select_full_screen_map",
            "enable_fixed_map_size",
            "read_map_acquisition_info",
            "adjust_map_step_size_for_time",
            "enable_retract_ebsd_detector_after_acquisition",
            "start_map_acquisition",
        )
        for function_name in functions:
            with self.subTest(function=function_name):
                self.assertTrue(callable(getattr(module, function_name)))


def _fixed_map_ocr(time_text: str, step_text: str):
    def provider(roi: np.ndarray, _scale: float) -> list[OcrToken]:
        if roi.shape[0] >= 40:
            return [OcrToken(f"Total Acquisition Time: {time_text}", 0.99, (0, 0, 220, 20))]
        return [OcrToken(step_text, 0.99, (0, 0, 90, 20))]

    return provider


def _read_bgr(path: Path) -> np.ndarray:
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise OSError(path)
    return image


if __name__ == "__main__":
    unittest.main()
