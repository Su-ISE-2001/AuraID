from __future__ import annotations

import unittest
from pathlib import Path

import cv2
import numpy as np

from ebsd_agent.observations import OcrToken, RapidOcrReader
from ebsd_agent.registry import ToolRegistry
from ebsd_agent.tools.live_points import (
    ADD_PHASES_TOOL_NAME,
    ADD_TO_ACTIVE_PHASES_TOOL_NAME,
    ASSESS_IQ_GATE_TOOL_NAME,
    CLOSE_ADD_PHASES_TOOL_NAME,
    COLLECT_FIVE_POINT_IQ_TOOL_NAME,
    SELECT_PHASES_TOOL_NAME,
    SINGLE_PATTERN_ACQUISITION_TOOL_NAME,
    add_phases,
    add_to_active_phases,
    assess_index_quality_gate,
    close_add_phases,
    collect_five_point_index_quality,
    register_xtalview_live_points_tools,
    select_phases,
    single_pattern_acquisition,
)


class XtalViewLivePointsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.package_root = Path(__file__).resolve().parents[1]
        input_root = cls.package_root / "fixtures"
        cls.live = _read_bgr(input_root / "EBSD_interface_LivePointsInspection.png")
        cls.dialog = _read_bgr(
            input_root / "EBSD_interface_LivePointsInspection_Add_Phases.png"
        )

    def test_four_semantic_click_actions_resolve_expected_centers(self) -> None:
        cases = (
            (add_phases, self.live, (1520, 131), ADD_PHASES_TOOL_NAME),
            (add_to_active_phases, self.dialog, (393, 926), ADD_TO_ACTIVE_PHASES_TOOL_NAME),
            (close_add_phases, self.dialog, (1572, 946), CLOSE_ADD_PHASES_TOOL_NAME),
            (single_pattern_acquisition, self.live, (740, 136), SINGLE_PATTERN_ACQUISITION_TOOL_NAME),
        )
        for action, image, expected, function_name in cases:
            with self.subTest(function=function_name):
                clicks: list[tuple[int, int]] = []
                result = action(
                    screenshot_provider=lambda image=image: image.copy(),
                    click_provider=lambda x, y: clicks.append((x, y)),
                    execute=True,
                )
                self.assertEqual("success", result["status"])
                self.assertEqual(function_name, result["function"])
                self.assertEqual(expected, tuple(result["target_center_px"]))
                self.assertEqual([expected], clicks)

    def test_click_actions_are_blocked_outside_live_points_stage(self) -> None:
        detector = _read_bgr(
            self.package_root
            / "fixtures"
            / "EBSD_interface_DetectorSetup.png"
        )
        clicks: list[tuple[int, int]] = []
        result = add_phases(
            screenshot_provider=lambda: detector,
            click_provider=lambda x, y: clicks.append((x, y)),
            execute=True,
        )
        self.assertEqual("blocked", result["status"])
        self.assertEqual([], clicks)

    def test_real_ocr_finds_ni_and_full_nickel_name(self) -> None:
        reader = RapidOcrReader()
        for target in ("Ni", "Nickel (Fm3m)"):
            with self.subTest(target=target):
                result = select_phases(
                    [target],
                    screenshot_provider=lambda: self.dialog.copy(),
                    ocr_provider=reader,
                    execute=False,
                )
                self.assertEqual("dry_run", result["status"])
                self.assertEqual(1, len(result["visible_matches"][target]))
                self.assertEqual("Nickel (Fm3m)", result["visible_matches"][target][0]["name"])

    def test_real_ocr_rejects_ambiguous_fe_formula(self) -> None:
        result = select_phases(
            ["Fe"],
            screenshot_provider=lambda: self.dialog.copy(),
            ocr_provider=RapidOcrReader(),
            execute=False,
        )
        self.assertEqual(2, len(result["visible_matches"]["Fe"]))

    def test_static_catalog_execute_selects_multiple_phases_with_ctrl_preservation(self) -> None:
        calls: list[tuple[int, int, bool]] = []
        scrolls: list[int] = []
        result = select_phases(
            ["Au", "Ni"],
            screenshot_provider=lambda: self.dialog.copy(),
            phase_click_provider=lambda x, y, preserve: calls.append((x, y, preserve)),
            scroll_provider=lambda x, y, delta: scrolls.append(delta),
            ocr_provider=RapidOcrReader(),
            wait_provider=lambda _seconds: None,
            execute=True,
        )
        self.assertEqual("success", result["status"])
        self.assertEqual(["Au", "Ni"], result["selected_phases"])
        self.assertEqual(2, len(calls))
        self.assertFalse(calls[0][2])
        self.assertTrue(calls[1][2])
        self.assertTrue(any(delta < 0 for delta in scrolls))

    def test_scroll_scan_finds_target_on_later_page(self) -> None:
        scanner = _PagedCatalog(self.dialog)
        clicks: list[tuple[int, int, bool]] = []
        result = select_phases(
            ["Zn"],
            screenshot_provider=scanner.screenshot,
            phase_click_provider=lambda x, y, preserve: clicks.append((x, y, preserve)),
            scroll_provider=scanner.scroll,
            ocr_provider=scanner.ocr,
            wait_provider=lambda _seconds: None,
            execute=True,
            max_scrolls=6,
        )
        self.assertEqual("success", result["status"])
        self.assertEqual(["Zn"], result["selected_phases"])
        self.assertEqual(1, len(clicks))
        self.assertTrue(result["reached_bottom"])

    def test_missing_phase_stops_after_catalog_bottom_without_clicking(self) -> None:
        scanner = _PagedCatalog(self.dialog)
        clicks: list[tuple[int, int, bool]] = []
        result = select_phases(
            ["Unobtainium"],
            screenshot_provider=scanner.screenshot,
            phase_click_provider=lambda x, y, preserve: clicks.append((x, y, preserve)),
            scroll_provider=scanner.scroll,
            ocr_provider=scanner.ocr,
            wait_provider=lambda _seconds: None,
            execute=True,
            max_scrolls=6,
        )
        self.assertEqual("blocked", result["status"])
        self.assertEqual("requested_phases_not_found", result["reason"])
        self.assertEqual(["Unobtainium"], result["missing"])
        self.assertEqual([], clicks)

    def test_five_point_collection_uses_expected_order_and_strict_gate(self) -> None:
        clicks: list[tuple[int, int]] = []
        result = collect_five_point_index_quality(
            screenshot_provider=lambda: self.live.copy(),
            click_provider=lambda x, y: clicks.append((x, y)),
            ocr_provider=RapidOcrReader(),
            wait_provider=lambda _seconds: None,
        )
        self.assertEqual(
            [(208, 240), (579, 240), (208, 485), (579, 485), (394, 362)],
            clicks,
        )
        self.assertEqual([32.7] * 5, result["values"])
        self.assertEqual(32.7, result["mean_index_quality"])
        self.assertTrue(result["passed"])

        equal = assess_index_quality_gate([25, 25, 25, 25, 25])
        self.assertFalse(equal["passed"])
        self.assertEqual("mean_at_or_below_threshold", equal["reason"])

        incomplete = assess_index_quality_gate([30, 30, 30, 30])
        self.assertFalse(incomplete["passed"])
        self.assertIsNone(incomplete["mean_index_quality"])

    def test_live_points_tools_are_registered_with_semantic_names(self) -> None:
        registry = register_xtalview_live_points_tools(
            ToolRegistry(),
            screenshot_provider=lambda: self.live.copy(),
            click_provider=lambda _x, _y: None,
            phase_click_provider=lambda _x, _y, _ctrl: None,
            scroll_provider=lambda _x, _y, _delta: None,
            ocr_provider=lambda _image, _scale: [],
            wait_provider=lambda _seconds: None,
        )
        names = {item["name"] for item in registry.prompt_tools()}
        self.assertEqual(
            {
                ADD_PHASES_TOOL_NAME,
                SELECT_PHASES_TOOL_NAME,
                ADD_TO_ACTIVE_PHASES_TOOL_NAME,
                CLOSE_ADD_PHASES_TOOL_NAME,
                SINGLE_PATTERN_ACQUISITION_TOOL_NAME,
                COLLECT_FIVE_POINT_IQ_TOOL_NAME,
                ASSESS_IQ_GATE_TOOL_NAME,
            },
            names,
        )
        self.assertTrue(all("ui_" not in name for name in names))


class _PagedCatalog:
    def __init__(self, image: np.ndarray) -> None:
        self.image = image
        self.page = 0

    def screenshot(self) -> np.ndarray:
        changed = self.image.copy()
        # Change one harmless pixel inside the catalog so scroll-state image
        # comparison sees page transitions in this deterministic mock.
        changed[500, 500] = (self.page, self.page, self.page)
        return changed

    def scroll(self, _x: int, _y: int, delta: int) -> None:
        if delta > 0:
            self.page = 0
        elif self.page < 1:
            self.page = 1

    def ocr(self, _roi: np.ndarray, _scale: float) -> list[OcrToken]:
        if self.page == 0:
            return _phase_tokens("Nickel (Fm3m)", "Ni")
        return _phase_tokens("Zinc (P63/mmc)", "Zn")


def _phase_tokens(name: str, formula: str) -> list[OcrToken]:
    return [
        OcrToken(name, 0.99, (61, 210, 180, 230)),
        OcrToken(formula, 0.99, (250, 210, 280, 230)),
    ]


def _read_bgr(path: Path) -> np.ndarray:
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise OSError(path)
    return image
