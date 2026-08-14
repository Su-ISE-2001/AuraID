from __future__ import annotations

import importlib
import unittest
from pathlib import Path

import cv2
import numpy as np

from ebsd_agent.observations import (
    OcrToken,
    RapidOcrReader,
    analyze_ang_save_dialog,
    analyze_export_menu_option,
    analyze_export_success_dialog,
    load_file_export_profile,
    locate_file_menu,
    read_hdf5_save_location,
    validate_export_base_name,
)
from ebsd_agent.registry import ToolRegistry
from ebsd_agent.tools.file_export import (
    ACKNOWLEDGE_EXPORT_SUCCESS_TOOL_NAME,
    DEFAULT_XTALVIEW_ANG_EXPORT_COMPONENTS,
    DEFAULT_XTALVIEW_EXPORT_SUCCESS_COMPONENTS,
    DEFAULT_XTALVIEW_FILE_EXPORT_COMPONENTS,
    DEFAULT_XTALVIEW_HDF5_EXPORT_COMPONENTS,
    READ_HDF5_SAVE_LOCATION_AND_CONFIRM_TOOL_NAME,
    SAVE_ANG_USING_HDF5_FILENAME_TOOL_NAME,
    SELECT_EXPORT_ANG_TOOL_NAME,
    SELECT_EXPORT_HDF5_TOOL_NAME,
    acknowledge_export_success,
    read_hdf5_save_location_and_confirm,
    register_xtalview_file_export_tools,
    save_ang_using_hdf5_filename,
    select_export_ang,
    select_export_hdf5,
)


class XtalViewFileExportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.package_root = Path(__file__).resolve().parents[1]
        input_root = cls.package_root / "fixtures"
        cls.file_image = _read_bgr(input_root / "EBSD_interface_MapAcquisition_File.png")
        cls.hdf5_image = _read_bgr(input_root / "EBSD_interface_MapAcquisition_File_HDF5.png")
        cls.ang_image = _read_bgr(input_root / "EBSD_interface_MapAcquisition_File_ANG.png")
        cls.ok_image = _read_bgr(input_root / "EBSD_interface_MapAcquisition_File_Save_OK.png")
        cls.profile = load_file_export_profile(
            DEFAULT_XTALVIEW_FILE_EXPORT_COMPONENTS,
            DEFAULT_XTALVIEW_ANG_EXPORT_COMPONENTS,
            DEFAULT_XTALVIEW_HDF5_EXPORT_COMPONENTS,
            DEFAULT_XTALVIEW_EXPORT_SUCCESS_COMPONENTS,
        )

    def test_real_ocr_reads_unlabelled_file_and_hdf5_save_location(self) -> None:
        reader = RapidOcrReader()
        file_menu = locate_file_menu(self.file_image, self.profile, reader)
        self.assertEqual((22, 53), file_menu.center_px)

        readout = read_hdf5_save_location(self.hdf5_image, self.profile, reader)
        self.assertTrue(readout.save_location.casefold().endswith(".tfs.hdf5"))
        self.assertTrue(readout.file_name_without_extension.casefold().endswith(".tfs"))
        self.assertFalse(readout.file_name_without_extension.casefold().endswith(".hdf5"))

        self.assertTrue(analyze_ang_save_dialog(self.ang_image, self.profile, reader).is_ang_save_dialog)
        success = analyze_export_success_dialog(self.ok_image, self.profile, "ang", reader)
        self.assertTrue(success.is_success)

    def test_unhovered_export_options_are_not_selected(self) -> None:
        for fmt in ("hdf5", "ang"):
            with self.subTest(export_format=fmt):
                row = analyze_export_menu_option(
                    self.file_image,
                    self.profile,
                    fmt,
                    RapidOcrReader(),
                )
                self.assertFalse(row.is_selected)
                self.assertLess(row.blue_ratio, 0.10)

    def test_hdf5_selection_requires_file_hover_then_blue_option_then_click(self) -> None:
        state = {"image": self.file_image.copy()}
        events: list[tuple] = []

        def hover(x: int, y: int) -> None:
            events.append(("hover", x, y))
            if (x, y) == (85, 181):
                _paint_blue_hover(state["image"], (22, 171, 149, 191))

        result = select_export_hdf5(
            screenshot_provider=lambda: state["image"].copy(),
            hover_provider=hover,
            click_provider=lambda x, y: events.append(("click", x, y)),
            ocr_provider=_file_menu_ocr("hdf5"),
            wait_provider=lambda value: events.append(("wait", value)),
            execute=True,
        )
        self.assertEqual("success", result["status"])
        self.assertEqual(
            [
                ("hover", 22, 53),
                ("wait", 0.5),
                ("hover", 85, 181),
                ("wait", 0.5),
                ("click", 85, 181),
                ("wait", 0.5),
            ],
            events,
        )
        self.assertTrue(result["menu_observation"]["is_selected"])

    def test_ang_selection_uses_its_own_semantic_target(self) -> None:
        state = {"image": self.file_image.copy()}
        clicks: list[tuple[int, int]] = []

        def hover(x: int, y: int) -> None:
            if (x, y) == (86, 130):
                _paint_blue_hover(state["image"], (24, 121, 149, 139))

        result = select_export_ang(
            screenshot_provider=lambda: state["image"].copy(),
            hover_provider=hover,
            click_provider=lambda x, y: clicks.append((x, y)),
            ocr_provider=_file_menu_ocr("ang"),
            wait_provider=lambda _value: None,
            execute=True,
        )
        self.assertEqual("success", result["status"])
        self.assertEqual([(86, 130)], clicks)

    def test_hdf5_path_is_copied_before_confirm_click(self) -> None:
        events: list[tuple] = []
        result = read_hdf5_save_location_and_confirm(
            screenshot_provider=lambda: self.hdf5_image.copy(),
            copy_provider=lambda value: events.append(("copy", value)),
            click_provider=lambda x, y: events.append(("click", x, y)),
            ocr_provider=RapidOcrReader(),
            execute=True,
        )
        self.assertEqual("success", result["status"])
        self.assertEqual("copy", events[0][0])
        self.assertTrue(events[0][1].casefold().endswith(".hdf5"))
        self.assertEqual(("click", 1183, 683), events[1])
        self.assertTrue(result["copied"])

    def test_ang_pastes_hdf5_stem_without_final_extension_then_saves(self) -> None:
        state = {"name": ""}
        events: list[tuple] = []

        def paste(x: int, y: int, value: str) -> None:
            events.append(("paste", x, y, value))
            state["name"] = value

        result = save_ang_using_hdf5_filename(
            r"D:\exports\sample.tfs.hdf5",
            screenshot_provider=lambda: self.ang_image.copy(),
            paste_provider=paste,
            click_provider=lambda x, y: events.append(("click", x, y)),
            ocr_provider=_ang_dialog_ocr(state),
            wait_provider=lambda value: events.append(("wait", value)),
            execute=True,
        )
        self.assertEqual("success", result["status"])
        self.assertEqual("sample.tfs", result["file_name_without_extension"])
        self.assertEqual("sample.tfs.ang", result["ang_output_file_name"])
        self.assertEqual(
            [
                ("paste", 288, 470, "sample.tfs"),
                ("wait", 0.5),
                ("click", 791, 564),
            ],
            events,
        )

    def test_invalid_or_mismatched_ang_name_never_clicks_save(self) -> None:
        with self.assertRaises(ValueError):
            validate_export_base_name("folder\\sample")
        with self.assertRaises(ValueError):
            save_ang_using_hdf5_filename(
                "relative.hdf5",
                screenshot_provider=lambda: self.ang_image.copy(),
                execute=False,
            )

        clicks: list[tuple[int, int]] = []
        state = {"name": "wrong-name"}
        result = save_ang_using_hdf5_filename(
            r"D:\exports\sample.hdf5",
            screenshot_provider=lambda: self.ang_image.copy(),
            paste_provider=lambda _x, _y, _value: None,
            click_provider=lambda x, y: clicks.append((x, y)),
            ocr_provider=_ang_dialog_ocr(state),
            wait_provider=lambda _value: None,
            execute=True,
        )
        self.assertEqual("blocked", result["status"])
        self.assertEqual([], clicks)

    def test_success_dialog_is_verified_before_shared_ok_click(self) -> None:
        clicks: list[tuple[int, int]] = []
        result = acknowledge_export_success(
            "ang",
            screenshot_provider=lambda: self.ok_image.copy(),
            click_provider=lambda x, y: clicks.append((x, y)),
            ocr_provider=RapidOcrReader(),
            execute=True,
        )
        self.assertEqual("success", result["status"])
        self.assertEqual([(1086, 658)], clicks)

        wrong_format = acknowledge_export_success(
            "hdf5",
            screenshot_provider=lambda: self.ok_image.copy(),
            click_provider=lambda _x, _y: self.fail("must not click"),
            ocr_provider=RapidOcrReader(),
            wait_provider=lambda _seconds: None,
            execute=True,
            dialog_timeout_s=0,
        )
        self.assertEqual("blocked", wrong_format["status"])

    def test_success_acknowledgement_polls_until_dialog_appears(self) -> None:
        state = {"screenshots": 0}
        waits: list[float] = []
        clicks: list[tuple[int, int]] = []

        def screenshot() -> np.ndarray:
            state["screenshots"] += 1
            return (self.file_image if state["screenshots"] == 1 else self.ok_image).copy()

        def ocr(_roi: np.ndarray, _scale: float) -> list[OcrToken]:
            if state["screenshots"] == 1:
                return []
            return [
                OcrToken(r"Successfully exported to D:\exports\sample.ang", 0.99, (10, 20, 300, 40)),
                OcrToken("OK", 0.99, (200, 80, 230, 100)),
            ]

        result = acknowledge_export_success(
            "ang",
            screenshot_provider=screenshot,
            click_provider=lambda x, y: clicks.append((x, y)),
            ocr_provider=ocr,
            wait_provider=lambda seconds: waits.append(seconds),
            dialog_poll_interval_s=1,
            dialog_timeout_s=3,
            execute=True,
        )
        self.assertEqual("success", result["status"])
        self.assertEqual(2, result["observation_polls"])
        self.assertEqual([1], waits)
        self.assertEqual([(1086, 658)], clicks)

    def test_registry_and_independent_scripts_are_semantic(self) -> None:
        registry = register_xtalview_file_export_tools(
            ToolRegistry(),
            screenshot_provider=lambda: self.file_image.copy(),
            hover_provider=lambda _x, _y: None,
            click_provider=lambda _x, _y: None,
            copy_provider=lambda _value: None,
            paste_provider=lambda _x, _y, _value: None,
            ocr_provider=_file_menu_ocr("hdf5"),
            wait_provider=lambda _value: None,
        )
        names = {row["name"] for row in registry.prompt_tools()}
        self.assertEqual(
            {
                SELECT_EXPORT_HDF5_TOOL_NAME,
                READ_HDF5_SAVE_LOCATION_AND_CONFIRM_TOOL_NAME,
                ACKNOWLEDGE_EXPORT_SUCCESS_TOOL_NAME,
                SELECT_EXPORT_ANG_TOOL_NAME,
                SAVE_ANG_USING_HDF5_FILENAME_TOOL_NAME,
            },
            names,
        )
        self.assertTrue(all("ui_" not in name for name in names))
        module = importlib.import_module("ebsd_agent.tools.file_export")
        for function_name in (
            "select_export_hdf5",
            "read_hdf5_save_location_and_confirm",
            "acknowledge_export_success",
            "select_export_ang",
            "save_ang_using_hdf5_filename",
        ):
            with self.subTest(function=function_name):
                self.assertTrue(callable(getattr(module, function_name)))


def _file_menu_ocr(export_format: str):
    def provider(roi: np.ndarray, _scale: float) -> list[OcrToken]:
        if roi.shape[1] >= 300:
            return [OcrToken("File", 0.99, (11, 14, 32, 28))]
        text = "Export as HDF5..." if export_format == "hdf5" else "Export as ANG..."
        return [OcrToken(text, 0.99, (2, 2, roi.shape[1] - 2, roi.shape[0] - 2))]

    return provider


def _ang_dialog_ocr(state: dict[str, str]):
    def provider(roi: np.ndarray, _scale: float) -> list[OcrToken]:
        if roi.shape[1] >= 500:
            return [
                OcrToken("Exporting the project to ANG file", 0.99, (20, 10, 240, 30)),
                OcrToken("File name:", 0.99, (20, 450, 100, 470)),
                OcrToken("ANG files (*.ang)", 0.99, (20, 480, 160, 500)),
                OcrToken("Save", 0.99, (760, 550, 820, 575)),
            ]
        return [] if not state["name"] else [OcrToken(state["name"], 0.99, (1, 1, 180, 18))]

    return provider


def _paint_blue_hover(image: np.ndarray, bbox: tuple[int, int, int, int]) -> None:
    left, top, right, bottom = bbox
    image[top:bottom, left:right] = (255, 200, 46)
    image[top + 2 : bottom - 2, left + 5 : left + 18] = (255, 255, 255)


def _read_bgr(path: Path) -> np.ndarray:
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise OSError(path)
    return image


if __name__ == "__main__":
    unittest.main()
