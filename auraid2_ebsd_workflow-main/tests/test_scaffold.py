from __future__ import annotations

import importlib
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PROJECT_ROOT.parent
SDK_ROOT = REPOSITORY_ROOT / "auraid2_workflow_sdk-main"

for path in (PROJECT_ROOT, SDK_ROOT):
    path_text = str(path)
    if path_text not in sys.path:
        sys.path.insert(0, path_text)

from auraid2_workflow_sdk import WorkflowFail  # noqa: E402


class _State:
    def __init__(self) -> None:
        self.data = {}

    def patch(self, values) -> None:
        self.data.update(values)

    def set(self, key, value) -> None:
        self.data[key] = value


class _Config:
    def __init__(self, data) -> None:
        self.data = data

    def region(self, name):
        return self.data["regions"][name]


class _ReadOnlyGui:
    def __init__(self) -> None:
        self.requested_crops = None

    def health(self):
        return {"status": "ok", "dry_run": True}

    def screenshot(self, crops=None):
        self.requested_crops = crops
        return SimpleNamespace(
            width=1920,
            height=1200,
            screenshot_path="dry-run-screen.png",
            crops={name: f"{name}.png" for name in (crops or {})},
        )


class _ForbiddenGui:
    def __getattr__(self, name):
        raise AssertionError(f"GUI must not be accessed during failed preflight: {name}")


class EbsdScaffoldTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.workspace = json.loads(
            (PROJECT_ROOT / "workspace.yaml").read_text(encoding="utf-8")
        )

    def test_workspace_entrypoint_is_importable(self) -> None:
        module_name, object_name = self.workspace["entrypoint"].split(":", 1)
        entrypoint = getattr(importlib.import_module(module_name), object_name)
        self.assertEqual("EbsdWorkflow", entrypoint.__name__)

    def test_all_annotated_components_are_preserved(self) -> None:
        controls = self.workspace["controls"]
        names = self.workspace["component_names"]
        expected_tags = [f"ui_{index:03d}" for index in range(1, 19)]
        self.assertEqual(
            expected_tags,
            [name for name in controls if name.startswith("ui_")],
        )
        self.assertEqual(expected_tags, list(names))
        self.assertTrue(
            all(len(box) == 4 and all(0.0 <= value <= 1.0 for value in box)
                for name, box in controls.items() if name.startswith("ui_"))
        )
        self.assertTrue(self.workspace["metadata"]["workflow_defined"])

    def test_every_control_is_calibrated_and_new_sources_are_recorded(self) -> None:
        controls = self.workspace["controls"]
        self.assertTrue(controls)
        self.assertEqual([], [name for name, value in controls.items() if value is None])
        self.assertTrue(
            all(
                len(box) == 4
                and box[0] < box[2]
                and box[1] < box[3]
                and all(0.0 <= value <= 1.0 for value in box)
                for box in controls.values()
            )
        )
        self.assertEqual(
            [],
            self.workspace["metadata"]["ui_calibration"]
            ["controls_requiring_new_annotations"],
        )
        self.assertIsNone(
            self.workspace["regions"]["xtal_detector_insertion_status"],
            "the remaining safety region must not be fabricated from a control",
        )
        obsolete = {
            "phase_dialog_search_input",
            "phase_dialog_first_result",
            "phase_dialog_add_to_active",
            "phase_dialog_close",
            "save_dialog_filename_input",
        }
        self.assertTrue(obsolete.isdisjoint(controls))
        expected_new_sources = {
            "../ebsd_ui_component_labeler/output/"
            "Apreo_move_to_ebsd_position_components.json",
            "../ebsd_ui_component_labeler/output/"
            "EBSD_interface_LivePointsInspection_Add_Phases_components.json",
            "../ebsd_ui_component_labeler/output/"
            "EBSD_interface_MapAcquisition_File_components.json",
            "../ebsd_ui_component_labeler/output/"
            "EBSD_interface_MapAcquisition_File_ANG_components.json",
            "../ebsd_ui_component_labeler/output/"
            "EBSD_interface_MapAcquisition_File_HDF5_components.json",
            "../ebsd_ui_component_labeler/output/"
            "EBSD_interface_MapAcquisition_File_Save_OK_components.json",
        }
        self.assertTrue(
            expected_new_sources.issubset(
                set(self.workspace["metadata"]["coordinate_sources"])
            )
        )

    def test_new_semantic_controls_match_annotated_interaction_boxes(self) -> None:
        labeler_output = REPOSITORY_ROOT / "ebsd_ui_component_labeler" / "output"
        mappings = {
            "apreo_move_to_ebsd_ok": (
                "Apreo_move_to_ebsd_position_components.json",
                "ui_001",
            ),
            "phase_dialog_main_frame": (
                "EBSD_interface_LivePointsInspection_Add_Phases_components.json",
                "ui_001",
            ),
            "phase_dialog_add_phase_button": (
                "EBSD_interface_LivePointsInspection_Add_Phases_components.json",
                "ui_002",
            ),
            "phase_dialog_close_button": (
                "EBSD_interface_LivePointsInspection_Add_Phases_components.json",
                "ui_003",
            ),
            "xtal_export_ang_menu_item": (
                "EBSD_interface_MapAcquisition_File_components.json",
                "ui_001",
            ),
            "xtal_export_hdf5_menu_item": (
                "EBSD_interface_MapAcquisition_File_components.json",
                "ui_002",
            ),
            "xtal_export_ang_filename_input": (
                "EBSD_interface_MapAcquisition_File_ANG_components.json",
                "ui_001",
            ),
            "xtal_export_ang_save_button": (
                "EBSD_interface_MapAcquisition_File_ANG_components.json",
                "ui_002",
            ),
            "xtal_export_hdf5_confirm_button": (
                "EBSD_interface_MapAcquisition_File_HDF5_components.json",
                "ui_001",
            ),
            "xtal_export_result_ok_button": (
                "EBSD_interface_MapAcquisition_File_Save_OK_components.json",
                "ui_001",
            ),
        }
        cache = {}
        for semantic_name, (filename, tag) in mappings.items():
            data = cache.setdefault(
                filename,
                json.loads((labeler_output / filename).read_text(encoding="utf-8")),
            )
            component = next(
                item for item in data["components"] if item["tag"] == tag
            )
            with self.subTest(control=semantic_name):
                self.assertEqual(
                    component["interaction_bbox_norm"],
                    self.workspace["controls"][semantic_name],
                )

    def test_semantic_regions_match_source_components(self) -> None:
        regions = self.workspace["regions"]
        controls = self.workspace["controls"]
        self.assertEqual(controls["ui_013"], regions["detector_view_1"])
        self.assertEqual(controls["ui_014"], regions["detector_view_2"])
        self.assertEqual(controls["ui_015"], regions["ebsd_parameter_panel"])
        self.assertEqual(controls["ui_017"], regions["chamber_top_view"])
        self.assertEqual(controls["ui_018"], regions["chamber_front_view"])

    def test_incomplete_config_fails_before_gui_actions(self) -> None:
        from workflows.ebsd import EbsdWorkflow

        context = SimpleNamespace(
            config=_Config(self.workspace),
            state=_State(),
            gui=_ForbiddenGui(),
        )
        with self.assertRaisesRegex(WorkflowFail, "ebsd_preflight_failed"):
            EbsdWorkflow().run(context)
        self.assertEqual("failed", context.state.data["preflight"]["status"])

    def test_smoke_only_reads_health_and_screenshots(self) -> None:
        from workflows.ebsd import EbsdWorkflow

        gui = _ReadOnlyGui()
        context = SimpleNamespace(
            config=_Config(self.workspace),
            gui=gui,
            run_dir=PROJECT_ROOT / "runs" / "dry-run-test",
            state=_State(),
        )
        result = EbsdWorkflow().smoke(context)

        self.assertEqual("success", result.status)
        self.assertEqual(
            {
                name
                for name in EbsdWorkflow.SMOKE_REGIONS
                if self.workspace["regions"].get(name) is not None
            },
            set(gui.requested_crops),
        )
        self.assertEqual(1920, result.data["screen_size"]["width"])
        self.assertIn("ebsd_smoke", context.state.data)


if __name__ == "__main__":
    unittest.main()
