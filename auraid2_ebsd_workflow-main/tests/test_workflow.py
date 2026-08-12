from __future__ import annotations

import copy
import json
import sys
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PROJECT_ROOT.parent
SDK_ROOT = REPOSITORY_ROOT / "auraid2_workflow_sdk-main"
for path in (PROJECT_ROOT, SDK_ROOT):
    path_text = str(path)
    if path_text not in sys.path:
        sys.path.insert(0, path_text)

from workflow_lib.configuration import (  # noqa: E402
    EbsdRunSettings,
    LIVE_POINT_SAMPLES,
    REGION_COMBO_INDEX,
    validate_run_configuration,
)
from workflow_lib.gui_actions import safe_export_name, wait_chunked  # noqa: E402
from workflow_lib.state_reader import OcrStateReader  # noqa: E402
from workflows.ebsd import EbsdWorkflow  # noqa: E402
from auraid2_workflow_sdk import WorkflowFail  # noqa: E402
from fakes.mock_ebsd import (  # noqa: E402
    MockEbsdEnvironment,
    MockGui,
    MockStateReader,
)


class FakeConfig:
    def __init__(self, data, root: Path) -> None:
        self.data = data
        self.root = root

    def region(self, name):
        return self.data["regions"][name]

    def control(self, name):
        return self.data["controls"][name]


class MemoryState:
    def __init__(self) -> None:
        self.data = {}

    def patch(self, values) -> None:
        self.data.update(values)

    def set(self, key, value) -> None:
        self.data[key] = value

    def get(self, key, default=None):
        return self.data.get(key, default)


class RecordingTrace:
    def __init__(self, timeline) -> None:
        self.timeline = timeline

    @contextmanager
    def span(self, name, meta=None):
        self.timeline.append(("span.start", name, meta))
        yield
        self.timeline.append(("span.end", name, None))

    def event(
        self,
        event_type,
        name=None,
        status="ok",
        inputs=None,
        outputs=None,
        artifacts=None,
        diagnostics=None,
        state_patch=None,
        ts_start=None,
    ):
        self.timeline.append(
            (
                event_type,
                name,
                {
                    "status": status,
                    "inputs": inputs,
                    "outputs": outputs,
                    "artifacts": artifacts,
                    "diagnostics": diagnostics,
                    "state_patch": state_patch,
                    "ts_start": ts_start,
                },
            )
        )


class ScriptedCaller:
    RESPONSES = {
        "operator_confirm_apreo_foreground": True,
        "operator_confirm_fresh_full_run": True,
        "operator_confirm_ebsd_mode_enabled": False,
        "operator_confirm_ebsd_mode_ready": True,
        "operator_confirm_region_move_complete": True,
        "operator_confirm_detector_parameters": True,
        "operator_confirm_view_playback": True,
        "operator_confirm_sample_move_complete": True,
        "operator_confirm_stage_z_mm": 14.0,
        "operator_confirm_ebsd_position_complete": True,
        "operator_confirm_tilt_correction_enabled": False,
        "operator_confirm_tilt_correction_ready": True,
        "operator_confirm_move_to_ebsd_dialog": True,
        "operator_confirm_xtalview_foreground": True,
        "operator_confirm_detector_idle_ready": True,
        "operator_confirm_safe_insertion_path_clear": True,
        "operator_report_safe_insertion_result": "complete_clear",
        "operator_confirm_full_insertion_path_clear": True,
        "operator_report_full_insertion_result": "complete_clear",
        "operator_confirm_inserted_pattern_acquired": True,
        "operator_confirm_phase_candidates_selected": True,
        "operator_confirm_active_phases": True,
        "operator_confirm_hdf5_export_location": True,
        "operator_enter_index_quality_center": 20.0,
        "operator_enter_index_quality_upper_left": 30.0,
        "operator_enter_index_quality_upper_right": 30.0,
        "operator_enter_index_quality_lower_left": 30.0,
        "operator_enter_index_quality_lower_right": 31.0,
        "operator_confirm_total_acquisition_time": 0.001,
        "operator_confirm_map_complete": True,
    }

    def __init__(self, timeline, responses=None) -> None:
        self.timeline = timeline
        self.responses = {**self.RESPONSES, **(responses or {})}

    def python(self, name, fn, **kwargs):
        self.timeline.append(("call.python", name, None))
        if name in self.responses:
            return self.responses[name]
        return fn(**kwargs)


class FocusScoreCaller:
    def __init__(self, scores) -> None:
        self.scores = iter(scores)

    def python(self, name, fn, **kwargs):
        if name == "calculate_detector_sharpness":
            return next(self.scores)
        return fn(**kwargs)


class ScriptedOcrBackend:
    def __init__(self, texts) -> None:
        self.texts = iter(texts)

    def extract_text(self, image_path: str) -> str:
        return next(self.texts)


RecordingGui = MockGui


class RecordingContext:
    def __init__(self, config, gui, run_dir: Path, timeline, responses=None) -> None:
        self.config = config
        self.gui = gui
        self.run_dir = run_dir
        self.state = MemoryState()
        self.trace = RecordingTrace(timeline)
        self.call = ScriptedCaller(timeline, responses=responses)
        self.checkpoints = []

    def checkpoint(self, name) -> None:
        self.checkpoints.append(name)


def make_ready_workspace(root: Path) -> dict:
    data = json.loads((PROJECT_ROOT / "workspace.yaml").read_text(encoding="utf-8"))
    data = copy.deepcopy(data)
    defaults = data["defaults"]
    defaults.update(
        {
            "hardware_actions_enabled": True,
            "ui_calibration_confirmed": True,
            "operator_input_enabled": True,
            "operator_refocus_mode": "target_then_terminal_alt_tab",
            "sample_name": "Sample/A",
            "material_phases": ["Nickel", "nickel", "Iron"],
            "existing_phases": [],
            "apreo_foreground_confirmed": True,
            "xtalview_foreground_mode": "operator_assisted",
            "confirmed_stage_z_mm": 14.0,
            "total_acquisition_time_s": 0.001,
        }
    )
    defaults["navigation"].update(
        {"x": 0.5, "y": 0.5, "playback_confirmed": True}
    )
    defaults["focus"].update(
        {
            "parameters_calibrated": True,
            "min_sharpness": 1.0,
            "settle_s": 0.0,
        }
    )
    defaults["timing"].update(
        {
            "control_wait_s": 0.0,
            "stage_move_wait_s": 0.0,
            "auto_exposure_wait_s": 0.0,
            "xtalview_transition_wait_s": 0.0,
            "detector_hover_preview_wait_s": 0.0,
            "detector_move_wait_s": 0.0,
            "detector_image_wait_s": 0.0,
            "live_point_wait_s": 0.0,
            "acquisition_wait_buffer_s": 0.0,
            "export_dialog_wait_s": 0.0,
        }
    )
    export_dir = root / "exports"
    export_dir.mkdir(parents=True, exist_ok=True)
    defaults["export"]["directory"] = str(export_dir)
    placeholder = [0.4, 0.4, 0.45, 0.45]
    if any(value is None for value in data["controls"].values()):
        raise AssertionError("workspace controls must not contain null values")
    for name, value in list(data["regions"].items()):
        if value is None:
            data["regions"][name] = placeholder
    return data


def write_checkerboard(path: Path) -> None:
    checkerboard = Image.new("L", (64, 64))
    checkerboard.putdata(
        [
            255 if (x + y) % 2 else 0
            for y in range(64)
            for x in range(64)
        ]
    )
    checkerboard.convert("RGB").save(path)


class EbsdWorkflowTests(unittest.TestCase):
    def test_ready_configuration_and_region_order(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            config = FakeConfig(make_ready_workspace(root), root)
            settings = EbsdRunSettings.from_config(config)

            self.assertEqual([], validate_run_configuration(config, settings))
            self.assertEqual(("Nickel", "Iron"), settings.material_phases)
            self.assertEqual(1200, settings.focus_magnification_x)
            self.assertEqual(
                {
                    "Flat Region": 0,
                    "Edge1": 1,
                    "Edge2": 2,
                    "Pre-tilted Region": 3,
                },
                REGION_COMBO_INDEX,
            )

    def test_stage_z_boundaries_are_inclusive(self) -> None:
        for stage_z, valid in (
            (13.0, True),
            (15.0, True),
            (12.999, False),
            (15.001, False),
            (float("nan"), False),
            (float("inf"), False),
        ):
            with self.subTest(stage_z=stage_z):
                with tempfile.TemporaryDirectory() as temp_dir:
                    root = Path(temp_dir)
                    data = make_ready_workspace(root)
                    data["defaults"]["confirmed_stage_z_mm"] = stage_z
                    config = FakeConfig(data, root)
                    issues = validate_run_configuration(
                        config,
                        EbsdRunSettings.from_config(config),
                    )
                has_range_issue = any("confirmed stage Z" in issue for issue in issues)
                self.assertEqual(not valid, has_range_issue)

    def test_string_boolean_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            data = make_ready_workspace(root)
            data["defaults"]["hardware_actions_enabled"] = "false"
            config = FakeConfig(data, root)
            with self.assertRaisesRegex(ValueError, "JSON boolean"):
                EbsdRunSettings.from_config(config)

    def test_all_runtime_crop_regions_are_preflight_required(self) -> None:
        for region_name in (
            "ebsd_parameter_panel",
            "apreo_stage_z_value",
            "xtal_detector_pattern_view",
            "xtal_chamber_front_view",
            "xtal_detector_insertion_status",
            "xtal_active_phases_table",
            "xtal_phase_analysis_results",
        ):
            with self.subTest(region=region_name):
                with tempfile.TemporaryDirectory() as temp_dir:
                    root = Path(temp_dir)
                    data = make_ready_workspace(root)
                    data["regions"][region_name] = None
                    config = FakeConfig(data, root)
                    issues = validate_run_configuration(
                        config,
                        EbsdRunSettings.from_config(config),
                    )
                self.assertIn(f"region is not configured: {region_name}", issues)

    def test_new_detector_controls_are_preflight_required(self) -> None:
        for control_name in (
            "xtal_detector_setup_tab",
            "xtal_move_safe_inserted",
            "xtal_move_full_inserted",
            "xtal_stop_detector_movement",
            "xtal_acquire_new_image",
            "xtal_single_pattern_acquisition",
        ):
            with self.subTest(control=control_name):
                with tempfile.TemporaryDirectory() as temp_dir:
                    root = Path(temp_dir)
                    data = make_ready_workspace(root)
                    data["controls"][control_name] = None
                    config = FakeConfig(data, root)
                    issues = validate_run_configuration(
                        config,
                        EbsdRunSettings.from_config(config),
                    )
                self.assertIn(
                    f"control is not configured: {control_name}",
                    issues,
                )

    def test_top_view_is_not_allowed_as_move_target(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            data = make_ready_workspace(root)
            data["defaults"]["navigation"]["click_region"] = "chamber_top_view"
            config = FakeConfig(data, root)
            issues = validate_run_configuration(config, EbsdRunSettings.from_config(config))
        self.assertTrue(any("observation-only" in issue for issue in issues))

    def test_stage_z_safety_window_cannot_be_expanded(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            data = make_ready_workspace(root)
            data["defaults"].update(
                {"stage_z_min_mm": 0.0, "stage_z_max_mm": 100.0}
            )
            config = FakeConfig(data, root)
            issues = validate_run_configuration(
                config,
                EbsdRunSettings.from_config(config),
            )
        self.assertTrue(any("hard 13-15 mm" in issue for issue in issues))

    def test_index_quality_gate_cannot_be_lowered_below_28(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            data = make_ready_workspace(root)
            data["defaults"]["live_points"][
                "index_quality_min_exclusive"
            ] = 27.99
            config = FakeConfig(data, root)
            issues = validate_run_configuration(
                config,
                EbsdRunSettings.from_config(config),
            )
        self.assertTrue(any("hard > 28 gate" in issue for issue in issues))

    def test_export_directory_must_exist_before_hardware_actions(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            data = make_ready_workspace(root)
            data["defaults"]["export"]["directory"] = str(root / "missing")
            config = FakeConfig(data, root)
            issues = validate_run_configuration(
                config,
                EbsdRunSettings.from_config(config),
            )
        self.assertTrue(any("must already exist" in issue for issue in issues))

    def test_focus_requires_final_restored_frame_to_pass_threshold(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            image_path = root / "detector.png"
            Image.new("RGB", (16, 16), "white").save(image_path)
            data = make_ready_workspace(root)
            data["defaults"]["focus"]["min_sharpness"] = 8.0
            config = FakeConfig(data, root)
            timeline = []
            context = RecordingContext(
                config,
                RecordingGui(image_path, timeline),
                root / "run",
                timeline,
            )
            context.call = FocusScoreCaller([5.0, 10.0, 4.0])
            settings = EbsdRunSettings.from_config(config)
            with self.assertRaisesRegex(WorkflowFail, "focus_not_clear"):
                EbsdWorkflow().search_best_focus(context, settings)

    def test_export_filename_is_windows_safe(self) -> None:
        name = safe_export_name('../bad:name\\sample*?', "20260803_120000", ".ang")
        self.assertEqual("bad_name_sample_20260803_120000.ang", name)

    def test_long_wait_is_split_below_runtime_timeout(self) -> None:
        calls = []
        context = SimpleNamespace(
            gui=SimpleNamespace(wait=lambda seconds, name: calls.append((seconds, name)))
        )
        wait_chunked(context, 95.0, name="acquisition")
        self.assertEqual([30.0, 30.0, 30.0, 5.0], [item[0] for item in calls])

    def test_safe_collision_veto_blocks_detector_click_and_later_work(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            image_path = root / "detector.png"
            write_checkerboard(image_path)
            timeline = []
            config = FakeConfig(make_ready_workspace(root), root)
            context = RecordingContext(
                config,
                RecordingGui(image_path, timeline),
                root / "run",
                timeline,
                responses={"operator_confirm_safe_insertion_path_clear": False},
            )

            with self.assertRaisesRegex(
                WorkflowFail,
                "detector_safe_insertion_collision_risk",
            ):
                EbsdWorkflow().run(context)

            names = [item[1] for item in timeline]
            self.assertIn("hover_safe_inserted_button", names)
            self.assertNotIn("move_to_safe_inserted_position", names)
            self.assertNotIn("hover_full_inserted_button", names)
            self.assertNotIn("acquire_inserted_detector_image", names)
            self.assertNotIn("open_live_points", names)
            self.assertNotIn("open_map_acquisition", names)
            self.assertNotIn("open_file_menu_ang", names)

    def test_full_collision_veto_allows_only_safe_insertion(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            image_path = root / "detector.png"
            write_checkerboard(image_path)
            timeline = []
            config = FakeConfig(make_ready_workspace(root), root)
            context = RecordingContext(
                config,
                RecordingGui(image_path, timeline),
                root / "run",
                timeline,
                responses={"operator_confirm_full_insertion_path_clear": False},
            )

            with self.assertRaises(WorkflowFail) as captured:
                EbsdWorkflow().run(context)

            self.assertEqual(
                "detector_full_insertion_collision_risk",
                captured.exception.reason,
            )
            self.assertEqual(
                "safe_inserted",
                captured.exception.details["detector_current_position"],
            )
            names = [item[1] for item in timeline]
            self.assertIn("move_to_safe_inserted_position", names)
            self.assertIn("hover_full_inserted_button", names)
            self.assertNotIn("move_to_full_inserted_position", names)
            self.assertNotIn("acquire_inserted_detector_image", names)
            self.assertNotIn("open_live_points", names)
            self.assertNotIn("open_map_acquisition", names)

    def test_manual_stop_is_armed_before_wait_and_never_clicked_by_workflow(self) -> None:
        for move_result in ("abort", "stopped_by_operator"):
            with self.subTest(move_result=move_result):
                with tempfile.TemporaryDirectory() as temp_dir:
                    root = Path(temp_dir)
                    image_path = root / "detector.png"
                    write_checkerboard(image_path)
                    timeline = []
                    workspace = make_ready_workspace(root)
                    workspace["defaults"]["timing"]["detector_move_wait_s"] = 1.0
                    config = FakeConfig(workspace, root)
                    context = RecordingContext(
                        config,
                        RecordingGui(image_path, timeline),
                        root / "run",
                        timeline,
                        responses={
                            "operator_report_safe_insertion_result": move_result
                        },
                    )

                    with self.assertRaisesRegex(
                        WorkflowFail,
                        "detector_safe_insertion_not_completed_safely",
                    ):
                        EbsdWorkflow().run(context)

                    names = [item[1] for item in timeline]
                    move_index = names.index("move_to_safe_inserted_position")
                    armed_index = names.index("arm_manual_stop_for_safe_insertion")
                    wait_index = names.index("wait_safe_insertion_motion:1")
                    self.assertLess(move_index, armed_index)
                    self.assertLess(armed_index, wait_index)
                    stop_clicks = [
                        item
                        for item in timeline
                        if item[0] == "click"
                        and item[1] == "stop_safe_insertion_movement"
                    ]
                    self.assertEqual(
                        [],
                        stop_clicks,
                        "terminal status reporting must never issue a delayed stop",
                    )
                    self.assertNotIn("hover_full_inserted_button", names)

    def test_acquire_image_rejection_blocks_live_points_map_and_export(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            image_path = root / "detector.png"
            write_checkerboard(image_path)
            timeline = []
            config = FakeConfig(make_ready_workspace(root), root)
            context = RecordingContext(
                config,
                RecordingGui(image_path, timeline),
                root / "run",
                timeline,
                responses={"operator_confirm_inserted_pattern_acquired": False},
            )

            with self.assertRaises(WorkflowFail) as captured:
                EbsdWorkflow().run(context)

            self.assertEqual(
                "inserted_detector_image_not_confirmed",
                captured.exception.reason,
            )
            self.assertEqual(
                "full_inserted",
                captured.exception.details["detector_current_position"],
            )
            names = [item[1] for item in timeline]
            self.assertIn("acquire_inserted_detector_image", names)
            self.assertNotIn("open_live_points", names)
            self.assertNotIn("open_map_acquisition", names)
            self.assertNotIn("open_file_menu_ang", names)

    def test_index_quality_average_equal_28_blocks_map_and_export(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            image_path = root / "detector.png"
            write_checkerboard(image_path)
            timeline = []
            config = FakeConfig(make_ready_workspace(root), root)
            equal_iq = {
                name: 28.0
                for name in (
                    "operator_enter_index_quality_center",
                    "operator_enter_index_quality_upper_left",
                    "operator_enter_index_quality_upper_right",
                    "operator_enter_index_quality_lower_left",
                    "operator_enter_index_quality_lower_right",
                )
            }
            context = RecordingContext(
                config,
                RecordingGui(image_path, timeline),
                root / "run",
                timeline,
                responses=equal_iq,
            )

            with self.assertRaisesRegex(WorkflowFail, "index_quality_gate_failed"):
                EbsdWorkflow().run(context)

            names = [item[1] for item in timeline]
            self.assertEqual(5, sum(str(name).startswith("sample_live_point_") for name in names))
            self.assertNotIn("open_map_acquisition", names)
            self.assertNotIn("start_map_acquisition", names)
            self.assertNotIn("open_file_menu_ang", names)
            self.assertNotIn("open_file_menu_hdf5", names)
            exports = Path(config.data["defaults"]["export"]["directory"])
            self.assertEqual([], list(exports.glob("*.ang")))
            self.assertEqual(
                [],
                [
                    path
                    for path in exports.iterdir()
                    if path.suffix.casefold() in {".h5", ".hdf5"}
                ],
            )
            self.assertFalse(
                context.state.data["75_live_points_quality_gate"]["passed"]
            )

    def test_index_quality_average_below_28_blocks_map_and_export(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            image_path = root / "detector.png"
            write_checkerboard(image_path)
            timeline = []
            config = FakeConfig(make_ready_workspace(root), root)
            below_iq = {
                name: 27.99
                for name in (
                    "operator_enter_index_quality_center",
                    "operator_enter_index_quality_upper_left",
                    "operator_enter_index_quality_upper_right",
                    "operator_enter_index_quality_lower_left",
                    "operator_enter_index_quality_lower_right",
                )
            }
            context = RecordingContext(
                config,
                RecordingGui(image_path, timeline),
                root / "run",
                timeline,
                responses=below_iq,
            )

            with self.assertRaises(WorkflowFail) as captured:
                EbsdWorkflow().run(context)

            self.assertEqual("index_quality_gate_failed", captured.exception.reason)
            self.assertLess(
                captured.exception.details["average_index_quality"],
                28.0,
            )
            names = [item[1] for item in timeline]
            self.assertNotIn("open_map_acquisition", names)
            self.assertNotIn("open_file_menu_ang", names)

    def test_non_finite_index_quality_is_rejected_before_map(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            image_path = root / "detector.png"
            write_checkerboard(image_path)
            timeline = []
            config = FakeConfig(make_ready_workspace(root), root)
            context = RecordingContext(
                config,
                RecordingGui(image_path, timeline),
                root / "run",
                timeline,
                responses={"operator_enter_index_quality_center": float("nan")},
            )

            with self.assertRaisesRegex(WorkflowFail, "invalid_index_quality"):
                EbsdWorkflow().run(context)

            names = [item[1] for item in timeline]
            self.assertNotIn("open_map_acquisition", names)
            self.assertNotIn("open_file_menu_ang", names)

    def test_phase_selection_veto_blocks_add_map_and_export(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            image_path = root / "detector.png"
            write_checkerboard(image_path)
            timeline = []
            config = FakeConfig(make_ready_workspace(root), root)
            context = RecordingContext(
                config,
                RecordingGui(image_path, timeline),
                root / "run",
                timeline,
                responses={"operator_confirm_phase_candidates_selected": False},
            )

            with self.assertRaisesRegex(
                WorkflowFail,
                "phase_candidates_not_selected",
            ):
                EbsdWorkflow().run(context)

            names = [item[1] for item in timeline]
            self.assertIn("open_add_phases", names)
            self.assertIn("position_pointer_in_phase_main_frame", names)
            self.assertNotIn("add_selected_phases", names)
            self.assertNotIn("close_phase_dialog", names)
            self.assertNotIn("open_map_acquisition", names)
            self.assertNotIn("open_file_menu_ang", names)

    def test_hdf5_location_veto_blocks_confirm_and_final_ok(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            image_path = root / "detector.png"
            write_checkerboard(image_path)
            timeline = []
            config = FakeConfig(make_ready_workspace(root), root)
            context = RecordingContext(
                config,
                RecordingGui(image_path, timeline),
                root / "run",
                timeline,
                responses={"operator_confirm_hdf5_export_location": False},
            )

            with self.assertRaisesRegex(
                WorkflowFail,
                "hdf5_export_location_not_confirmed",
            ):
                EbsdWorkflow().run(context)

            names = [item[1] for item in timeline]
            self.assertIn("save_export_ang", names)
            self.assertIn("confirm_export_result_ang", names)
            self.assertIn("select_export_hdf5", names)
            self.assertNotIn("confirm_export_hdf5", names)
            self.assertNotIn("confirm_export_result_hdf5", names)

    def test_mock_state_reader_rejects_out_of_range_stage_z(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            image_path = root / "detector.png"
            write_checkerboard(image_path)
            timeline = []
            environment = MockEbsdEnvironment(stage_z_fwd_mm=11.0)
            gui = MockGui(image_path, timeline, environment)
            context = RecordingContext(
                FakeConfig(make_ready_workspace(root), root),
                gui,
                root / "run",
                timeline,
            )

            with self.assertRaisesRegex(WorkflowFail, "stage_z_out_of_range"):
                EbsdWorkflow(MockStateReader(environment)).run(context)

            names = [item[1] for item in timeline]
            self.assertNotIn("operator_confirm_stage_z_mm", names)
            self.assertNotIn("open_move_to_ebsd", names)

    def test_mock_state_reader_enforces_index_quality_gate(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            image_path = root / "detector.png"
            write_checkerboard(image_path)
            timeline = []
            environment = MockEbsdEnvironment(
                index_quality={name: 28.0 for name, _, _ in LIVE_POINT_SAMPLES}
            )
            gui = MockGui(image_path, timeline, environment)
            context = RecordingContext(
                FakeConfig(make_ready_workspace(root), root),
                gui,
                root / "run",
                timeline,
            )

            with self.assertRaisesRegex(WorkflowFail, "index_quality_gate_failed"):
                EbsdWorkflow(MockStateReader(environment)).run(context)

            names = [item[1] for item in timeline]
            self.assertFalse(
                any(str(name).startswith("operator_enter_index_quality_") for name in names)
            )
            self.assertNotIn("start_map_acquisition", names)

    def test_mock_reader_detects_gui_ok_without_map_state_change(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            image_path = root / "detector.png"
            write_checkerboard(image_path)
            timeline = []
            environment = MockEbsdEnvironment()
            gui = MockGui(
                image_path,
                timeline,
                environment,
                ignored_mutations={"start_map_acquisition"},
            )
            context = RecordingContext(
                FakeConfig(make_ready_workspace(root), root),
                gui,
                root / "run",
                timeline,
            )

            with self.assertRaisesRegex(
                WorkflowFail, "map_acquisition_not_confirmed"
            ):
                EbsdWorkflow(MockStateReader(environment)).run(context)

            names = [item[1] for item in timeline]
            self.assertIn("start_map_acquisition", names)
            self.assertNotIn("operator_confirm_map_complete", names)
            self.assertNotIn("open_file_menu_ang", names)

    def test_full_workflow_with_mock_environment_uses_no_operator_prompts(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            image_path = root / "detector.png"
            write_checkerboard(image_path)
            timeline = []
            environment = MockEbsdEnvironment()
            gui = MockGui(image_path, timeline, environment)
            context = RecordingContext(
                FakeConfig(make_ready_workspace(root), root),
                gui,
                root / "run",
                timeline,
            )

            result = EbsdWorkflow(MockStateReader(environment)).run(context)

            self.assertEqual("success", result.status)
            self.assertEqual("ebsd", environment.stage_position)
            self.assertEqual("full", environment.detector_position)
            self.assertGreater(environment.detector_image_revision, 0)
            self.assertEqual("completed", environment.map_status)
            self.assertEqual({"nickel", "iron"}, {
                phase.casefold() for phase in environment.active_phases
            })
            self.assertFalse(
                any(
                    item[0] == "call.python" and str(item[1]).startswith("operator_")
                    for item in timeline
                )
            )
            self.assertTrue(Path(result.data["exports"]["ang"]).is_file())
            self.assertTrue(Path(result.data["exports"]["hdf5"]).is_file())

    def test_ocr_state_reader_reads_numbers_and_falls_back_safely(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            image_path = root / "detector.png"
            write_checkerboard(image_path)
            timeline = []
            environment = MockEbsdEnvironment(stage_z_fwd_mm=14.0)
            fallback = MockStateReader(environment)
            reader = OcrStateReader(
                SimpleNamespace(
                    gui=MockGui(image_path, timeline, environment),
                    config=FakeConfig(make_ready_workspace(root), root),
                ),
                ScriptedOcrBackend(
                    [
                        "Stage Z 14.25 mm",
                        "Index Quality: 31.5",
                        "Total Acquisition Time 00:01:30",
                        "unreadable",
                    ]
                ),
                fallback,
            )

            stage_z = reader.read_stage_z_fwd_mm(None)
            index_quality = reader.read_index_quality("center")
            total_time = reader.read_total_acquisition_time_s(None)
            fallback_stage_z = reader.read_stage_z_fwd_mm(None)

            self.assertEqual((14.25, "ocr"), (stage_z.value, stage_z.source))
            self.assertEqual(
                (31.5, "ocr"),
                (index_quality.value, index_quality.source),
            )
            self.assertEqual((90.0, "ocr"), (total_time.value, total_time.source))
            self.assertEqual(
                (14.0, "mock"),
                (fallback_stage_z.value, fallback_stage_z.source),
            )

    def test_full_workflow_sequence_with_recording_gui(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            image_path = root / "detector.png"
            write_checkerboard(image_path)
            timeline = []
            config = FakeConfig(make_ready_workspace(root), root)
            gui = RecordingGui(image_path, timeline)
            context = RecordingContext(config, gui, root / "run", timeline)

            result = EbsdWorkflow().run(context)

            self.assertEqual("success", result.status)
            self.assertTrue(Path(result.data["exports"]["ang"]).is_file())
            self.assertTrue(Path(result.data["exports"]["hdf5"]).is_file())
            names = [item[1] for item in timeline]
            self.assertLess(
                names.index("operator_confirm_apreo_foreground"),
                names.index(
                    "return_to_apreo_after_operator_confirm_apreo_foreground"
                ),
            )
            self.assertLess(
                names.index("operator_confirm_xtalview_foreground"),
                names.index(
                    "return_to_xtalview_after_operator_confirm_xtalview_foreground"
                ),
            )
            self.assertNotIn("switch_to_xtalview", names)
            focus_targets = {
                "operator_confirm_apreo_foreground": "apreo",
                "operator_confirm_fresh_full_run": "apreo",
                "operator_confirm_ebsd_mode_enabled": "apreo",
                "operator_confirm_ebsd_mode_ready": "apreo",
                "operator_confirm_region_move_complete": "apreo",
                "operator_confirm_detector_parameters": "apreo",
                "operator_confirm_view_playback": "apreo",
                "operator_confirm_sample_move_complete": "apreo",
                "operator_confirm_stage_z_mm": "apreo",
                "operator_confirm_ebsd_position_complete": "apreo",
                "operator_confirm_move_to_ebsd_dialog": "apreo",
                "operator_confirm_tilt_correction_enabled": "apreo",
                "operator_confirm_tilt_correction_ready": "apreo",
                "operator_confirm_xtalview_foreground": "xtalview",
                "operator_confirm_detector_idle_ready": "xtalview",
                "operator_confirm_safe_insertion_path_clear": "xtalview",
                "operator_report_safe_insertion_result": "xtalview",
                "operator_confirm_full_insertion_path_clear": "xtalview",
                "operator_report_full_insertion_result": "xtalview",
                "operator_confirm_inserted_pattern_acquired": "xtalview",
                "operator_confirm_phase_candidates_selected": "xtalview",
                "operator_confirm_active_phases": "xtalview",
                "operator_enter_index_quality_center": "xtalview",
                "operator_enter_index_quality_upper_left": "xtalview",
                "operator_enter_index_quality_upper_right": "xtalview",
                "operator_enter_index_quality_lower_left": "xtalview",
                "operator_enter_index_quality_lower_right": "xtalview",
                "operator_confirm_total_acquisition_time": "xtalview",
                "operator_confirm_map_complete": "xtalview",
                "operator_confirm_hdf5_export_location": "xtalview",
            }
            for prompt_name, target in focus_targets.items():
                with self.subTest(prompt=prompt_name):
                    prompt_index = names.index(prompt_name)
                    expected_return = f"return_to_{target}_after_{prompt_name}"
                    self.assertEqual(expected_return, names[prompt_index + 1])
            self.assertLess(
                names.index(
                    "return_to_apreo_after_operator_confirm_region_move_complete"
                ),
                names.index("set_setup_magnification:focus"),
            )
            self.assertLess(
                names.index(
                    "return_to_apreo_after_operator_confirm_sample_move_complete"
                ),
                names.index("link_z_to_fwd"),
            )
            self.assertLess(
                names.index(
                    "return_to_apreo_after_operator_confirm_ebsd_position_complete"
                ),
                names.index("set_focus_magnification:focus"),
            )
            self.assertLess(names.index("turn_on_ebsd_mode"), names.index("go_to_ebsd_region"))
            self.assertLess(names.index("move_to_sample_position"), names.index("link_z_to_fwd"))
            self.assertLess(names.index("auto_exposure_f9"), names.index("enable_tilt_correction"))
            self.assertLess(
                names.index("open_detector_setup"),
                names.index("hover_safe_inserted_button"),
            )
            self.assertLess(
                names.index("hover_safe_inserted_button"),
                names.index("move_to_safe_inserted_position"),
            )
            safe_hover_index = names.index("hover_safe_inserted_button")
            safe_click_index = names.index("move_to_safe_inserted_position")
            safe_pre_click = timeline[safe_hover_index + 1 : safe_click_index]
            self.assertTrue(
                any(
                    item[0] == "screenshot"
                    and set(item[1]) == {"chamber_front", "insertion_status"}
                    for item in safe_pre_click
                )
            )
            self.assertIn(
                "operator_confirm_safe_insertion_path_clear",
                [item[1] for item in safe_pre_click],
            )
            self.assertIn(
                "return_to_xtalview_after_operator_confirm_safe_insertion_path_clear",
                [item[1] for item in safe_pre_click],
            )
            self.assertLess(
                names.index("move_to_safe_inserted_position"),
                names.index("arm_manual_stop_for_safe_insertion"),
            )
            self.assertLess(
                names.index("arm_manual_stop_for_safe_insertion"),
                names.index("hover_full_inserted_button"),
            )
            self.assertLess(
                names.index("hover_full_inserted_button"),
                names.index("move_to_full_inserted_position"),
            )
            full_hover_index = names.index("hover_full_inserted_button")
            full_click_index = names.index("move_to_full_inserted_position")
            full_pre_click = timeline[full_hover_index + 1 : full_click_index]
            self.assertTrue(
                any(
                    item[0] == "screenshot"
                    and set(item[1]) == {"chamber_front", "insertion_status"}
                    for item in full_pre_click
                )
            )
            self.assertIn(
                "operator_confirm_full_insertion_path_clear",
                [item[1] for item in full_pre_click],
            )
            self.assertIn(
                "return_to_xtalview_after_operator_confirm_full_insertion_path_clear",
                [item[1] for item in full_pre_click],
            )
            self.assertLess(
                names.index("move_to_full_inserted_position"),
                names.index("arm_manual_stop_for_full_insertion"),
            )
            self.assertLess(
                names.index("arm_manual_stop_for_full_insertion"),
                names.index("acquire_inserted_detector_image"),
            )
            self.assertLess(
                names.index("acquire_inserted_detector_image"),
                names.index("open_live_points"),
            )
            self.assertLess(names.index("open_live_points"), names.index("open_map_acquisition"))
            self.assertLess(names.index("start_map_acquisition"), names.index("open_file_menu_ang"))
            self.assertLess(
                names.index("operator_confirm_phase_candidates_selected"),
                names.index("add_selected_phases"),
            )
            self.assertLess(
                names.index("add_selected_phases"),
                names.index("close_phase_dialog"),
            )
            self.assertLess(
                names.index("type_export_filename_ang"),
                names.index("save_export_ang"),
            )
            self.assertLess(
                names.index("save_export_ang"),
                names.index("confirm_export_result_ang"),
            )
            self.assertLess(
                names.index("operator_confirm_hdf5_export_location"),
                names.index("confirm_export_hdf5"),
            )
            self.assertLess(
                names.index("confirm_export_hdf5"),
                names.index("confirm_export_result_hdf5"),
            )
            self.assertNotIn("type_export_filename_hdf5", names)
            self.assertNotIn("save_export_hdf5", names)
            right_click = next(
                item for item in timeline if item[1] == "open_map_context_menu"
            )
            self.assertEqual("right", right_click[2]["button"])
            samples = [
                item for item in timeline if str(item[1]).startswith("sample_live_point_")
            ]
            self.assertEqual(5, len(samples))
            left, top, right, bottom = config.region("xtal_detector_pattern_view")
            expected_local_points = {
                (0.5, 0.5),
                (0.25, 0.25),
                (0.75, 0.25),
                (0.25, 0.75),
                (0.75, 0.75),
            }
            expected_screen_points = {
                (
                    left + x * (right - left),
                    top + y * (bottom - top),
                )
                for x, y in expected_local_points
            }
            actual_screen_points = {
                (item[2]["x"], item[2]["y"]) for item in samples
            }
            self.assertEqual(
                expected_screen_points,
                actual_screen_points,
            )
            safe_click = next(
                item for item in timeline if item[1] == "move_to_safe_inserted_position"
            )
            full_click = next(
                item for item in timeline if item[1] == "move_to_full_inserted_position"
            )
            safe_rect = config.control("xtal_move_safe_inserted")
            full_rect = config.control("xtal_move_full_inserted")
            self.assertAlmostEqual(
                (safe_rect[0] + safe_rect[2]) / 2.0,
                safe_click[2]["x"],
            )
            self.assertAlmostEqual(
                (full_rect[0] + full_rect[2]) / 2.0,
                full_click[2]["x"],
            )
            self.assertGreater(
                safe_click[2]["x"],
                full_click[2]["x"],
                "Safe is to the right of Full in the annotated UI",
            )
            self.assertAlmostEqual(
                28.2,
                result.data["live_points_quality"]["average_index_quality"],
            )
            self.assertTrue(result.data["live_points_quality"]["passed"])
            self.assertEqual("complete", context.state.data["last_completed_stage"])
            self.assertEqual(
                "operator_input",
                context.state.data["40_fwd_verified"]["confirmation_source"],
            )
            self.assertEqual(
                "operator_input",
                context.state.data["80_map_ready"]["time_source"],
            )
            self.assertIn("65_xtal_detector_ready", context.checkpoints)
            self.assertIn("75_live_points_quality_passed", context.checkpoints)
            self.assertIn("99_complete", context.checkpoints)


if __name__ == "__main__":
    unittest.main()
