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
    REGION_COMBO_INDEX,
    validate_run_configuration,
)
from workflow_lib.gui_actions import safe_export_name, wait_chunked  # noqa: E402
from workflows.ebsd import EbsdWorkflow  # noqa: E402
from auraid2_workflow_sdk import WorkflowFail  # noqa: E402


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
        "operator_confirm_active_phases": True,
        "operator_confirm_total_acquisition_time": 0.001,
        "operator_confirm_map_complete": True,
    }

    def __init__(self, timeline) -> None:
        self.timeline = timeline

    def python(self, name, fn, **kwargs):
        self.timeline.append(("call.python", name, None))
        if name in self.RESPONSES:
            return self.RESPONSES[name]
        return fn(**kwargs)


class FocusScoreCaller:
    def __init__(self, scores) -> None:
        self.scores = iter(scores)

    def python(self, name, fn, **kwargs):
        if name == "calculate_detector_sharpness":
            return next(self.scores)
        return fn(**kwargs)


class RecordingGui:
    def __init__(self, image_path: Path, timeline) -> None:
        self.image_path = str(image_path)
        self.timeline = timeline
        self.pending_export: Path | None = None

    def health(self):
        self.timeline.append(("health", None, None))
        return {
            "status": "ok",
            "dry_run": True,
            "screen": {"width": 1920, "height": 1200},
        }

    def screenshot(self, target="screen", crops=None):
        self.timeline.append(("screenshot", tuple((crops or {}).keys()), None))
        return SimpleNamespace(
            width=1920,
            height=1200,
            screenshot_path=self.image_path,
            crops={name: self.image_path for name in (crops or {})},
            crop=lambda name: self.image_path,
        )

    def click(self, x, y, button="left", name=None):
        self.timeline.append(("click", name, button))
        return {"status": "ok"}

    def double_click_region(self, region, x, y, name=None, **kwargs):
        self.timeline.append(("double_click_region", name, (region, x, y)))
        return {"status": "ok"}

    def scroll_rect(self, control, clicks, sample="random", name=None):
        self.timeline.append(("scroll_rect", name, (control, clicks, sample)))
        return {"status": "ok"}

    def wait(self, seconds, name="wait"):
        self.timeline.append(("wait", name, seconds))
        return {"status": "ok"}

    def action(self, action, name=None):
        self.timeline.append(("action", name, action))
        if action.get("type") == "type_text":
            text = str(action.get("text", ""))
            if text.lower().endswith((".ang", ".h5", ".hdf5")):
                self.pending_export = Path(text)
        elif action.get("type") == "press" and action.get("key") == "enter":
            if self.pending_export is not None:
                self.pending_export.parent.mkdir(parents=True, exist_ok=True)
                self.pending_export.write_bytes(b"mock-ebsd-export")
                self.pending_export = None
        return {"status": "ok"}


class RecordingContext:
    def __init__(self, config, gui, run_dir: Path, timeline) -> None:
        self.config = config
        self.gui = gui
        self.run_dir = run_dir
        self.state = MemoryState()
        self.trace = RecordingTrace(timeline)
        self.call = ScriptedCaller(timeline)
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
            "acquisition_wait_buffer_s": 0.0,
            "export_dialog_wait_s": 0.0,
        }
    )
    export_dir = root / "exports"
    export_dir.mkdir(parents=True, exist_ok=True)
    defaults["export"]["directory"] = str(export_dir)
    placeholder = [0.4, 0.4, 0.45, 0.45]
    for name, value in list(data["controls"].items()):
        if value is None:
            data["controls"][name] = placeholder
    return data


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
            "xtal_active_phases_table",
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

    def test_full_workflow_sequence_with_recording_gui(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            image_path = root / "detector.png"
            checkerboard = Image.new("L", (64, 64))
            checkerboard.putdata(
                [
                    255 if (x + y) % 2 else 0
                    for y in range(64)
                    for x in range(64)
                ]
            )
            checkerboard.convert("RGB").save(image_path)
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
                "operator_confirm_active_phases": "xtalview",
                "operator_confirm_total_acquisition_time": "xtalview",
                "operator_confirm_map_complete": "xtalview",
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
            self.assertLess(names.index("open_live_points"), names.index("open_map_acquisition"))
            self.assertLess(names.index("start_map_acquisition"), names.index("open_file_menu_ang"))
            right_click = next(
                item for item in timeline if item[1] == "open_map_context_menu"
            )
            self.assertEqual("right", right_click[2])
            self.assertEqual("complete", context.state.data["last_completed_stage"])
            self.assertIn("99_complete", context.checkpoints)


if __name__ == "__main__":
    unittest.main()
