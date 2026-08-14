from __future__ import annotations

import unittest

from ebsd_agent.workflows.file_export import (
    run_file_export_workflow,
)


class FileExportWorkflowTests(unittest.TestCase):
    def test_hdf5_then_ang_workflow_reuses_same_base_name(self) -> None:
        calls: list[tuple[str, dict]] = []
        location = r"D:\exports\sample.tfs.hdf5"

        def invoke(name, arguments):
            calls.append((name, arguments))
            if name == "xtal_is_map_inspection_stage":
                return {"status": "success", "is_current_stage": True}
            if name == "xtal_read_hdf5_save_location_and_confirm":
                return {
                    "status": "success",
                    "clicked": True,
                    "copied": True,
                    "save_location": location,
                    "file_name_without_extension": "sample.tfs",
                }
            if name == "xtal_save_ang_using_hdf5_filename":
                self.assertEqual(location, arguments["hdf5_save_location"])
                return {
                    "status": "success",
                    "clicked": True,
                    "pasted": True,
                    "file_name_without_extension": "sample.tfs",
                    "ang_output_file_name": "sample.tfs.ang",
                }
            if name == "xtal_acknowledge_export_success":
                return {
                    "status": "success",
                    "clicked": True,
                    "success_observation": {"export_format": arguments["export_format"], "is_success": True},
                }
            return {"status": "success", "clicked": True}

        result = run_file_export_workflow(invoke_tool=invoke)
        self.assertEqual("success", result["status"])
        self.assertEqual("FILE_EXPORT_SUCCEEDED", result["phase"])
        self.assertEqual("sample.tfs", result["shared_file_name_without_extension"])
        self.assertEqual(
            [
                "xtal_is_map_inspection_stage",
                "xtal_select_export_hdf5",
                "xtal_read_hdf5_save_location_and_confirm",
                "xtal_acknowledge_export_success",
                "xtal_select_export_ang",
                "xtal_save_ang_using_hdf5_filename",
                "xtal_acknowledge_export_success",
            ],
            [name for name, _arguments in calls],
        )
        self.assertEqual(
            ["hdf5", "ang"],
            [arguments["export_format"] for name, arguments in calls if name == "xtal_acknowledge_export_success"],
        )

    def test_wrong_stage_stops_before_file_hover(self) -> None:
        calls = []

        def invoke(name, _arguments):
            calls.append(name)
            return {"status": "success", "is_current_stage": False}

        result = run_file_export_workflow(invoke_tool=invoke)
        self.assertEqual("failed", result["status"])
        self.assertEqual(["xtal_is_map_inspection_stage"], calls)

    def test_missing_hdf5_path_prevents_ok_and_ang_actions(self) -> None:
        calls = []

        def invoke(name, _arguments):
            calls.append(name)
            if name == "xtal_is_map_inspection_stage":
                return {"status": "success", "is_current_stage": True}
            if name == "xtal_read_hdf5_save_location_and_confirm":
                return {"status": "blocked", "clicked": False, "copied": False}
            return {"status": "success", "clicked": True}

        result = run_file_export_workflow(invoke_tool=invoke)
        self.assertEqual("failed", result["status"])
        self.assertEqual("read_hdf5_save_location_and_confirm", result["error"]["step"])
        self.assertNotIn("xtal_select_export_ang", calls)

    def test_ang_name_mismatch_prevents_final_ok(self) -> None:
        calls = []

        def invoke(name, arguments):
            calls.append(name)
            if name == "xtal_is_map_inspection_stage":
                return {"status": "success", "is_current_stage": True}
            if name == "xtal_read_hdf5_save_location_and_confirm":
                return {
                    "status": "success",
                    "clicked": True,
                    "copied": True,
                    "save_location": r"D:\exports\sample.hdf5",
                    "file_name_without_extension": "sample",
                }
            if name == "xtal_save_ang_using_hdf5_filename":
                return {
                    "status": "blocked",
                    "clicked": False,
                    "pasted": True,
                    "file_name_without_extension": "wrong",
                }
            return {"status": "success", "clicked": True}

        result = run_file_export_workflow(invoke_tool=invoke)
        self.assertEqual("failed", result["status"])
        self.assertEqual("save_ang_using_hdf5_filename", result["error"]["step"])
        self.assertEqual(1, calls.count("xtal_acknowledge_export_success"))


if __name__ == "__main__":
    unittest.main()
