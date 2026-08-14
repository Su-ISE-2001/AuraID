from __future__ import annotations

import unittest

from ebsd_agent.workflows.map_acquisition import (
    MapAcquisitionWorkflowConfig,
    run_map_acquisition_workflow,
)


class MapAcquisitionWorkflowTests(unittest.TestCase):
    def test_successful_ordered_workflow_polls_processing_to_stable_idle(self) -> None:
        processing = iter([False, True, True, False, False])
        calls: list[tuple[str, dict]] = []

        def invoke(name, arguments):
            calls.append((name, arguments))
            if name == "xtal_is_map_acquisition_stage":
                return {"status": "success", "is_current_stage": True}
            if name == "xtal_adjust_map_step_size_for_time":
                return {
                    "status": "success",
                    "final_readout": {"total_acquisition_time_s": 450, "step_size_nm": 500.0},
                }
            if name == "xtal_enable_fixed_map_size":
                return {"status": "success", "is_checked": True, "clicked": True}
            if name == "xtal_enable_retract_ebsd_detector_after_acquisition":
                return {"status": "success", "is_checked": True, "clicked": True}
            if name == "xtal_is_processing":
                return {"status": "success", "is_processing": next(processing)}
            return {"status": "success", "clicked": True}

        result = run_map_acquisition_workflow(
            invoke_tool=invoke,
            wait_provider=lambda _seconds: None,
            config=MapAcquisitionWorkflowConfig(
                processing_poll_interval_s=5,
                processing_start_timeout_s=15,
                processing_end_timeout_s=30,
            ),
        )
        self.assertEqual("success", result["status"])
        self.assertEqual("MAP_ACQUISITION_SUCCEEDED", result["phase"])
        self.assertEqual(450, result["total_acquisition_time_s"])
        self.assertEqual(
            [
                "xtal_is_map_acquisition_stage",
                "xtal_select_full_screen_map",
                "xtal_enable_fixed_map_size",
                "xtal_adjust_map_step_size_for_time",
                "xtal_enable_retract_ebsd_detector_after_acquisition",
                "xtal_start_map_acquisition",
            ],
            [name for name, _arguments in calls[:6]],
        )
        self.assertEqual(5, sum(name == "xtal_is_processing" for name, _args in calls))

    def test_wrong_stage_prevents_all_ui_actions(self) -> None:
        calls = []

        def invoke(name, _arguments):
            calls.append(name)
            return {"status": "success", "is_current_stage": False}

        result = run_map_acquisition_workflow(invoke_tool=invoke)
        self.assertEqual("failed", result["status"])
        self.assertEqual(["xtal_is_map_acquisition_stage"], calls)

    def test_adjustment_outside_requested_range_stops_before_retract_and_start(self) -> None:
        calls = []

        def invoke(name, _arguments):
            calls.append(name)
            if name == "xtal_is_map_acquisition_stage":
                return {"status": "success", "is_current_stage": True}
            if name == "xtal_enable_fixed_map_size":
                return {"status": "success", "is_checked": True}
            if name == "xtal_adjust_map_step_size_for_time":
                return {
                    "status": "success",
                    "final_readout": {"total_acquisition_time_s": 901, "step_size_nm": 500.0},
                }
            return {"status": "success", "clicked": True}

        result = run_map_acquisition_workflow(invoke_tool=invoke)
        self.assertEqual("failed", result["status"])
        self.assertEqual("adjust_map_step_size_for_time", result["error"]["step"])
        self.assertNotIn("xtal_start_map_acquisition", calls)

    def test_processing_must_be_seen_before_idle_can_succeed(self) -> None:
        def invoke(name, _arguments):
            if name == "xtal_is_map_acquisition_stage":
                return {"status": "success", "is_current_stage": True}
            if name == "xtal_enable_fixed_map_size" or name == "xtal_enable_retract_ebsd_detector_after_acquisition":
                return {"status": "success", "is_checked": True}
            if name == "xtal_adjust_map_step_size_for_time":
                return {"status": "success", "final_readout": {"total_acquisition_time_s": 450, "step_size_nm": 500.0}}
            if name == "xtal_is_processing":
                return {"status": "success", "is_processing": False}
            return {"status": "success", "clicked": True}

        result = run_map_acquisition_workflow(
            invoke_tool=invoke,
            wait_provider=lambda _seconds: None,
            config=MapAcquisitionWorkflowConfig(
                processing_poll_interval_s=5,
                processing_start_timeout_s=10,
                processing_end_timeout_s=10,
            ),
        )
        self.assertEqual("failed", result["status"])
        self.assertEqual("processing_start_timeout", result["error"]["step"])


if __name__ == "__main__":
    unittest.main()
