from __future__ import annotations

import unittest

from ebsd_agent.workflows.live_points import (
    LivePointsWorkflowConfig,
    run_live_points_inspection_workflow,
)


class LivePointsWorkflowTests(unittest.TestCase):
    def test_successful_ordered_workflow_waits_for_true_then_two_false(self) -> None:
        processing = iter([False, True, True, False, False])
        calls: list[tuple[str, dict]] = []

        def invoke(name, arguments):
            calls.append((name, arguments))
            if name == "xtal_is_live_points_inspection_stage":
                return {"status": "success", "is_current_stage": True}
            if name == "xtal_select_phases":
                return {"status": "success", "selected_phases": arguments["phases"]}
            if name == "xtal_is_processing":
                return {"status": "success", "is_processing": next(processing)}
            if name == "xtal_collect_five_point_index_quality":
                return {"status": "success", "passed": True, "mean_index_quality": 32.7}
            return {"status": "success", "clicked": True}

        result = run_live_points_inspection_workflow(
            ["Ni", "Au"],
            invoke_tool=invoke,
            wait_provider=lambda _seconds: None,
            config=LivePointsWorkflowConfig(
                processing_poll_interval_s=5,
                processing_start_timeout_s=15,
                processing_end_timeout_s=30,
            ),
        )
        self.assertEqual("success", result["status"])
        self.assertEqual("LIVE_POINTS_INSPECTION_SUCCEEDED", result["phase"])
        self.assertEqual(32.7, result["mean_index_quality"])
        self.assertEqual(
            [
                "xtal_is_live_points_inspection_stage",
                "xtal_add_phases",
                "xtal_select_phases",
                "xtal_add_to_active_phases",
                "xtal_close_add_phases",
                "xtal_single_pattern_acquisition",
            ],
            [name for name, _args in calls[:6]],
        )
        self.assertEqual(5, sum(name == "xtal_is_processing" for name, _args in calls))

    def test_stage_failure_prevents_all_writes(self) -> None:
        calls = []

        def invoke(name, arguments):
            calls.append(name)
            return {"status": "success", "is_current_stage": False}

        result = run_live_points_inspection_workflow(["Ni"], invoke_tool=invoke)
        self.assertEqual("failed", result["status"])
        self.assertEqual(["xtal_is_live_points_inspection_stage"], calls)

    def test_processing_never_seen_is_failure(self) -> None:
        def invoke(name, arguments):
            if name == "xtal_is_live_points_inspection_stage":
                return {"status": "success", "is_current_stage": True}
            if name == "xtal_select_phases":
                return {"status": "success", "selected_phases": arguments["phases"]}
            if name == "xtal_is_processing":
                return {"status": "success", "is_processing": False}
            return {"status": "success", "clicked": True}

        result = run_live_points_inspection_workflow(
            ["Ni"],
            invoke_tool=invoke,
            wait_provider=lambda _seconds: None,
            config=LivePointsWorkflowConfig(
                processing_poll_interval_s=5,
                processing_start_timeout_s=10,
                processing_end_timeout_s=10,
            ),
        )
        self.assertEqual("failed", result["status"])
        self.assertEqual("processing_start_timeout", result["error"]["step"])

    def test_iq_equal_to_25_cannot_succeed(self) -> None:
        processing = iter([True, False, False])

        def invoke(name, arguments):
            if name == "xtal_is_live_points_inspection_stage":
                return {"status": "success", "is_current_stage": True}
            if name == "xtal_select_phases":
                return {"status": "success", "selected_phases": arguments["phases"]}
            if name == "xtal_is_processing":
                return {"status": "success", "is_processing": next(processing)}
            if name == "xtal_collect_five_point_index_quality":
                return {"status": "blocked", "passed": False, "mean_index_quality": 25.0}
            return {"status": "success", "clicked": True}

        result = run_live_points_inspection_workflow(
            ["Ni"],
            invoke_tool=invoke,
            wait_provider=lambda _seconds: None,
            config=LivePointsWorkflowConfig(
                processing_poll_interval_s=5,
                processing_start_timeout_s=5,
                processing_end_timeout_s=15,
            ),
        )
        self.assertEqual("failed", result["status"])
        self.assertEqual("collect_five_point_index_quality", result["error"]["step"])


if __name__ == "__main__":
    unittest.main()
