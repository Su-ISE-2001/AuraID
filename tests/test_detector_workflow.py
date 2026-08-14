from __future__ import annotations

from ebsd_agent.workflows.detector_setup import (
    DetectorSetupWorkflowConfig,
    run_detector_setup_workflow,
)


def test_detector_setup_runs_fixed_sequence_and_processing_cycle() -> None:
    calls: list[str] = []
    waits: list[float] = []
    processing = iter([True, False, False])

    def invoke(name, arguments):
        calls.append(name)
        if name == "xtal_is_detector_setup_stage":
            return {"status": "success", "is_current_stage": True}
        if name == "xtal_move_to_full_inserted_position_if_clear":
            return {
                "status": "success",
                "safe_to_move": True,
                "clicked": True,
                "minimum_clearance_px": 3.0,
            }
        if name in {"xtal_acquire_new_image", "xtal_flat_field_calibration_run"}:
            return {"status": "success", "clicked": True}
        if name == "xtal_is_processing":
            return {"status": "success", "is_processing": next(processing)}
        raise AssertionError(name)

    result = run_detector_setup_workflow(
        invoke_tool=invoke,
        wait_provider=waits.append,
        config=DetectorSetupWorkflowConfig(
            processing_poll_interval_s=5,
            processing_start_timeout_s=5,
            processing_end_timeout_s=20,
        ),
    )
    assert result["status"] == "success"
    assert calls[:4] == [
        "xtal_is_detector_setup_stage",
        "xtal_move_to_full_inserted_position_if_clear",
        "xtal_acquire_new_image",
        "xtal_flat_field_calibration_run",
    ]
    assert waits == [10.0, 5.0, 5, 5]


def test_collision_block_stops_before_any_following_action() -> None:
    calls: list[str] = []

    def invoke(name, arguments):
        calls.append(name)
        if name == "xtal_is_detector_setup_stage":
            return {"status": "success", "is_current_stage": True}
        return {"status": "blocked", "safe_to_move": False, "clicked": False}

    result = run_detector_setup_workflow(invoke_tool=invoke, wait_provider=lambda _s: None)
    assert result["status"] == "failed"
    assert calls == [
        "xtal_is_detector_setup_stage",
        "xtal_move_to_full_inserted_position_if_clear",
    ]
