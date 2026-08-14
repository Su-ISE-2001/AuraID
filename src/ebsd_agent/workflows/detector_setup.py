from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Any, Callable


InvokeTool = Callable[[str, dict[str, Any]], dict[str, Any]]
WaitProvider = Callable[[float], None]


@dataclass(frozen=True)
class DetectorSetupWorkflowConfig:
    after_full_wait_s: float = 10.0
    after_new_image_wait_s: float = 5.0
    processing_poll_interval_s: float = 5.0
    processing_start_timeout_s: float = 30.0
    processing_end_timeout_s: float = 600.0
    processing_idle_confirmations: int = 2

    def __post_init__(self) -> None:
        if min(self.after_full_wait_s, self.after_new_image_wait_s) < 0:
            raise ValueError("fixed waits cannot be negative")
        if self.processing_poll_interval_s <= 0:
            raise ValueError("processing_poll_interval_s must be positive")
        if self.processing_start_timeout_s < 0 or self.processing_end_timeout_s <= 0:
            raise ValueError("processing timeouts are invalid")
        if self.processing_idle_confirmations < 1:
            raise ValueError("processing_idle_confirmations must be positive")


def run_detector_setup_workflow(
    *,
    invoke_tool: InvokeTool,
    wait_provider: WaitProvider = time.sleep,
    config: DetectorSetupWorkflowConfig | None = None,
) -> dict[str, Any]:
    """Run collision-gated Full insertion, image acquisition, and flat-field calibration."""

    cfg = config or DetectorSetupWorkflowConfig()
    trace: list[dict[str, Any]] = []

    def invoke(name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        result = dict(invoke_tool(name, dict(arguments or {})))
        trace.append({"function": name, "arguments": arguments or {}, "result": result})
        return result

    def require(step: str, result: dict[str, Any], predicate) -> None:
        if not predicate(result):
            raise DetectorSetupWorkflowError(step, result)

    try:
        stage = invoke("xtal_is_detector_setup_stage")
        require("verify_detector_setup_stage", stage, lambda row: row.get("is_current_stage") is True)

        moved = invoke("xtal_move_to_full_inserted_position_if_clear")
        require(
            "move_to_full_inserted_position_if_clear",
            moved,
            lambda row: row.get("status") == "success"
            and row.get("safe_to_move") is True
            and row.get("clicked") is True,
        )
        wait_provider(cfg.after_full_wait_s)

        acquired = invoke("xtal_acquire_new_image")
        require("acquire_new_image", acquired, _clicked)
        wait_provider(cfg.after_new_image_wait_s)

        calibrated = invoke("xtal_flat_field_calibration_run")
        require("flat_field_calibration_run", calibrated, _clicked)
        processing = _wait_for_processing_cycle(invoke, wait_provider, cfg)
        return {
            "workflow": "detector_setup",
            "status": "success",
            "phase": "DETECTOR_SETUP_SUCCEEDED",
            "minimum_clearance_px": moved.get("minimum_clearance_px"),
            "processing": processing,
            "config": asdict(cfg),
            "trace": trace,
            "error": None,
        }
    except DetectorSetupWorkflowError as exc:
        return {
            "workflow": "detector_setup",
            "status": "failed",
            "phase": "DETECTOR_SETUP_FAILED",
            "config": asdict(cfg),
            "trace": trace,
            "error": {"step": exc.step, "result": exc.result},
        }


def _wait_for_processing_cycle(invoke, wait_provider, cfg):
    poll_s = cfg.processing_poll_interval_s
    start_polls = int(cfg.processing_start_timeout_s // poll_s) + 1
    polls = 0
    for index in range(start_polls):
        row = invoke("xtal_is_processing", None)
        polls += 1
        if row.get("status") != "success" or not isinstance(row.get("is_processing"), bool):
            raise DetectorSetupWorkflowError("processing_observation_failed", row)
        if row["is_processing"]:
            break
        if index < start_polls - 1:
            wait_provider(poll_s)
    else:
        raise DetectorSetupWorkflowError("processing_start_timeout", {"polls": polls})

    idle_count = 0
    end_polls = int(cfg.processing_end_timeout_s // poll_s)
    for _index in range(end_polls):
        wait_provider(poll_s)
        row = invoke("xtal_is_processing", None)
        polls += 1
        if row.get("status") != "success" or not isinstance(row.get("is_processing"), bool):
            raise DetectorSetupWorkflowError("processing_observation_failed", row)
        idle_count = 0 if row["is_processing"] else idle_count + 1
        if idle_count >= cfg.processing_idle_confirmations:
            return {"processing_seen": True, "idle_confirmations": idle_count, "polls": polls}
    raise DetectorSetupWorkflowError("processing_end_timeout", {"polls": polls})


def _clicked(result: dict[str, Any]) -> bool:
    return result.get("status") == "success" and result.get("clicked") is True


class DetectorSetupWorkflowError(RuntimeError):
    def __init__(self, step: str, result: dict[str, Any]) -> None:
        super().__init__(step)
        self.step = step
        self.result = result


__all__ = ["DetectorSetupWorkflowConfig", "run_detector_setup_workflow"]
