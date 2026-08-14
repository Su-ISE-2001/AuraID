from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Any, Callable


InvokeTool = Callable[[str, dict[str, Any]], dict[str, Any]]
WaitProvider = Callable[[float], None]


@dataclass(frozen=True)
class MapAcquisitionWorkflowConfig:
    desired_time_min_minutes: float = 5.0
    desired_time_max_minutes: float = 10.0
    processing_poll_interval_s: float = 5.0
    processing_start_timeout_s: float = 30.0
    processing_end_timeout_s: float = 3600.0
    processing_idle_confirmations: int = 2

    def __post_init__(self) -> None:
        if self.desired_time_min_minutes <= 0:
            raise ValueError("desired_time_min_minutes must be positive")
        if self.desired_time_max_minutes < self.desired_time_min_minutes:
            raise ValueError("desired time range is invalid")
        if self.processing_poll_interval_s <= 0:
            raise ValueError("processing_poll_interval_s must be positive")
        if self.processing_start_timeout_s < 0 or self.processing_end_timeout_s <= 0:
            raise ValueError("processing timeouts are invalid")
        if self.processing_idle_confirmations < 1:
            raise ValueError("processing_idle_confirmations must be positive")


def run_map_acquisition_workflow(
    *,
    invoke_tool: InvokeTool,
    wait_provider: WaitProvider = time.sleep,
    config: MapAcquisitionWorkflowConfig | None = None,
) -> dict[str, Any]:
    """Run the deterministic xTALView Map Acquisition function-call sequence."""

    cfg = config or MapAcquisitionWorkflowConfig()
    trace: list[dict[str, Any]] = []

    def invoke(name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        result = dict(invoke_tool(name, dict(arguments or {})))
        trace.append({"function": name, "arguments": arguments or {}, "result": result})
        return result

    def require(step: str, result: dict[str, Any], predicate) -> None:
        if not predicate(result):
            raise MapAcquisitionWorkflowError(step, result)

    try:
        stage = invoke("xtal_is_map_acquisition_stage")
        require("verify_map_acquisition_stage", stage, lambda row: row.get("is_current_stage") is True)

        full_screen = invoke("xtal_select_full_screen_map")
        require("select_full_screen_map", full_screen, _clicked)

        fixed_size = invoke("xtal_enable_fixed_map_size")
        require(
            "enable_fixed_map_size",
            fixed_size,
            lambda row: row.get("status") == "success" and row.get("is_checked") is True,
        )

        adjusted = invoke(
            "xtal_adjust_map_step_size_for_time",
            {
                "desired_min_minutes": cfg.desired_time_min_minutes,
                "desired_max_minutes": cfg.desired_time_max_minutes,
            },
        )
        desired_min_s = int(round(cfg.desired_time_min_minutes * 60))
        desired_max_s = int(round(cfg.desired_time_max_minutes * 60))
        require(
            "adjust_map_step_size_for_time",
            adjusted,
            lambda row: row.get("status") == "success"
            and desired_min_s
            <= int((row.get("final_readout") or {}).get("total_acquisition_time_s", -1))
            <= desired_max_s,
        )

        retract = invoke("xtal_enable_retract_ebsd_detector_after_acquisition")
        require(
            "enable_retract_after_acquisition",
            retract,
            lambda row: row.get("status") == "success" and row.get("is_checked") is True,
        )

        started = invoke("xtal_start_map_acquisition")
        require("start_map_acquisition", started, _clicked)

        processing = _wait_for_processing_cycle(invoke, wait_provider, cfg)
        final_readout = adjusted["final_readout"]
        return {
            "workflow": "map_acquisition",
            "status": "success",
            "phase": "MAP_ACQUISITION_SUCCEEDED",
            "total_acquisition_time_s": final_readout["total_acquisition_time_s"],
            "step_size_nm": final_readout["step_size_nm"],
            "processing": processing,
            "config": asdict(cfg),
            "trace": trace,
            "error": None,
        }
    except MapAcquisitionWorkflowError as exc:
        return {
            "workflow": "map_acquisition",
            "status": "failed",
            "phase": "MAP_ACQUISITION_FAILED",
            "config": asdict(cfg),
            "trace": trace,
            "error": {"step": exc.step, "result": exc.result},
        }


def _wait_for_processing_cycle(invoke, wait_provider, cfg: MapAcquisitionWorkflowConfig) -> dict[str, Any]:
    poll_s = cfg.processing_poll_interval_s
    start_polls = int(cfg.processing_start_timeout_s // poll_s) + 1
    polls = 0
    for index in range(start_polls):
        row = invoke("xtal_is_processing", None)
        polls += 1
        if row.get("status") != "success" or not isinstance(row.get("is_processing"), bool):
            raise MapAcquisitionWorkflowError("processing_observation_failed", row)
        if row["is_processing"]:
            break
        if index < start_polls - 1:
            wait_provider(poll_s)
    else:
        raise MapAcquisitionWorkflowError("processing_start_timeout", {"polls": polls})

    idle_count = 0
    end_polls = int(cfg.processing_end_timeout_s // poll_s)
    for _index in range(end_polls):
        wait_provider(poll_s)
        row = invoke("xtal_is_processing", None)
        polls += 1
        if row.get("status") != "success" or not isinstance(row.get("is_processing"), bool):
            raise MapAcquisitionWorkflowError("processing_observation_failed", row)
        idle_count = 0 if row["is_processing"] else idle_count + 1
        if idle_count >= cfg.processing_idle_confirmations:
            return {
                "processing_seen": True,
                "idle_confirmations": idle_count,
                "polls": polls,
            }
    raise MapAcquisitionWorkflowError("processing_end_timeout", {"polls": polls})


def _clicked(result: dict[str, Any]) -> bool:
    return result.get("status") == "success" and result.get("clicked") is True


class MapAcquisitionWorkflowError(RuntimeError):
    def __init__(self, step: str, result: dict[str, Any]) -> None:
        super().__init__(step)
        self.step = step
        self.result = result


__all__ = ["MapAcquisitionWorkflowConfig", "run_map_acquisition_workflow"]
