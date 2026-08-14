from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Any, Callable


InvokeTool = Callable[[str, dict[str, Any]], dict[str, Any]]
WaitProvider = Callable[[float], None]


@dataclass(frozen=True)
class LivePointsWorkflowConfig:
    processing_poll_interval_s: float = 5.0
    processing_start_timeout_s: float = 30.0
    processing_end_timeout_s: float = 600.0
    processing_idle_confirmations: int = 2

    def __post_init__(self) -> None:
        if self.processing_poll_interval_s <= 0:
            raise ValueError("processing_poll_interval_s must be positive")
        if self.processing_start_timeout_s < 0 or self.processing_end_timeout_s <= 0:
            raise ValueError("processing timeouts are invalid")
        if self.processing_idle_confirmations < 1:
            raise ValueError("processing_idle_confirmations must be positive")


def run_live_points_inspection_workflow(
    phases: list[str] | tuple[str, ...],
    *,
    invoke_tool: InvokeTool,
    wait_provider: WaitProvider = time.sleep,
    config: LivePointsWorkflowConfig | None = None,
) -> dict[str, Any]:
    """Run the deterministic Live Points function-call sequence."""

    cfg = config or LivePointsWorkflowConfig()
    trace: list[dict[str, Any]] = []

    def invoke(name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        result = dict(invoke_tool(name, dict(arguments or {})))
        trace.append({"function": name, "arguments": arguments or {}, "result": result})
        return result

    def require(name: str, result: dict[str, Any], predicate: Callable[[dict[str, Any]], bool]) -> None:
        if not predicate(result):
            raise LivePointsWorkflowError(name, result)

    try:
        stage = invoke("xtal_is_live_points_inspection_stage")
        require("verify_live_points_stage", stage, lambda row: row.get("is_current_stage") is True)

        opened = invoke("xtal_add_phases")
        require("open_add_phases", opened, _clicked)

        selected = invoke("xtal_select_phases", {"phases": list(phases)})
        require(
            "select_phases",
            selected,
            lambda row: row.get("status") == "success"
            and list(row.get("selected_phases") or []) == list(phases),
        )

        added = invoke("xtal_add_to_active_phases")
        require("add_to_active_phases", added, _clicked)

        closed = invoke("xtal_close_add_phases")
        require("close_add_phases", closed, _clicked)

        started = invoke("xtal_single_pattern_acquisition")
        require("single_pattern_acquisition", started, _clicked)

        processing = _wait_for_processing_cycle(invoke, wait_provider, cfg)

        iq = invoke("xtal_collect_five_point_index_quality")
        require(
            "collect_five_point_index_quality",
            iq,
            lambda row: row.get("passed") is True
            and float(row.get("mean_index_quality", 0.0)) > 25.0,
        )
        return {
            "workflow": "live_points_inspection",
            "status": "success",
            "phase": "LIVE_POINTS_INSPECTION_SUCCEEDED",
            "requested_phases": list(phases),
            "mean_index_quality": iq["mean_index_quality"],
            "processing": processing,
            "config": asdict(cfg),
            "trace": trace,
            "error": None,
        }
    except LivePointsWorkflowError as exc:
        return {
            "workflow": "live_points_inspection",
            "status": "failed",
            "phase": "LIVE_POINTS_INSPECTION_FAILED",
            "requested_phases": list(phases),
            "config": asdict(cfg),
            "trace": trace,
            "error": {"step": exc.step, "result": exc.result},
        }


def _wait_for_processing_cycle(
    invoke: Callable[[str, dict[str, Any] | None], dict[str, Any]],
    wait_provider: WaitProvider,
    cfg: LivePointsWorkflowConfig,
) -> dict[str, Any]:
    poll_s = cfg.processing_poll_interval_s
    start_polls = int(cfg.processing_start_timeout_s // poll_s) + 1
    processing_seen = False
    polls = 0
    for index in range(start_polls):
        row = invoke("xtal_is_processing", None)
        polls += 1
        if row.get("status") != "success" or not isinstance(row.get("is_processing"), bool):
            raise LivePointsWorkflowError("processing_observation_failed", row)
        if row["is_processing"]:
            processing_seen = True
            break
        if index < start_polls - 1:
            wait_provider(poll_s)
    if not processing_seen:
        raise LivePointsWorkflowError("processing_start_timeout", {"polls": polls})

    idle_count = 0
    end_polls = int(cfg.processing_end_timeout_s // poll_s)
    for _index in range(end_polls):
        wait_provider(poll_s)
        row = invoke("xtal_is_processing", None)
        polls += 1
        if row.get("status") != "success" or not isinstance(row.get("is_processing"), bool):
            raise LivePointsWorkflowError("processing_observation_failed", row)
        idle_count = 0 if row["is_processing"] else idle_count + 1
        if idle_count >= cfg.processing_idle_confirmations:
            return {
                "processing_seen": True,
                "idle_confirmations": idle_count,
                "polls": polls,
            }
    raise LivePointsWorkflowError("processing_end_timeout", {"polls": polls})


def _clicked(result: dict[str, Any]) -> bool:
    return result.get("status") == "success" and result.get("clicked") is True


class LivePointsWorkflowError(RuntimeError):
    def __init__(self, step: str, result: dict[str, Any]) -> None:
        super().__init__(step)
        self.step = step
        self.result = result
