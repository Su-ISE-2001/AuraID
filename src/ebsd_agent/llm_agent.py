from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Protocol

from .config import LlmConfig, config_to_dict
from .controller import PHASE_ORDER, WorkflowController


PHASE_ACTION = {
    "detector_setup": "run_detector_setup",
    "live_points_inspection": "run_live_points_inspection",
    "map_acquisition": "run_map_acquisition",
    "file_export": "run_file_export",
}


@dataclass(frozen=True)
class AgentDecision:
    action: str
    arguments: dict[str, Any]
    raw: dict[str, Any]


class PhasePlanner(Protocol):
    def choose_action(
        self, expected_action: str, state: dict[str, Any]
    ) -> AgentDecision: ...


class OpenAICompatiblePlanner:
    """Optional OpenAI-SDK adapter for OpenAI-compatible function calling."""

    def __init__(self, config: LlmConfig) -> None:
        if config.model == "your-function-calling-model":
            raise ValueError("Set llm.model in config.json before using --mode llm")
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError('LLM mode requires: pip install -e ".[llm]"') from exc
        kwargs: dict[str, Any] = {
            "api_key": config.api_key(),
            "timeout": config.timeout_s,
        }
        if config.base_url:
            kwargs["base_url"] = config.base_url
        self._client = OpenAI(**kwargs)
        self._model = config.model

    def choose_action(self, expected_action: str, state: dict[str, Any]) -> AgentDecision:
        tool = {
            "type": "function",
            "function": {
                "name": expected_action,
                "description": (
                    "Run the next authorized xTALView workflow phase. The deterministic "
                    "controller owns all GUI coordinates, safety gates, waits, and verification."
                ),
                "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
            },
        }
        response = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are an EBSD workflow planner. Call only the supplied function. "
                        "Never invent GUI coordinates or skip the workflow state machine."
                    ),
                },
                {
                    "role": "user",
                    "content": json.dumps(
                        {"expected_action": expected_action, "workflow_state": state},
                        ensure_ascii=False,
                    ),
                },
            ],
            tools=[tool],
            tool_choice="required",
        )
        message = response.choices[0].message
        calls = list(message.tool_calls or [])
        if len(calls) != 1:
            raise RuntimeError(f"LLM must return exactly one tool call; received {len(calls)}")
        function = calls[0].function
        try:
            arguments = json.loads(function.arguments or "{}")
        except json.JSONDecodeError as exc:
            raise RuntimeError("LLM returned invalid function arguments JSON") from exc
        if not isinstance(arguments, dict):
            raise RuntimeError("LLM function arguments must be an object")
        return AgentDecision(
            action=str(function.name),
            arguments=arguments,
            raw={"response_id": getattr(response, "id", None), "content": message.content},
        )


class LlmWorkflowAgent:
    """LLM-driven phase selection with an immutable deterministic safety boundary."""

    def __init__(self, controller: WorkflowController, planner: PhasePlanner) -> None:
        self.controller = controller
        self.planner = planner

    def run(self) -> dict[str, Any]:
        started = datetime.now(timezone.utc).isoformat()
        completed: list[str] = []
        phase_results: list[dict[str, Any]] = []
        decisions: list[dict[str, Any]] = []
        for phase in PHASE_ORDER:
            expected = PHASE_ACTION[phase]
            decision = self.planner.choose_action(
                expected,
                {
                    "completed_phases": list(completed),
                    "next_phase": phase,
                    "requested_material_phases": list(self.controller.config.phases),
                },
            )
            decisions.append(
                {"expected": expected, "action": decision.action, "arguments": decision.arguments, "raw": decision.raw}
            )
            if decision.action != expected or decision.arguments:
                return {
                    "workflow": "xtalview_complete_llm",
                    "mode": "llm",
                    "status": "failed",
                    "failed_phase": phase,
                    "error": "llm_action_violated_authoritative_phase_contract",
                    "started_at_utc": started,
                    "finished_at_utc": datetime.now(timezone.utc).isoformat(),
                    "config": config_to_dict(self.controller.config),
                    "decisions": decisions,
                    "phases": phase_results,
                }
            result = self.controller.run_phase(phase)
            phase_results.append(result)
            if result.get("status") != "success":
                return {
                    "workflow": "xtalview_complete_llm",
                    "mode": "llm",
                    "status": "failed",
                    "failed_phase": phase,
                    "started_at_utc": started,
                    "finished_at_utc": datetime.now(timezone.utc).isoformat(),
                    "config": config_to_dict(self.controller.config),
                    "decisions": decisions,
                    "phases": phase_results,
                }
            completed.append(phase)
        return {
            "workflow": "xtalview_complete_llm",
            "mode": "llm",
            "status": "success",
            "final_phase": "EXPORT_SUCCEEDED",
            "started_at_utc": started,
            "finished_at_utc": datetime.now(timezone.utc).isoformat(),
            "config": config_to_dict(self.controller.config),
            "decisions": decisions,
            "phases": phase_results,
        }


__all__ = [
    "AgentDecision",
    "LlmWorkflowAgent",
    "OpenAICompatiblePlanner",
    "PHASE_ACTION",
    "PhasePlanner",
]
