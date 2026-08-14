from __future__ import annotations

from ebsd_agent.config import AgentConfig
from ebsd_agent.controller import PHASE_ORDER, WorkflowController
from ebsd_agent.llm_agent import AgentDecision, LlmWorkflowAgent, PHASE_ACTION
from ebsd_agent.registry import ToolRegistry


class SuccessfulController(WorkflowController):
    def _run_open_phase(self, phase):
        return {"workflow": phase, "status": "success", "phase": phase.upper() + "_SUCCEEDED"}


def _controller():
    opened = []
    registry = ToolRegistry()

    def open_stage(target_stage):
        opened.append(target_stage)
        return {"status": "success", "target_stage": target_stage, "clicked": True}

    registry.register("xtal_open_stage", open_stage, description="test")
    return SuccessfulController(registry, AgentConfig(), wait_provider=lambda _s: None), opened


def test_deterministic_complete_controller_owns_phase_order() -> None:
    controller, opened = _controller()
    result = controller.run_complete()
    assert result["status"] == "success"
    assert [row["workflow"] for row in result["phases"]] == list(PHASE_ORDER)
    assert opened == [
        "detector_setup",
        "live_points_inspection",
        "map_acquisition",
        "map_inspection",
    ]


class ExpectedPlanner:
    def __init__(self):
        self.actions = []

    def choose_action(self, expected_action, state):
        self.actions.append(expected_action)
        return AgentDecision(expected_action, {}, {"test": True})


def test_llm_mode_can_only_authorize_the_same_ordered_controllers() -> None:
    controller, _opened = _controller()
    planner = ExpectedPlanner()
    result = LlmWorkflowAgent(controller, planner).run()
    assert result["status"] == "success"
    assert planner.actions == [PHASE_ACTION[phase] for phase in PHASE_ORDER]


class SkippingPlanner:
    def choose_action(self, expected_action, state):
        return AgentDecision("run_file_export", {}, {})


def test_llm_cannot_skip_authoritative_phase_order() -> None:
    controller, opened = _controller()
    result = LlmWorkflowAgent(controller, SkippingPlanner()).run()
    assert result["status"] == "failed"
    assert opened == []
