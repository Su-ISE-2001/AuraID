from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .config import AgentConfig, config_to_dict
from .registry import ToolRegistry
from .workflows import (
    DetectorSetupWorkflowConfig,
    LivePointsWorkflowConfig,
    MapAcquisitionWorkflowConfig,
    run_detector_setup_workflow,
    run_file_export_workflow,
    run_live_points_inspection_workflow,
    run_map_acquisition_workflow,
)


PHASE_ORDER = ("detector_setup", "live_points_inspection", "map_acquisition", "file_export")
PHASE_STAGE = {
    "detector_setup": "detector_setup",
    "live_points_inspection": "live_points_inspection",
    "map_acquisition": "map_acquisition",
    "file_export": "map_inspection",
}
WaitProvider = Callable[[float], None]


class WorkflowController:
    """Authoritative four-phase state machine used by both execution modes."""

    def __init__(
        self,
        registry: ToolRegistry,
        config: AgentConfig,
        *,
        wait_provider: WaitProvider = time.sleep,
    ) -> None:
        self.registry = registry
        self.config = config
        self.wait_provider = wait_provider

    def run_phase(self, phase: str) -> dict[str, Any]:
        if phase not in PHASE_ORDER:
            raise ValueError(f"Unknown workflow phase {phase!r}")
        navigation = self.registry.invoke(
            "xtal_open_stage", {"target_stage": PHASE_STAGE[phase]}
        )
        if navigation.get("status") != "success":
            return {
                "workflow": phase,
                "status": "failed",
                "phase": f"{phase.upper()}_FAILED",
                "navigation": navigation,
                "error": {"step": "open_required_stage", "result": navigation},
            }
        try:
            result = self._run_open_phase(phase)
        except Exception as exc:
            result = {
                "workflow": phase,
                "status": "failed",
                "phase": f"{phase.upper()}_FAILED",
                "error": {
                    "step": "unhandled_tool_error",
                    "type": type(exc).__name__,
                    "message": str(exc),
                },
                "trace": [],
            }
        result["navigation"] = navigation
        return result

    def run_complete(self) -> dict[str, Any]:
        started = datetime.now(timezone.utc).isoformat()
        phase_results: list[dict[str, Any]] = []
        for phase in PHASE_ORDER:
            result = self.run_phase(phase)
            phase_results.append(result)
            if result.get("status") != "success":
                return {
                    "workflow": "xtalview_complete",
                    "status": "failed",
                    "failed_phase": phase,
                    "started_at_utc": started,
                    "finished_at_utc": datetime.now(timezone.utc).isoformat(),
                    "config": config_to_dict(self.config),
                    "phases": phase_results,
                }
        return {
            "workflow": "xtalview_complete",
            "status": "success",
            "final_phase": "EXPORT_SUCCEEDED",
            "started_at_utc": started,
            "finished_at_utc": datetime.now(timezone.utc).isoformat(),
            "config": config_to_dict(self.config),
            "phases": phase_results,
        }

    def _run_open_phase(self, phase: str) -> dict[str, Any]:
        processing = self.config.processing
        invoke = lambda name, arguments: self.registry.invoke(name, arguments)
        if phase == "detector_setup":
            return run_detector_setup_workflow(
                invoke_tool=invoke,
                wait_provider=self.wait_provider,
                config=DetectorSetupWorkflowConfig(
                    processing_poll_interval_s=processing.poll_interval_s,
                    processing_start_timeout_s=processing.start_timeout_s,
                    processing_end_timeout_s=processing.detector_end_timeout_s,
                    processing_idle_confirmations=processing.idle_confirmations,
                ),
            )
        if phase == "live_points_inspection":
            return run_live_points_inspection_workflow(
                self.config.phases,
                invoke_tool=invoke,
                wait_provider=self.wait_provider,
                config=LivePointsWorkflowConfig(
                    processing_poll_interval_s=processing.poll_interval_s,
                    processing_start_timeout_s=processing.start_timeout_s,
                    processing_end_timeout_s=processing.live_points_end_timeout_s,
                    processing_idle_confirmations=processing.idle_confirmations,
                ),
            )
        if phase == "map_acquisition":
            return run_map_acquisition_workflow(
                invoke_tool=invoke,
                wait_provider=self.wait_provider,
                config=MapAcquisitionWorkflowConfig(
                    desired_time_min_minutes=self.config.map.desired_min_minutes,
                    desired_time_max_minutes=self.config.map.desired_max_minutes,
                    processing_poll_interval_s=processing.poll_interval_s,
                    processing_start_timeout_s=processing.start_timeout_s,
                    processing_end_timeout_s=processing.map_end_timeout_s,
                    processing_idle_confirmations=processing.idle_confirmations,
                ),
            )
        return run_file_export_workflow(invoke_tool=invoke)


def save_workflow_result(result: dict[str, Any], artifacts_dir: str | Path) -> Path:
    output = Path(artifacts_dir)
    output.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    target = output / f"workflow_result_{timestamp}.json"
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return target


__all__ = ["PHASE_ORDER", "WorkflowController", "save_workflow_result"]
