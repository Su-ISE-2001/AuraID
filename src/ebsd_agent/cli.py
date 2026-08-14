from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from . import __version__
from .config import load_config
from .controller import WorkflowController, save_workflow_result
from .llm_agent import LlmWorkflowAgent, OpenAICompatiblePlanner
from .runtime import prepare_live_registry
from .validation import validate_packaged_project


PHASE_ALIASES = {
    "detector-setup": "detector_setup",
    "live-points-inspection": "live_points_inspection",
    "map-acquisition": "map_acquisition",
    "export": "file_export",
}


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "validate":
            return _emit(validate_packaged_project())
        if args.command == "run":
            return _run(args)
        if args.command == "run-phase":
            return _run_phase(args)
        parser.error("a command is required")
    except Exception as exc:
        error = {
            "status": "error",
            "error_type": type(exc).__name__,
            "message": str(exc),
            "live_gui_events_dispatched": False
            if args.command == "validate"
            else "execution_may_have_started; inspect workflow artifacts",
        }
        print(json.dumps(error, ensure_ascii=False, indent=2), file=sys.stderr)
        return 2
    return 2


def _run(args: argparse.Namespace) -> int:
    _require_execute(args)
    config = load_config(args.config)
    registry, preflight = prepare_live_registry(config)
    controller = WorkflowController(registry, config)
    if args.mode == "llm":
        planner = OpenAICompatiblePlanner(config.llm)
        result = LlmWorkflowAgent(controller, planner).run()
    else:
        result = controller.run_complete()
        result["mode"] = "deterministic"
    result["preflight"] = preflight
    result_path = save_workflow_result(result, config.artifacts_dir)
    result["result_path"] = str(result_path)
    return _emit(result)


def _run_phase(args: argparse.Namespace) -> int:
    _require_execute(args)
    config = load_config(args.config)
    registry, preflight = prepare_live_registry(config)
    result = WorkflowController(registry, config).run_phase(PHASE_ALIASES[args.phase])
    result["mode"] = "deterministic_single_phase"
    result["preflight"] = preflight
    result_path = save_workflow_result(result, config.artifacts_dir)
    result["result_path"] = str(result_path)
    return _emit(result)


def _require_execute(args: argparse.Namespace) -> None:
    if not args.execute:
        raise ValueError(
            "Live workflow execution is disabled. Re-run with --execute after checking config.json; "
            "this launch flag is not an in-workflow human confirmation."
        )


def _emit(payload: dict[str, Any]) -> int:
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if payload.get("status") == "success" else 1


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ebsd-agent",
        description="Standalone xTALView EBSD workflow automation",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command")

    sub.add_parser(
        "validate",
        help="Validate the installed package and packaged profiles without GUI events.",
    )
    run = sub.add_parser("run", help="Run Detector Setup through export.")
    _add_live_arguments(run)
    run.add_argument("--mode", choices=("deterministic", "llm"), default="deterministic")

    phase = sub.add_parser("run-phase", help="Run one independently testable workflow phase.")
    _add_live_arguments(phase)
    phase.add_argument("phase", choices=tuple(PHASE_ALIASES))
    return parser


def _add_live_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config", type=Path, default=Path("config.json"))
    parser.add_argument(
        "--execute",
        action="store_true",
        help="Authorize this process to dispatch the configured xTALView GUI actions.",
    )


if __name__ == "__main__":
    raise SystemExit(main())
