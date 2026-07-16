from __future__ import annotations

import argparse
import importlib
import json
import sys
import time
import traceback
import uuid
from pathlib import Path
from typing import Any

from .config import WorkspaceConfig
from .context import WorkflowContext
from .types import WorkflowAbort, WorkflowFail, WorkflowResult


def import_entrypoint(entrypoint: str) -> Any:
    module_name, object_name = entrypoint.split(":", 1)
    module = importlib.import_module(module_name)
    return getattr(module, object_name)


def create_run_dir(config: WorkspaceConfig) -> tuple[str, Path]:
    run_id = "run_" + time.strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
    base = config.root / config.runtime("artifact_dir", "runs")
    run_dir = base / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_id, run_dir


def run_workspace(workspace_path: str | Path, entry_method: str | None = None) -> WorkflowResult:
    config = WorkspaceConfig.load(workspace_path)
    for rel_path in config.python_paths():
        abs_path = str((config.root / rel_path).resolve())
        if abs_path not in sys.path:
            sys.path.insert(0, abs_path)
    root_path = str(config.root)
    if root_path not in sys.path:
        sys.path.insert(0, root_path)

    run_id, run_dir = create_run_dir(config)
    ctx = WorkflowContext(config, run_id, run_dir)
    ctx.trace.event("workflow.start", name=config.data.get("id"), outputs={"run_dir": str(run_dir)})

    try:
        entry = import_entrypoint(config.entrypoint)
        workflow = entry() if isinstance(entry, type) else entry
        method_name = entry_method or "run"
        if callable(workflow) and not hasattr(workflow, method_name):
            result = workflow(ctx)
        else:
            result = getattr(workflow, method_name)(ctx)
        if not isinstance(result, WorkflowResult):
            result = WorkflowResult(status="success", data={"return": repr(result)})
        ctx.state.save_final()
        result_payload = {"status": result.status, "data": result.data, "run_id": run_id, "run_dir": str(run_dir)}
        (run_dir / "result.json").write_text(json.dumps(result_payload, ensure_ascii=False, indent=2), encoding="utf-8")
        ctx.trace.event("workflow.end", status=result.status, outputs=result_payload)
        return result
    except WorkflowFail as exc:
        ctx.state.set("failure", {"reason": exc.reason, "details": exc.details})
        ctx.state.save_final()
        payload = {"status": "failed", "reason": exc.reason, "details": exc.details, "run_id": run_id, "run_dir": str(run_dir)}
        (run_dir / "result.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        ctx.trace.event("workflow.end", status="failed", diagnostics=payload)
        return WorkflowResult(status="failed", data=payload)
    except WorkflowAbort as exc:
        ctx.state.set("abort", {"reason": exc.reason, "details": exc.details})
        ctx.state.save_final()
        payload = {"status": "aborted", "reason": exc.reason, "details": exc.details, "run_id": run_id, "run_dir": str(run_dir)}
        (run_dir / "result.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        ctx.trace.event("workflow.end", status="aborted", diagnostics=payload)
        return WorkflowResult(status="aborted", data=payload)
    except Exception as exc:
        ctx.state.set("error", {"message": str(exc)})
        ctx.state.save_final()
        payload = {
            "status": "error",
            "error": str(exc),
            "traceback": traceback.format_exc(),
            "run_id": run_id,
            "run_dir": str(run_dir),
        }
        (run_dir / "result.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        ctx.trace.event("error", status="error", diagnostics=payload)
        ctx.trace.event("workflow.end", status="error", diagnostics=payload)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AuraID2 v3 Python workflow")
    parser.add_argument("--workspace", default="workspace.yaml")
    parser.add_argument("--entry", default=None, help="Optional workflow method, e.g. smoke")
    args = parser.parse_args()
    result = run_workspace(args.workspace, entry_method=args.entry)
    print(json.dumps({"status": result.status, "data": result.data}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
