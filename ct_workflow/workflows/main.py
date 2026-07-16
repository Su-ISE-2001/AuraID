from __future__ import annotations

from auraid2_workflow_sdk import WorkflowResult
from workflow_lib.zeiss_legacy_runner import run_legacy_zeiss_script


class CtPowderWorkflow:
    """ZEISS powder CT workflow converted from the legacy Python script."""

    def smoke(self, ctx):
        health = ctx.gui.health()
        obs = ctx.gui.screenshot()
        ctx.state.patch({"runtime_health": health, "smoke_screenshot": obs.screenshot_path})
        return WorkflowResult(
            status="success",
            data={"health": health, "screenshot": obs.screenshot_path, "run_dir": str(ctx.run_dir)},
        )

    def run(self, ctx):
        with ctx.trace.span("zeiss_powder_ct_legacy"):
            result = run_legacy_zeiss_script(ctx)
        return WorkflowResult(status="success", data={**result, "run_dir": str(ctx.run_dir)})
