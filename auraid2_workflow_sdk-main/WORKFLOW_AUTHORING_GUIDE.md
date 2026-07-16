# Workflow Authoring Guide

This document is for a human developer or a new LLM that needs to create an AuraID2 v3 workflow.

An AuraID2 workflow is a Python program that controls a real desktop application through standardized APIs. The workflow owns the business logic: loops, retries, visual checks, CV functions, parameter tuning, and recovery choices all live in Python. The GUI Runtime does not understand the application and does not plan actions. It only takes screenshots and executes deterministic primitives like click, drag, scroll, type, hotkey, and wait.

The usual shape is: start the GUI Runtime in the desktop environment, then run a workflow project through `auraid2_workflow_sdk`. The workflow receives a `ctx` object. All external side effects go through `ctx.gui`, `ctx.agent`, `ctx.state`, `ctx.artifacts`, `ctx.trace`, and `ctx.call.python`. This keeps a free Python control flow while still producing a standard trace that Studio can display.

For a human operator, a workflow should be understandable from a short paragraph before looking at code. For example: "This SEM workflow selects a sample area, autofocuses, detects a target with CV, sets magnification, tunes SE gain, searches focus with the scroll wheel, captures an image, saves it, and returns to video mode." Write this description in the workflow README or at the top of the main workflow file.

## Project Structure

A workflow project should look like this:

```text
my_workflow_project/
  README.md
  workspace.yaml
  requirements.txt
  run_workflow.py              # optional thin wrapper
  workflows/
    main.py
  workflow_lib/
    cv.py
    policies.py
    coordinate_utils.py
  prompts/
    plan_target.md
    judge_quality.md
  runs/                        # generated, do not commit
```

`workflows/` contains the workflow entrypoint and high-level control flow.

`workflow_lib/` contains workflow-specific helper code: CV, coordinate sampling, policy functions, legacy adapters, and domain-specific utilities.

`prompts/` contains prompts for multimodal/Codex decision calls.

`runs/` contains generated traces and artifacts. It should not be versioned.

## workspace.yaml

`workspace.yaml` describes configuration, not control flow. For MVP it can be JSON-compatible YAML:

```json
{
  "id": "my-workflow",
  "title": "My Workflow",
  "version": "0.1.0",
  "entrypoint": "workflows.main:MyWorkflow",
  "runtime": {
    "gui_endpoint": "http://127.0.0.1:8765",
    "artifact_dir": "runs"
  },
  "python": {
    "paths": [".", "workflows", "workflow_lib"],
    "requirements": ["pillow", "opencv-python", "numpy"]
  },
  "regions": {
    "main_view": [0.10, 0.10, 0.80, 0.80]
  },
  "controls": {
    "start_button": [0.90, 0.10, 0.96, 0.14]
  },
  "defaults": {
    "max_retries": 5,
    "poll_interval_s": 1.0
  }
}
```

Use `regions` for image areas that are cropped or analyzed. Use `controls` for fixed GUI elements that workflow code may click, drag, or scroll. Use `defaults` for tunable numbers.

## Entrypoint

The entrypoint can be a class:

```python
from auraid2_workflow_sdk import WorkflowResult


class MyWorkflow:
    def smoke(self, ctx):
        health = ctx.gui.health()
        obs = ctx.gui.screenshot(crops={"main_view": ctx.config.region("main_view")})
        ctx.state.patch({"health": health, "screenshot": obs.screenshot_path})
        return WorkflowResult(status="success", data={"run_dir": str(ctx.run_dir)})

    def run(self, ctx):
        with ctx.trace.span("my_workflow"):
            self.step_one(ctx)
            self.step_two(ctx)
        return WorkflowResult(status="success")
```

The default runner calls `run(ctx)`. Use `--entry smoke` or another method name to call a different entrypoint:

```powershell
python C:\Users\Zeptools\Desktop\auraid2_workflow_sdk\run_workflow.py --workspace C:\path\to\workflow\workspace.yaml --entry smoke
```

## Context API

### Config

Read values from `workspace.yaml`:

```python
main_view = ctx.config.region("main_view")
button = ctx.config.control("start_button")
max_retries = ctx.config.default("max_retries", 3)
```

Do not hard-code coordinates in workflow code if they belong in config.

### GUI

Use `ctx.gui` for deterministic GUI actions:

```python
obs = ctx.gui.screenshot(crops={"main": ctx.config.region("main_view")})
ctx.gui.click_rect("start_button")
ctx.gui.double_click(0.5, 0.5, name="select_center")
ctx.gui.drag(
    start={"space": "screen_norm", "x": 0.4, "y": 0.5},
    end={"space": "screen_norm", "x": 0.6, "y": 0.5},
    duration=1.0,
)
ctx.gui.scroll_rect("focus_control", clicks=500)
ctx.gui.wait(1.0)
```

Coordinates are normalized screen coordinates unless otherwise stated. The GUI Runtime executes actions; it does not decide what action should happen.

### Python Helper Calls

Use `ctx.call.python` when calling important CV/helper functions, so inputs, outputs, and failures are recorded in trace:

```python
from workflow_lib.cv import detect_target

result = ctx.call.python(
    name="detect_target",
    fn=detect_target,
    image_path=obs.crop("main"),
    threshold=120,
)
```

Small pure Python calculations can be called directly. Important image-processing and policy decisions should use `ctx.call.python`.

### State

Use `ctx.state` for important runtime state that Studio should inspect:

```python
ctx.state.set("attempt", attempt)
ctx.state.patch({"target": {"x": x, "y": y, "confidence": confidence}})
ctx.checkpoint("before_capture")
```

Do not put every local variable into state. Keep only meaningful debug/recovery information.

### Artifacts

Use `ctx.artifacts` for images, JSON, and other outputs:

```python
ctx.artifacts.save_json("cv/result.json", result)
ctx.artifacts.link("latest_main_image", obs.screenshot_path)
```

Screenshots taken through `ctx.gui.screenshot` are saved automatically.

### Trace

Use spans to group meaningful workflow phases:

```python
with ctx.trace.span("select_target"):
    ...

ctx.trace.event("policy.decision", name="next_click", outputs={"x": x, "y": y})
```

Every GUI action, screenshot, Python helper call, artifact save, and state patch is traced.

### Agent

Use `ctx.agent.perceive` for multimodal perception or decisions. The agent must return structured data, not direct GUI commands:

```python
decision = ctx.agent.perceive(
    name="plan_target",
    prompt="prompts/plan_target.md",
    images=[obs.crop("main")],
    inputs={"goal": "find the target object"},
    schema={
        "type": "object",
        "required": ["status", "x", "y", "confidence"],
        "properties": {
            "status": {"enum": ["found", "not_found", "unsafe"]},
            "x": {"type": "number"},
            "y": {"type": "number"},
            "confidence": {"type": "number"}
        }
    },
)

if decision.status == "found":
    ctx.gui.double_click_region("main_view", decision.x, decision.y)
```

The Python workflow decides whether and how to turn agent output into GUI actions.

## Error Handling

Use `WorkflowFail` for expected workflow failures:

```python
from auraid2_workflow_sdk import WorkflowFail

if not found:
    raise WorkflowFail("target_not_found", {"attempts": max_retries})
```

Use ordinary exceptions for programming errors. The runner records them in `result.json` and `run.jsonl`.

## Development Pattern

Start with `smoke(ctx)`. It should only check GUI Runtime connectivity and take one screenshot. It should not click.

Then add small debug entrypoints:

```python
def debug_detect_target(self, ctx): ...
def debug_click_known_button(self, ctx): ...
def debug_tune_parameter_once(self, ctx): ...
```

Only after those work should `run(ctx)` chain the full process.

## Version Management

Commit workflow source, config, prompts, and helper code. Do not commit generated runs:

```gitignore
runs/
__pycache__/
*.pyc
.venv/
```

When a workflow becomes stable for a real application, tag it and update `workspace.yaml` version.
