# auraid2_workflow_sdk

Shared AuraID2 v3 Python SDK and runner.

This package is platform code, not SEM-specific workflow content. It provides:

- `WorkflowContext`
- `ctx.gui`
- `ctx.agent`
- `ctx.state`
- `ctx.artifacts`
- `ctx.trace`
- `ctx.call.python`
- workspace loading and Python entrypoint runner

## How To Run A Workflow

AuraID2 workflows need two pieces running:

1. A desktop GUI Runtime, started on the real desktop machine.
2. A workflow project, such as `auraid2_sem_workflow`, started through this SDK runner.

### 1. Start GUI Runtime

Open an Administrator PowerShell in the desktop environment that will be controlled.

Then start the deterministic GUI Runtime:

```powershell
cd C:\Users\Zeptools\Desktop\auraid2_gui_runtime
python -m auraid2_gui_runtime --port 8765
```

For a safe smoke test that does not click or control the real desktop:

```powershell
cd C:\Users\Zeptools\Desktop\auraid2_gui_runtime
python -m auraid2_gui_runtime --dry-run --port 8765
```

Keep this terminal open. The workflow talks to this service through:

```text
http://127.0.0.1:8765
```

### 2. Run A Workflow Project

Assume there is a workflow project like:

```text
C:\Users\Zeptools\Desktop\auraid2_sem_workflow
```

Run its smoke entrypoint:

```powershell
cd C:\Users\Zeptools\Desktop\auraid2_workflow_sdk
python run_workflow.py --workspace C:\Users\Zeptools\Desktop\auraid2_sem_workflow\workspace.yaml --entry smoke
```

Run its default full entrypoint:

```powershell
cd C:\Users\Zeptools\Desktop\auraid2_workflow_sdk
python run_workflow.py --workspace C:\Users\Zeptools\Desktop\auraid2_sem_workflow\workspace.yaml
```

Many workflow projects also keep a tiny local wrapper. For `auraid2_sem_workflow`, this also works:

```powershell
cd C:\Users\Zeptools\Desktop\auraid2_sem_workflow
python run_workflow.py --workspace workspace.yaml --entry smoke
```

### 3. Inspect Run Output

Each run writes output inside the workflow project:

```text
auraid2_sem_workflow\
  runs\
    run_xxx\
      run.jsonl
      result.json
      state\
        final.json
      artifacts\
```

`run.jsonl` is the standardized trace. Studio and future replay/debug tools read this file.

## Developer Docs

If you are writing a new workflow, read:

```text
WORKFLOW_AUTHORING_GUIDE.md
```

That document explains how to structure a workflow project, how to call GUI actions, how to save artifacts/state/trace, and how to keep workflow-specific CV/helper logic out of the platform runtime.
