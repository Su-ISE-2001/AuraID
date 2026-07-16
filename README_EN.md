# AuraID-SEM

[中文](README.md)

AuraID-SEM is a workflow toolkit for scanning electron microscope (SEM) desktop automation. Built on the AuraID2 v3 architecture, it separates GUI control, workflow orchestration, and device-specific scripts into distinct layers.

## Branches

| Branch | Contents |
|--------|----------|
| `main` | Core SDK (`auraid2_workflow_sdk`) |
| `Su8600` | Full SU8600 workflow and related components |

## Su8600 Branch Layout

```
auraid2_workflow_sdk-main/          # Shared SDK and runner
auraid2_gui_runtime-main/           # Desktop GUI runtime (screenshots, clicks, etc.)
auraid2_sem_workflow-main/          # SEM acquisition workflow
LabCUA_SZLab-Data-Tool-sem-auto-scripts-main/  # SU8600 powder and related automation scripts
```

## Quick Start

1. Install dependencies (run inside each subproject):

```bash
pip install -r requirements.txt
```

2. Start the GUI Runtime (on the machine that will be controlled):

```bash
cd auraid2_gui_runtime-main/auraid2_gui_runtime-main
python -m auraid2_gui_runtime --port 8765
```

3. Run a workflow:

```bash
cd auraid2_sem_workflow-main/auraid2_sem_workflow-main
python run_workflow.py --workspace workspace.yaml --entry smoke
```

For SU8600 powder workflows, see `su8600powder*.py` under `LabCUA_SZLab-Data-Tool-sem-auto-scripts-main/`.

## Architecture

- **SDK**: Provides `WorkflowContext` and unifies GUI, Agent, state, artifacts, and tracing
- **GUI Runtime**: Handles low-level desktop actions only; no decision logic
- **Workflow**: Business control flow and SEM-related algorithms
- **Scripts**: Device-specific automation scripts and data collection

For detailed SDK usage, see `auraid2_workflow_sdk-main/WORKFLOW_AUTHORING_GUIDE.md`.
