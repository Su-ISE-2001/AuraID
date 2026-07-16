# auraid2_sem_workflow

Python-first AuraID2 v3 SEM workflow converted from
`try-cua/LabCUA-Data-Tool-main/example_unified_usage.py`.

What moved where:

- Business control flow is now `workflows/sem_collect.py`.
- Old CV/focus functions are workflow-local under `workflow_lib/`.
- GUI side effects go through `ctx.gui`, which talks to `auraid2_gui_runtime`.
- Run artifacts, state, and trace are written under `runs/<run_id>/`.
- The shared SDK/Runner lives outside this project at `../auraid2_workflow_sdk`.

Smoke test with a dry-run GUI runtime:

```bash
# terminal 1
cd ../auraid2_gui_runtime
python -m auraid2_gui_runtime --dry-run

# terminal 2
cd ../auraid2_sem_workflow
python run_workflow.py --workspace workspace.yaml --entry smoke
```

Equivalent direct SDK runner command:

```bash
python ../auraid2_workflow_sdk/run_workflow.py --workspace workspace.yaml --entry smoke
```

Real workflow run:

```bash
cd ../auraid2_gui_runtime
python -m auraid2_gui_runtime

cd ../auraid2_sem_workflow
python run_workflow.py --workspace workspace.yaml
```

The full run performs real clicks/drags/scrolls through the desktop runtime.
Verify the SEM application is in the expected layout before running it.
