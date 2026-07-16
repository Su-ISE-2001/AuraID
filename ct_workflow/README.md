# ZEISS Powder CT Workflow

This workflow project wraps the current `ZEISSpowder_step17czy.py` script in the
AuraID2 workflow SDK format.

Last synced from `LabCUA_SZLab-Data-Tool-sem-auto-scripts-1` (2026-06-27).

## Files

- `workspace.yaml`: workflow metadata and runtime configuration.
- `run_workflow.py`: SDK runner entrypoint.
- `workflows/main.py`: `CtPowderWorkflow` entrypoint with `smoke` and `run`.
- `workflow_lib/legacy_adapter.py`: compatibility layer for the old collector API.
- `workflow_lib/zeiss_legacy_runner.py`: runs the copied legacy script through the workflow adapter.
- `ZEISSpowder_step17czy.py`: ZEISS powder CT automation script (step 3–22 + scan).
- `Projections reference.xlsx`: filter lookup table for step 16/17.
- `cv_utils/`, `trajectory_collector*.py`, `zeiss_regions.py`: runtime dependencies.

## Main flow (script)

1. Step 4–10: VLC 对中 → 第十步 Source -30 → Qwen 视觉读数 → 右移到 -20mm
2. Step 13–15: 倍镜循环（detector + 对中；目标倍镜最后一次对中可跳过）
3. Step 16: Stop/Ref → Qwen 读取 Transmittance → Acquisition 换滤片 → 曝光校准
4. Step 17–22 + `run_single_powder_scan`

## Run

Start the AuraID2 GUI runtime first, then run:

```powershell
cd G:\auraid2_workflow_sdk-main-20260525\ct_workflow
python run_workflow.py --workspace workspace.yaml --entry smoke
python run_workflow.py --workspace workspace.yaml
```

Direct legacy run (local pyautogui, no SDK):

```powershell
cd G:\auraid2_workflow_sdk-main-20260525\ct_workflow
python ZEISSpowder_step17czy.py
```

Before the final 3D scan can start, calibrate the real `Start/Start Scan`
button on the final Scan/Run page. Either edit `SCAN_START_BUTTON_POS` in
`ZEISSpowder_step17czy.py`, or set:

```powershell
$env:AURAID2_SCAN_START_BUTTON_POS = "0.1234,0.5678"
```

Screen values are read by Qwen visual judgment by default, so local OCR/TrOCR is
not required. Only enable the old local OCR path for debugging if you explicitly
need it:

```powershell
$env:AURAID2_USE_LOCAL_OCR = "1"
$env:OCR_TROCR_MODEL = "D:\AutoCT\Code\models\trocr-small-printed\trocr-small-printed"
$env:TRANSFORMERS_OFFLINE = "1"
```

Qwen is enabled by default in `workspace.yaml`. In addition to the dedicated
alignment loops, ordinary `click`/`doubleClick` actions are now routed through a
Qwen screenshot check before execution. Useful overrides:

```powershell
$env:AURAID2_AGENT_ENABLED = "1"
$env:AURAID2_AGENT_MODEL = "Qwen3.6-27B"
$env:AURAID2_AGENT_ENABLE_THINKING = "1"
$env:AURAID2_QWEN_GUI_CONTROL_ENABLED = "1"
$env:AURAID2_QWEN_GUI_MAX_CORRECTION_NORM = "0.15"
$env:AURAID2_QWEN_GUI_MIN_CONFIDENCE = "0.55"
```

Every Qwen call is saved for audit/debug:

- SDK run: `{run_dir}/artifacts/agent/*.json`
- Direct script run: `agent_artifacts/agent/*.json`

Each file includes the prompt, inputs, schema, parsed output, raw API response,
model message, exposed `content`/`reasoning` fields, and request metadata.
Image data URLs are redacted by default to keep files smaller. To save the full
request payload including image base64:

```powershell
$env:AURAID2_AGENT_SAVE_FULL_REQUEST = "1"
```

Thinking mode is enabled by default (`workspace.yaml` sets
`agent.enable_thinking=true`). Each successful Qwen call records timing under
`call_debug.timing`, including per-call `thinking_time_seconds` and cumulative
`total_thinking_time_seconds`. To print the latest run summary:

```powershell
python run_stats.py
python run_stats.py --json
```

The thinking-time total uses the observable wall-clock duration from request
send to response return while thinking is enabled.

SDK runs write debug screenshots to `{run_dir}/debug_zeiss_run/` via `AURAID2_WORKFLOW_RUN_DIR`.
