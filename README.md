# xTALView EBSD Agent

`ebsd_agent` 是从 `sem_control_platform` 中抽离出的独立 Python 项目，只负责 xTALView。它拥有自己的安装元数据、组件 profiles、GUI I/O、OCR/视觉 observation、function tools、确定性 workflow controller、可选 LLM planner、CLI、测试和运行产物目录，不需要导入父项目的任何 Python 模块。

启动一次后，生产流程中没有人工确认点。`--execute` 只是启动进程时对真实 GUI 操作的一次性授权，不是流程内确认。

## 1. 支持的完整流程

```text
Detector Setup
  -> Live Points Inspection
  -> Map Acquisition
  -> Map Inspection / File export (HDF5 -> ANG)
  -> EXPORT_SUCCEEDED
```

### Detector Setup

1. 打开并验证 `DetectorSetup` 是唯一蓝色阶段页签。
2. 悬停 `Move to Full Inserted Position`，等待 2 秒后连续采集 3 帧 CCD 图像。
3. 每帧均执行红色最终位置线与样品轮廓的碰撞检测。门限是严格 `< 3 px` 才判定 `collision_risk`，恰好 3 px 允许通过；任一帧风险或证据不足都禁止点击。
4. 全部帧通过后点击 Full，等待 10 秒。
5. 点击 `acquire new image`，等待 5 秒。
6. 点击 `Flat-Field Calibration Run`，每 5 秒读取全局 processing 进度，直到观察到 processing 并连续两次确认结束。

### Live Points Inspection

1. 打开并验证 `LivePointsInspection`。
2. 点击 `Add Phases`。
3. OCR 扫描物相列表；没有找到目标时向下滚动，直到找到唯一精确匹配或到达列表末端。多物相使用 Ctrl+单击。
4. 点击 `Add to Active Phases`，再关闭弹窗。
5. 点击 `Single Pattern Acquisition`，每 5 秒等待全局 processing 结束。
6. 将探测器视图划分为左上、右上、左下、右下和中心 5 点，逐点点击并 OCR 读取 `Index Quality`。
7. 只有 5 点平均值严格 `> 25` 才进入下一阶段。

### Map Acquisition

1. 打开并验证 `MapAcquisition`。
2. 在标定点右键，悬停并通过 OCR、白字和蓝底验证 `Full-screen map` 后点击。
3. 幂等启用 `Fixed Map Size` 并回读勾选状态。
4. OCR 读取 `Total Acquisition Time` 和 `Step Size`，在 200、500、1000、1500 nm 候选值中反馈调整，默认目标为 5–10 分钟；输入值根据当前显示的 nm/μm 单位转换。
5. 幂等启用 `Retract EBSD Detector After Acquisition`。
6. Start 前再次硬校验总时间在 5–15 分钟、回撤已勾选且当前不在 processing，然后点击 `Map Acquisition Start`。
7. 每 5 秒等待 processing 结束。

### File export

1. 打开并验证 `MapInspection`。
2. OCR 定位顶部 `File`，悬停 `Export as HDF5...`；只有白字、蓝底和文字语义均通过才点击。
3. OCR 读取 HDF5 弹窗中的绝对 `Save location`，复制完整路径后点击 Confirm。
4. 轮询成功弹窗并验证成功语义、`.hdf5/.h5` 后缀和 OK，再点击 OK。
5. 重新打开 File，验证并点击 `Export as ANG...`。
6. 从本轮 HDF5 路径计算文件名，只移除最后一个 `.hdf5/.h5` 后缀。例如 `sample.tfs.hdf5 -> sample.tfs`；粘贴后 OCR 回读一致才点击 Save。
7. 验证 ANG 成功弹窗和 `.ang` 后缀，再点击 OK。

## 2. 两种执行模式

两种模式使用同一套 `WorkflowController`、相同的原子 function tools 和相同的安全门。LLM 无权生成坐标、绕过碰撞检测、跳阶段或直接点击 GUI。

| 模式 | 入口 | LLM 作用 | GUI 与安全动作 |
| --- | --- | --- | --- |
| 确定性脚本 | `--mode deterministic` | 不使用 LLM | 固定状态机执行全部流程 |
| LLM Agent | `--mode llm` | 按当前权威状态调用下一段高层 workflow | 仍由固定状态机和原子工具执行 |

LLM 模式每轮只暴露当前允许的一个高层 function call：

```text
run_detector_setup
run_live_points_inspection
run_map_acquisition
run_file_export
```

模型返回错误 action、附加参数或试图跳过阶段时，Agent 在发送下一步 GUI 动作前失败关闭。

## 3. 环境要求

- Windows 10/11。
- Python 3.10 或更高版本。
- 当前 profiles 的标定布局为主屏 `1920 x 1200`，xTALView 需最大化且是唯一标题包含 `xTALView` 的可见窗口。
- 建议 Windows 显示缩放和 xTALView 版本保持与生成 profiles 时一致。
- 真实运行前先用测试样品完成一次设备侧验收。

`allow_scaled_profile` 默认是 `false`。开启后坐标按屏幕比例缩放，但这不能替代对新分辨率、DPI 或 xTALView 版本重新截图、标注和回归。

## 4. 安装

在 PowerShell 中执行：

```powershell
cd 'D:\Document\我的文档\苏州国家实验室\sem_control_platform\sem_control_platform\ebsd_agent'
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .
Copy-Item .\config.example.json .\config.json
```

需要 LLM 模式时安装可选依赖：

```powershell
python -m pip install -e '.[llm]'
```

开发和 pytest：

```powershell
python -m pip install -e '.[test]'
python -m pytest
```

也可以只运行从父项目完整迁移的 72 项 xTALView EBSD 回归：

```powershell
python -m unittest discover -s tests\parent_suite -p 'test_ebsd*.py' -v
```

## 5. 配置

编辑 `config.json`：

```json
{
  "window_title": "xTALView",
  "phases": ["Ni"],
  "artifacts_dir": "run_artifacts",
  "safety": {
    "collision_threshold_px": 3.0,
    "allow_scaled_profile": false
  },
  "map": {
    "desired_min_minutes": 5.0,
    "desired_max_minutes": 10.0
  }
}
```

`phases` 可以是一个或多个物相，例如 `["Ni", "Fe"]`。物相匹配由 OCR 列表扫描完成，不由 LLM 猜测。

processing 配置默认每 5 秒轮询、30 秒等待 processing 出现，并分别为 Detector Setup、Live Points 和 Map 设置 600、600、3600 秒完成超时。完整字段见 `config.example.json`。

## 6. 启动入口

### 离线安装与 profile 校验

该命令不聚焦窗口，不发送鼠标或键盘事件：

```powershell
ebsd-agent validate
# 等价入口
python -m ebsd_agent validate
```

### 无 LLM 完整自动化

```powershell
ebsd-agent run --config .\config.json --mode deterministic --execute
```

### 接入 LLM 的完整自动化

先在 `config.json` 中将 `llm.model` 改为实际支持 function calling 的模型名。默认从 `OPENAI_API_KEY` 读取密钥：

```powershell
$env:OPENAI_API_KEY = '<your-key>'
ebsd-agent run --config .\config.json --mode llm --execute
```

`llm.base_url` 为 `null` 时使用 SDK 默认服务；接入兼容服务时在配置中填写其 API 根地址并设置对应 `model`。密钥只从 `llm.api_key_env` 指定的环境变量读取，不写入配置和运行 trace。

### 单阶段自动化测试入口

每段 workflow 都可独立执行：

```powershell
ebsd-agent run-phase detector-setup --config .\config.json --execute
ebsd-agent run-phase live-points-inspection --config .\config.json --execute
ebsd-agent run-phase map-acquisition --config .\config.json --execute
ebsd-agent run-phase export --config .\config.json --execute
```

单阶段入口仍会先打开和回读对应页签，并执行该阶段的全部安全门；它不是跳过前序样品条件的授权。设备和样品必须已经满足该阶段的物理前提。

## 7. Python API 入口

```python
from ebsd_agent.config import load_config
from ebsd_agent.controller import WorkflowController
from ebsd_agent.runtime import prepare_live_registry

config = load_config("config.json")
registry, preflight = prepare_live_registry(config)
result = WorkflowController(registry, config).run_complete()
```

LLM 入口使用 `LlmWorkflowAgent` 和 `OpenAICompatiblePlanner`；也可以实现 `PhasePlanner.choose_action()` 接入其他模型服务，但不能替换 `WorkflowController` 的动作许可权。

## 8. Function tools

主要 function call 如下：

| 范围 | Function |
| --- | --- |
| 页签观察 | `xtal_is_detector_setup_stage`、`xtal_is_live_points_inspection_stage`、`xtal_is_map_acquisition_stage`、`xtal_is_map_inspection_stage` |
| 页签切换 | `xtal_open_stage(target_stage)` |
| Detector Setup | `xtal_move_to_full_inserted_position_if_clear`、`xtal_acquire_new_image`、`xtal_flat_field_calibration_run` |
| 全局状态 | `xtal_is_processing` |
| Live Points | `xtal_add_phases`、`xtal_select_phases`、`xtal_add_to_active_phases`、`xtal_close_add_phases`、`xtal_single_pattern_acquisition`、`xtal_collect_five_point_index_quality` |
| Map | `xtal_select_full_screen_map`、`xtal_enable_fixed_map_size`、`xtal_read_map_acquisition_info`、`xtal_adjust_map_step_size_for_time`、`xtal_enable_retract_ebsd_detector_after_acquisition`、`xtal_start_map_acquisition` |
| Export | `xtal_select_export_hdf5`、`xtal_read_hdf5_save_location_and_confirm`、`xtal_acknowledge_export_success`、`xtal_select_export_ang`、`xtal_save_ang_using_hdf5_filename` |

## 9. 项目结构

```text
ebsd_agent/
  pyproject.toml                 独立安装、依赖和 ebsd-agent 入口
  config.example.json           完整配置模板
  README.md
  src/ebsd_agent/
    cli.py                       CLI
    config.py                    配置模型与校验
    controller.py                四阶段权威状态机
    llm_agent.py                 可选 LLM function-calling planner
    desktop.py / gui.py          Windows 窗口、截图、鼠标、键盘和剪贴板适配
    registry.py                  独立 ToolRegistry
    observations/               OCR、阶段、processing、碰撞、Map、Export readers
    tools/                       语义化且带前置条件的原子 GUI functions
    workflows/                   Detector、Live Points、Map、Export controllers
    profiles/                    10 份随包安装的组件 JSON
  tests/
    fixtures/                    真实 xTALView 输入及 annotated 离线截图
    parent_suite/                父项目完整迁移的 11 个文件、72 项 EBSD 回归
    test_*.py                    新增的端到端顺序、LLM 边界和独立性测试
```

所有 `src/ebsd_agent` 代码均不包含 `sem_control_platform` 导入。父项目可被移走，安装后的 `ebsd-agent validate` 和 package imports 仍可独立工作。

## 10. 运行产物与失败语义

默认写入 `run_artifacts/`：

- `workflow_result_<UTC>.json`：配置快照、每阶段结果、function trace、错误步骤和导出结果。
- `collision/`：每个 Full 悬停帧的 mask、overlay 和 assessment 证据。

下列情况均 fail-closed，不会用人工确认继续：

- 当前阶段不是唯一蓝色页签；
- 截图尺寸/profile 不匹配；
- Full 碰撞距离 `< 3 px`，或任一帧证据不足；
- OCR 物相不唯一、目标缺失或列表扫描到边界；
- 任一 Index Quality 缺失，或 5 点平均值 `<= 25`；
- Map 时间不在允许范围、回撤未勾选或已在 processing；
- processing 未出现、超时或读数无效；
- File/菜单/Save location/文件名回读/成功弹窗验证失败；
- LLM action 不等于当前状态唯一允许的高层 action。

## 11. 当前验证范围

已完成的自动测试不会发送真实 GUI 事件。测试总量为 82 项：父项目迁移套件 72 项，独立 Agent 新增测试 10 项，覆盖：

- 4 个阶段的真实截图识别；
- 全局 idle/processing 识别；
- Full 截图的 3 px 精确边界；
- Detector Setup 固定 function 顺序与碰撞阻断；
- 完整四阶段确定性顺序；
- LLM 不能跳过或改写阶段；
- 10 份 profiles 的独立加载；
- 源码不存在对父项目的反向导入。

软件入口和端到端 controller 已完整实现，但本次交付没有在真实 SEM/xTALView 上发送点击，也不能把截图回归视为设备碰撞安全认证。投入无人值守生产前，应使用测试样品在固定 xTALView 版本、分辨率、DPI、探头和样品台条件下完成端到端验收，并归档 collision 与 workflow JSON 证据。
