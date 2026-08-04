# AuraID-SEM

[English](README_EN.md)

AuraID-SEM 是一套面向扫描电镜（SEM）桌面自动化的工作流工具集，基于 AuraID2 v3 架构，将 GUI 控制、工作流编排与业务脚本分层解耦。

## 分支说明

| 分支 | 内容 |
|------|------|
| `main` | 核心 SDK（`auraid2_workflow_sdk`） |
| `Su8600` | SU8600 完整工作流及相关组件 |
| `EBSD` | 基于 SU8600 的 EBSD 工作流开发与 UI 标注工具 |

## Su8600 分支目录

```
auraid2_workflow_sdk-main/          # 共享 SDK 与 Runner
auraid2_gui_runtime-main/           # 桌面 GUI 运行时（截图、点击等底层操作）
auraid2_sem_workflow-main/          # SEM 采集工作流
auraid2_ebsd_workflow-main/         # 操作员辅助的 EBSD 采集 workflow
LabCUA_SZLab-Data-Tool-sem-auto-scripts-main/  # SU8600 粉末等自动化脚本
ebsd_ui_component_labeler/          # EBSD 软件截图红框检测与 UI 坐标标注
```

## 快速开始

1. 安装依赖（进入各子目录执行）：

```bash
pip install -r requirements.txt
```

2. 启动 GUI Runtime（在被控桌面机器上）：

```bash
cd auraid2_gui_runtime-main/auraid2_gui_runtime-main
python -m auraid2_gui_runtime --port 8765
```

3. 运行工作流：

```bash
cd auraid2_sem_workflow-main/auraid2_sem_workflow-main
python run_workflow.py --workspace workspace.yaml --entry smoke
```

SU8600 粉末流程脚本见 `LabCUA_SZLab-Data-Tool-sem-auto-scripts-main/` 目录下的 `su8600powder*.py`。

## EBSD UI 组件标注

`ebsd_ui_component_labeler/` 是一个离线工具，用于检测软件截图中 3 像素粗的红色
矩形选框，为组件生成 tag、像素坐标和归一化坐标，并导出带标签预览图及可直接合并到
workflow `workspace.yaml` 的 `controls` JSON。具体用法见
[`ebsd_ui_component_labeler/README.md`](ebsd_ui_component_labeler/README.md)。

## EBSD Workflow

`auraid2_ebsd_workflow-main/` 已实现从 Apreo Region/束流/定位/对焦，到 xTALView
探头 Safe/Full 安全插入、新图像、物相、五点 Index Quality 门控、Map Acquisition 和
ANG/HDF5 导出的分阶段 EBSD 采集流程，并接入当前四张标注截图的
UI 坐标。真实硬件动作默认关闭，缺少样品参数、坐标校准或弹窗子控件坐标时会在任何点击前阻断；可先
使用 `--entry describe` 检查配置，或使用只读 `--entry smoke`。运行方法见
[`auraid2_ebsd_workflow-main/README.md`](auraid2_ebsd_workflow-main/README.md)。

## 架构概览

- **SDK**：提供 `WorkflowContext`，统一封装 GUI、Agent、状态、产物与追踪
- **GUI Runtime**：仅负责桌面底层操作，不含决策逻辑
- **Workflow**：业务控制流与 SEM 相关算法
- **Scripts**：设备特定的自动化脚本与数据采集

更详细的 SDK 使用说明见 `auraid2_workflow_sdk-main/WORKFLOW_AUTHORING_GUIDE.md`。
