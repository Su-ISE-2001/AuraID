# AuraID-SEM

[English](README_EN.md)

AuraID-SEM 是一套面向扫描电镜（SEM）桌面自动化的工作流工具集，基于 AuraID2 v3 架构，将 GUI 控制、工作流编排与业务脚本分层解耦。

## 分支说明

| 分支 | 内容 |
|------|------|
| `main` | 核心 SDK（`auraid2_workflow_sdk`） |
| `Su8600` | SU8600 完整工作流及相关组件 |

## Su8600 分支目录

```
auraid2_workflow_sdk-main/          # 共享 SDK 与 Runner
auraid2_gui_runtime-main/           # 桌面 GUI 运行时（截图、点击等底层操作）
auraid2_sem_workflow-main/          # SEM 采集工作流
LabCUA_SZLab-Data-Tool-sem-auto-scripts-main/  # SU8600 粉末等自动化脚本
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

## 架构概览

- **SDK**：提供 `WorkflowContext`，统一封装 GUI、Agent、状态、产物与追踪
- **GUI Runtime**：仅负责桌面底层操作，不含决策逻辑
- **Workflow**：业务控制流与 SEM 相关算法
- **Scripts**：设备特定的自动化脚本与数据采集

更详细的 SDK 使用说明见 `auraid2_workflow_sdk-main/WORKFLOW_AUTHORING_GUIDE.md`。
