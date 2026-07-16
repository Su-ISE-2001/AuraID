# Micro-CT（ZEISS Powder CT）Workflow

本目录是 AuraID 仓库 `Micro-CT` 分支上的 ZEISS Xradia Versa 粉末 / 探针 Micro-CT 自动化工作流。

## 主要内容

- `ZEISSpowder_step17czy.py`：Scout-and-Scan 主流程（粗对中 → 投影对中 → 物镜/滤片 → 扫描）
- `workspace.yaml` + `run_workflow.py`：AuraID2 SDK 入口
- `cv_utils/`：视觉对中与投影样品检测
- `prompts/`：Qwen Agent 提示词（含探针球头 `ball_top` 模式）

## 快速运行

### 本机直跑（无需 GUI Runtime）

```powershell
cd ct_workflow
python ZEISSpowder_step17czy.py
```

启动弹窗中样品描述示例（探针）：

```text
竖直探针，顶部黑色圆球球心对中红十字，滚花金属段和杆身不是中心
```

### SDK 模式

1. 先启动 GUI Runtime（`http://127.0.0.1:8765`）
2. 再运行：

```powershell
cd ct_workflow
python run_workflow.py --workspace workspace.yaml --entry smoke
python run_workflow.py --workspace workspace.yaml
```

更多说明见本目录 `README.md`。
