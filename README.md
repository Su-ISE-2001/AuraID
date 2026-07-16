# AuraID

AuraID2 v3 平台：桌面 GUI 自动化 + Workflow SDK + 多仪器工作流集合。

仓库地址：[https://github.com/Su-ISE-2001/AuraID](https://github.com/Su-ISE-2001/AuraID)

---

## 分支说明

| 分支 | 内容 |
|------|------|
| **`main`** | AuraID2 Workflow SDK 核心（`auraid2_workflow_sdk/`、`run_workflow.py`） |
| **`Su8600`** | SU8600 扫描电镜自动化工作流 |
| **`Micro-CT`** | ZEISS Xradia Versa 粉末 / 探针 **Micro-CT** 自动化工作流 |

---

## Micro-CT 工作流（`Micro-CT` 分支）

面向 **ZEISS Xradia Versa Scout-and-Scan** 的粉末 CT 与探针样品自动对中、物镜切换、滤片选择与 3D 扫描流程。

**主要能力：**

- VLC 预览红十字粗对中（支持探针 **球头 `ball_top`** 模式）
- Side View X 射线投影自动识别与双击对中
- Qwen 视觉 Agent 辅助读屏与调节
- 按分辨率查表选择物镜与滤片

**快速开始：**

```powershell
git clone -b Micro-CT https://github.com/Su-ISE-2001/AuraID.git
cd AuraID/ct_workflow
pip install -r requirements.txt
python ZEISSpowder_step17czy.py
```

完整文档见 **[`ct_workflow/README.md`](ct_workflow/README.md)**。

---

## 通用运行方式

AuraID2 workflow 通常需要两部分：

### 1. GUI Runtime（后端）

在被控制的桌面上启动：

```powershell
cd auraid2_gui_runtime-main/auraid2_gui_runtime-main
python -m auraid2_gui_runtime --host 127.0.0.1 --port 8765
```

仅测试连通性（不操作真实桌面）：

```powershell
python -m auraid2_gui_runtime --dry-run --port 8765
```

### 2. Workflow 项目

```powershell
cd <workflow_project>
python run_workflow.py --workspace workspace.yaml --entry smoke
python run_workflow.py --workspace workspace.yaml
```

`Micro-CT` 的 `ct_workflow` 也支持 **本机直跑**（`USE_LOCAL_MODE = True`），无需 GUI Runtime，适合单机调试。

---

## SDK 能力

- `WorkflowContext`、`ctx.gui`、`ctx.agent`、`ctx.state`、`ctx.artifacts`、`ctx.trace`
- workspace 加载与 Python entrypoint 运行器

开发者文档见 [`WORKFLOW_AUTHORING_GUIDE.md`](WORKFLOW_AUTHORING_GUIDE.md)。

---

## 运行输出

SDK 模式每次运行生成：

```
runs/run_xxx/
  run.jsonl
  result.json
  state/final.json
  artifacts/
```

`run.jsonl` 为标准轨迹，可供 Studio 与后续回放工具使用。
