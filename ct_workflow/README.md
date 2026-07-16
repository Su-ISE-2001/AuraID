# ZEISS Micro-CT Workflow

基于 [AuraID2](https://github.com/Su-ISE-2001/AuraID) 的 **ZEISS Xradia Versa** 粉末 / 探针 Micro-CT 自动化工作流。

通过计算机视觉 + Qwen 视觉 Agent，在 Scout-and-Scan 界面自动完成样品对中、物镜切换、滤片选择、曝光校准与 3D 扫描启动，减少人工重复操作。

---

## 功能概览

| 模块 | 说明 |
|------|------|
| **视觉粗对中** | 第四步 Y 轴、第五/七步 X 轴，将样品调节到红十字中心 |
| **探针球头模式** | 描述含「探针 / 球头 / 圆球」时启用 `ball_top`，以顶部圆球球心为对中目标 |
| **Side View 投影对中** | 第十步 / 第十五步后，在 X 射线投影中识别样品并双击对中 |
| **物镜与滤片链** | 按 Table 3 分辨率自动选择物镜，读取 Transmittance 换滤片 |
| **Qwen Agent** | 对中、读屏、GUI 动作校正；调用记录可审计 |

---

## 环境要求

- Windows 10/11，已安装 **ZEISS Xradia Versa Scout-and-Scan**
- Python 3.10+（推荐 conda 环境）
- 可访问 Qwen API（默认配置见 `workspace.yaml`）
- 本机直跑模式：无需额外服务；SDK 模式需先启动 GUI Runtime（`:8765`）

---

## 安装

```powershell
git clone -b Micro-CT https://github.com/Su-ISE-2001/AuraID.git
cd AuraID/ct_workflow
pip install -r requirements.txt
```

---

## 快速开始

### 方式一：本机直跑（推荐调试）

脚本默认 `USE_LOCAL_MODE = True`，直接在本机用 pyautogui 控制鼠标，**无需** 启动 GUI Runtime。

```powershell
cd ct_workflow
python ZEISSpowder_step17czy.py
```

1. 确认 ZEISS 已打开，处于 Scout-and-Scan 主界面  
2. 点击弹窗 **「已满足可继续运行」**  
3. 在样品形貌描述框填写当前样品（见下方示例）  
4. 按提示选择目标分辨率，流程自动执行  

### 方式二：AuraID2 SDK

**终端 1** — 启动 GUI Runtime：

```powershell
cd auraid2_gui_runtime-main/auraid2_gui_runtime-main
python -m auraid2_gui_runtime --host 127.0.0.1 --port 8765
```

**终端 2** — 运行 workflow：

```powershell
cd ct_workflow
python run_workflow.py --workspace workspace.yaml --entry smoke   # 连通性测试
python run_workflow.py --workspace workspace.yaml                 # 完整流程
```

---

## 样品描述（重要）

启动时会弹窗要求输入样品形貌，供第 4 / 5 / 7 步识别与对中。也可通过环境变量跳过弹窗：

```powershell
$env:AURAID2_SAMPLE_DESCRIPTION = "竖直探针，顶部黑色圆球球心对中红十字，滚花金属段和杆身不是中心"
python ZEISSpowder_step17czy.py
```

| 样品类型 | 描述示例 |
|----------|----------|
| **探针 / 测头** | `竖直探针，顶部黑色圆球球心对中红十字，滚花金属段和杆身不是中心` |
| **粉末细杆** | `白色热熔胶上方约 5mm 的黑色细杆，取可见段中点对中` |

探针类样品会自动进入 **`ball_top`** 模式：红十字应对准圆球球心，而不是球杆连接处或滚花夹具。

---

## 主流程（Step 3 → 22）

```
Step 3   进入样品准备页
Step 4   放大 + Y 轴红十字对中（VLC 预览）
Step 5   0° Sample Z 左右对中
Step 6   旋转 0° / -90°，可选点击样品
Step 9   Side View 稳定
Step 10  投影图双击对中（0° / -90° 双视角）
Step 13–15  物镜循环、detector 调节、CV 质心双击
Step 16  Stop/Ref → 读 Transmittance → 换滤片
Step 17–22  曝光校准、投影数、启动 3D 扫描
```

详细步骤与坐标标定见 `ZEISSpowder_step17czy.py` 文件头注释。

---

## 目录结构

```
ct_workflow/
├── ZEISSpowder_step17czy.py   # 主流程脚本
├── workspace.yaml             # SDK 配置（Agent、GUI 端点等）
├── run_workflow.py            # SDK 入口
├── zeiss_regions.py           # 屏幕区域（VLC、Side View 等）
├── cv_utils/                  # 对中、OCR、区域变化检测
├── prompts/                   # Qwen Agent 提示词
├── workflow_lib/              # Agent 调节、legacy 适配
├── workflows/main.py          # CtPowderWorkflow 定义
├── tools/get_click_coord.py   # 坐标标定辅助
└── Projections reference.xlsx # 滤片查表
```

---

## 调试与日志

| 路径 | 内容 |
|------|------|
| `logs/zeiss_powder.log` | 运行日志 |
| `output/step4_y_align_debug/` | 第四步 Y 轴对中过程图 |
| `output/step10_projection_center_align/` | 第十步投影对中 |
| `output/step15b_sample/` | 第十五步后质心双击 |
| `agent_artifacts/agent/` | Qwen 调用记录（直跑模式） |
| `debug_zeiss_run/` | 过程截图（`DEBUG_SAVE_IMAGES=True` 时） |

查看 Qwen 调用统计：

```powershell
python run_stats.py
python run_stats.py --json
```

---

## 常用环境变量

```powershell
# 样品描述（跳过弹窗）
$env:AURAID2_SAMPLE_DESCRIPTION = "..."
$env:AURAID2_SKIP_SAMPLE_PROMPT = "1"

# Qwen Agent
$env:AURAID2_AGENT_ENABLED = "1"
$env:AURAID2_AGENT_MODEL = "Qwen3.6-27B"
$env:AURAID2_QWEN_GUI_CONTROL_ENABLED = "1"

# 扫描启动按钮坐标（需在本机标定）
$env:AURAID2_SCAN_START_BUTTON_POS = "0.1234,0.5678"
```

完整列表见脚本内注释与 `workspace.yaml`。

---

## 注意事项

1. **坐标标定**：首次使用需在本机分辨率下标定按钮坐标（`tools/get_click_coord.py`）  
2. **扫描前确认**：最终 Start 按钮位置、输出路径、管电压/功率需在安全范围内  
3. **探针对中**：若红十字落在夹具而非球心，检查样品描述是否包含「球头 / 探针」，并查看 `output/step4_y_align_debug/`  
4. **大文件勿提交**：`outputs/`、`runs/` 等为本地调试产物，已在 `.gitignore` 中排除  

---

## 相关仓库

- [Su-ISE-2001/AuraID](https://github.com/Su-ISE-2001/AuraID) — AuraID2 平台与本 workflow（`Micro-CT` 分支）
- 本目录位于分支 **`Micro-CT`** 下的 `ct_workflow/`

---

## 许可证与引用

本项目为实验室内部自动化工具，使用前请遵守 ZEISS 软件许可与实验室安全规范。
