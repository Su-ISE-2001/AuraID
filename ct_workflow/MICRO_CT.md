# Micro-CT 分支说明

本分支包含 ZEISS Xradia Versa **Micro-CT** 自动化工作流，代码位于 [`ct_workflow/`](./) 目录。

**完整使用文档请阅读：[`ct_workflow/README.md`](README.md)**

## 一句话介绍

在 Scout-and-Scan 界面自动完成样品对中（含探针球头模式）、物镜/滤片切换与 3D 扫描，基于 CV + Qwen 视觉 Agent。

## 最快上手

```powershell
git clone -b Micro-CT https://github.com/Su-ISE-2001/AuraID.git
cd AuraID/ct_workflow
pip install -r requirements.txt
python ZEISSpowder_step17czy.py
```

探针样品启动描述示例：

```text
竖直探针，顶部黑色圆球球心对中红十字，滚花金属段和杆身不是中心
```
