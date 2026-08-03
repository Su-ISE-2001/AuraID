# EBSD UI Component Labeler

这个独立工具用于读取一张软件界面截图，检测用户绘制的 3 像素红色矩形框，
为框选的可交互 UI 组件分配 tag，并输出像素坐标和基于截图尺寸计算的归一化坐标。

工具只处理本地图片，不会启动或控制任何软件界面。

## 输入约定

- 推荐使用 PNG，避免 JPEG 压缩破坏红色边框。
- 选框应为纯红色或高饱和红色，默认线宽为 3 像素。
- 选框必须闭合、水平/垂直，并完整位于截图内。
- 选框可以相邻、接触或共享边，但不要相互交叉或重叠。
- 默认忽略宽或高小于 12 像素的框。

## 安装

当前仓库的 `AuraID` Conda 环境已经包含 NumPy 和 OpenCV。也可以单独安装：

```powershell
conda activate AuraID
cd C:\Users\Howmu\code\AuraID\ebsd_ui_component_labeler
python -m pip install -r requirements.txt
```

## 使用

将截图放入 `input` 目录，例如：

```text
input/ebsd_interface.png
```

自动生成 `ui_001`、`ui_002` 等 tag：

```powershell
python label_components.py input\ebsd_interface.png
```

组件按照“从上到下分行、每行从左到右”的顺序编号。

使用自定义 tag 时，复制并修改 `tags.example.txt`，每行对应一个检测到的组件：

```powershell
python label_components.py input\ebsd_interface.png `
  --tags-file tags.txt
```

tag 必须非空且不能重复。建议使用便于后续写入代码和 `workspace.yaml` 的英文标识符。

需要为稳定 tag 添加人类可读名称时，使用 JSON 名称映射：

```powershell
python label_components.py input\Apreo_interface.png `
  --names-file Apreo_interface_names.json
```

名称文件以 tag 为键；名称可以重复，尚未命名的组件填写 `null`。例如：

```json
{
  "ui_001": "菜单栏",
  "ui_002": "探测器参数栏",
  "ui_003": "Lens Alignment (Shift+F4)",
  "ui_004": null
}
```

名称只作为组件语义信息写入 `*_components.json`；`*_controls.json` 仍使用稳定且唯一的
`ui_xxx` 作为键，以保持 AuraID workflow 兼容性。

也可以指定输出目录或自动 tag 前缀：

```powershell
python label_components.py input\ebsd_interface.png `
  --output-dir output\ebsd_interface `
  --tag-prefix ebsd
```

查看完整参数：

```powershell
python label_components.py --help
```

## 输出

默认写入本项目的 `output` 目录：

```text
output/
  ebsd_interface_components.json   # 完整检测结果
  ebsd_interface_controls.json     # 可复制进 workspace.yaml
  ebsd_interface_annotated.png     # 绿色框和 tag 预览
  ebsd_interface_red_mask.png      # 红色像素检测掩码
```

完整 JSON 中每个组件包含：

- `tag`：稳定且唯一的机器标识；
- `name`：人类可读名称，未提供时为 `null`；
- `frame_bbox_px`：红色框外沿的像素坐标；
- `frame_bbox_norm`：红色框外沿的归一化坐标；
- `interaction_bbox_px`：向内缩进 3 像素后的可交互区域；
- `interaction_bbox_norm`：可交互区域的归一化坐标；
- `center_px` / `center_norm`：组件中心；
- `width_px` / `height_px`：可交互区域尺寸；
- `detection`：边框连续度等诊断指标。

检测基于每个红框围成的独立内部区域，因此相邻框、共享边和规则网格会被分别提取。
相互交叉或重叠的框会产生含义不明确的子区域，目前不支持。

边界框格式统一为：

```text
[left, top, right, bottom]
```

原点是截图左上角，`right` 和 `bottom` 不包含在矩形内。归一化坐标分别用
横坐标除以截图宽度、纵坐标除以截图高度。

`*_controls.json` 的格式可以直接合并到 AuraID workflow 的 `workspace.yaml`：

```json
{
  "controls": {
    "start_button": [0.1, 0.2, 0.18, 0.24],
    "save_button": [0.8, 0.9, 0.88, 0.94]
  }
}
```

## 检测失败排查

检测不到有效框时仍会写出红色 mask。先查看 mask，或适当放宽红色阈值：

```powershell
python label_components.py input\ebsd_interface.png `
  --red-min 140 `
  --red-dominance 35 `
  --min-side-coverage 0.60
```

如果实际线宽不是 3 像素，需要显式指定：

```powershell
python label_components.py input\ebsd_interface.png --line-thickness 4
```

## 测试

```powershell
python -m unittest discover -s tests -v
```
