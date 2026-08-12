# AuraID2 EBSD 采集 Workflow

本项目将 Apreo 与 xTALView 上的 EBSD 采集规程实现为 AuraID2 v3 Python workflow。
流程已经编码，但默认保持硬件动作关闭；样品参数、UI 坐标实机校准和探头插入状态区域
补齐前，预检会在任何 GUI 动作之前安全终止。当前版本是操作员辅助流程，不是无人值守硬件控制。

## 已实现流程

1. 打开 EBSD mode 后，在弹窗中点击 `select_region下拉菜单`，选择 `Flat Region`、`Edge1`、
   `Edge2` 或 `Pre-tilted Region`，然后点击 `Go To`。
2. 设置导航倍率、电压和电流，默认分别为 `300×`、`10.00 kV`、`3.2 nA`。
3. 保存正视图、俯视图和两个探测器视图；可按 0/90/180/270 度旋转俯视图作为对齐证据，
   并在已确认播放状态后双击指定视图坐标移动样品台。
4. 点击 `Link Z to FWD`，保存 Stage Z 截图，并要求确认值位于 13–15 mm。
5. 点击 Position 下的 EBSD，确认 `Move to EBSD position` 对话框。
6. 将倍率设置为最终样品倍率的两倍（默认 `1200×`），按 `F9` 自动曝光；连续保存
   探测器视图1并通过 Laplacian 清晰度搜索 WD，之后恢复最终倍率（默认 `600×`）并启用
   Tilt Correction。
7. 切换到 xTALView 并进入 Detector Setup。先确认 `State: Ready`、探头静止且 CCD Camera
   正视图可用；仅将鼠标悬停在 `Move to Safe Inserted Position` 上，保存正视图和插入状态证据，
   经操作员确认无接触风险后才点击。Safe 安全到位后，以相同方式检查并执行
   `Move to Full Inserted Position`。最后点击 `acquire new image`，确认探测器图像已经更新且探头
   仍无接触。
8. 进入 Live Points Inspection 并打开 `Add Phases`。操作员按 `material_phases` 在
   `main_frame` 动态候选列表中选择一个或多个材质；需要的材质不可见时，将鼠标置于
   该区域并向下滚动。操作员确认选择完成后，workflow 点击 `Add to Active Phases`、
   `Close`，再由操作员确认 `Active Phases`。
9. 选择 Single Pattern Acquisition，在探测器视图的中心和四个象限各采集一个点，共五点；逐点
   保存 Pattern 和 Phases analysis results 证据，并由操作员录入原始 Index Quality。只有五点
   平均值严格大于 `28` 才能继续；平均值等于或小于 `28`、缺失或非有限值都会在进入 Map 前终止。
10. 进入 Map Acquisition，右键地图选择 Full-screen map，选择 Fixed Map Size，设置 Step
   Size（默认 `500 nm`），保存 Total Acquisition Time 截图并启动采集。
11. 按现场录入的采集时长加安全缓冲等待，并要求操作员确认处理完成。
12. 使用采集开始前预留的同一个时间戳和样品名称分别导出 ANG 与 HDF5。
    ANG 导出依次执行 `File > Export as ANG`、输入绝对文件名、`Save` 和最终通用 `OK`；
    HDF5 导出依次执行 `File > Export as HDF5`、直接确认预填的 `Save location`、
    `Confirm` 和最终通用 `OK`。导出拒绝覆盖并验证结果文件非空。

每个阶段都有 trace span、状态记录和 checkpoint；运行产物写入 `runs/<run_id>/`。

## 安全入口

- `describe`：离线列出流程阶段和所有未满足的预检条件，不接触 GUI。
- `smoke`：只检查 GUI Runtime 并保存已配置区域截图，不点击界面。
- `preflight`：验证全部参数、坐标和 1920×1200 布局；不点击软件控件或移动硬件，但操作员
  辅助模式会按提示执行窗口回切和截图。
- `run`：只有预检完全通过后才执行完整采集流程。

离线查看当前缺项：

```powershell
cd C:\Users\Howmu\code\AuraID\auraid2_ebsd_workflow-main
& C:\Users\Howmu\.conda\envs\AuraID\python.exe run_workflow.py `
  --workspace workspace.yaml `
  --entry describe
```

## 运行前必须填写

在 `workspace.yaml` 的 `defaults` 中填写：

- `sample_name`：样品名；
- `region`：四个允许 Region 之一；
- `material_phases`：需要加入的材质名称；当前 Runtime 不能按文本自动定位候选行，运行时
  须由操作员在 `main_frame` 中选择对应材质；
- `navigation.x/y`：目标在所选移动视图内的归一化坐标；
- `export.directory`：预先创建的可写导出目录；工作流不会在采集结束后才临时创建目录；
  xTALView HDF5 弹窗的预填 `Save location` 也必须指向该目录；
- `export.hdf5_extension`：计划结果名默认使用 `.hdf5`，也兼容 `.h5`；
- `operator_input_enabled: true`；
- `operator_refocus_mode: target_then_terminal_alt_tab`；
- `xtalview_foreground_mode: operator_assisted`；
- `live_points.index_quality_min_exclusive` 默认为 `28.0`，可按实验要求提高，但不能降低到硬门槛
  `28.0` 以下；判定始终使用未舍入的五点平均值和严格的 `>` 比较；
- 运行中根据现场提示确认 EBSD mode 与 Tilt Correction 当前状态；代码只在操作员回答
  `no` 时点击相应开关，避免失败重跑时使用过期状态反向切换；
- 标定 WD 滚轮方向、步长、搜索范围与清晰度阈值后，填写 `focus` 参数并将
  `focus.parameters_calibrated` 设为 `true`；
- 完成所有控件的实机坐标核验后，才将 `ui_calibration_confirmed` 设为 `true`；
- 最后才将 `hardware_actions_enabled` 设为 `true`。

当前 SDK 没有 OCR、窗口控件树或真实视觉 Agent 后端，因此运行时会要求操作员现场确认 Apreo/
xTALView 前台状态、播放状态、Stage Z、探头插入路径、`State: Ready`、实际插入位置，
并在 Add Phases 的 `main_frame` 中选择候选材质，再确认 Active Phases、五个 Index Quality、
Total Acquisition Time 和采集完成状态。
每次提示都必须先将提示所指的软件置于前台，再**直接**切回启动 workflow 的终端输入；提交后代码
使用一次 `Alt+Tab` 返回该软件。中间不要切换到其他窗口，否则绝对坐标可能落到错误应用上。
`confirmed_stage_z_mm` 和 `total_acquisition_time_s` 可保留为审计配置，但当前安全运行仍使用现场输入。
Stage Z 的配置范围只能在硬安全窗 `13–15 mm` 内进一步缩窄，不能扩大。Go To、双击样品定位和
Move to EBSD position 在固定等待后还必须由操作员确认移动完成，后续步骤才会执行。

探头插入采用逐级硬互锁：Safe 与 Full 都必须先悬停、再看正视图、确认无碰撞风险，之后才点击；
Safe 未安全完成时不会尝试 Full，Full 未安全完成时不会采集新图像。发出移动命令后，鼠标立即
预置到 xTALView 的 `Stop Movement`，操作员必须留在该界面持续观察；发现风险时应直接人工点击
Stop，不能切回终端等待 workflow 急停。移动后输入 `complete` 才继续；已人工停止时输入
`stopped`，状态不明时输入 `abort`，两者都只记录并终止，不会再发出延迟的 Stop 命令。任一碰撞
否决或 IQ 门控失败都会阻止 Map 和导出。流程不会擅自自动回撤探头；失败后探头可能仍在 Safe/Full
位置，必须由现场操作员按设备规程恢复到已知安全状态。

当前没有跨进程 `resume`。每次 `run` 都会要求确认这是一次新的完整采集；失败或中断后，应先将
Apreo/xTALView 恢复到已知、空闲的安全状态，再明确启动新运行，不能直接把旧运行从头重放。

全部预检项、坐标标定和 Runtime dry-run 验证完成后，完整入口为：

```powershell
cd C:\Users\Howmu\code\AuraID\auraid2_ebsd_workflow-main
& C:\Users\Howmu\.conda\envs\AuraID\python.exe run_workflow.py `
  --workspace workspace.yaml `
  --entry run
```

当前仓库默认配置不会通过该入口；不要为了消除报错而在未校准时打开两个安全布尔闸门。

## 坐标标定状态与仍需补标区域

现有标注截图已经覆盖 Apreo 主界面、Select region 弹窗、Detector Setup、Live Points
Inspection 和 Map Acquisition 主界面。EBSD mode 开关明确采用 Apreo 主界面的 `ui_012`，
Select region 弹窗中的下拉菜单和 `Go To` 也已完成标注。

`workspace.yaml` 的 `coordinate_sources` 新增以下 6 组组件标注：

- `Apreo_move_to_ebsd_position_components.json`；
- `EBSD_interface_LivePointsInspection_Add_Phases_components.json`；
- `EBSD_interface_MapAcquisition_File_components.json`；
- `EBSD_interface_MapAcquisition_File_ANG_components.json`；
- `EBSD_interface_MapAcquisition_File_HDF5_components.json`；
- `EBSD_interface_MapAcquisition_File_Save_OK_components.json`。

它们提供了本轮 10 个已命名控件：`apreo_move_to_ebsd_ok`、`phase_dialog_main_frame`、
`phase_dialog_add_phase_button`、`phase_dialog_close_button`、`xtal_export_ang_menu_item`、
`xtal_export_hdf5_menu_item`、`xtal_export_ang_filename_input`、`xtal_export_ang_save_button`、
`xtal_export_hdf5_confirm_button` 和 `xtal_export_result_ok_button`。当前 `controls` 中已不再有
`null`，旧的 `phase_dialog_search_input`、`phase_dialog_first_result` 和通用
`save_dialog_filename_input` 不再使用。

`regions.xtal_detector_insertion_status` 仍为 `null`；该区域应完整覆盖 Detector Setup 的
`State`、`Actual position (mm)` 和 `Actual position name`，用于每次移动前后的审计截图。
生产 `run` 仍会在 preflight 列出该缺项并阻断，不会因为所有 `controls` 已有坐标而绕过安全门。

此外，倍率/电压/电流子输入框、Position/WD/Tilt、Map Start/File 等坐标是从
大区域截图中细分得到的候选值，不等同于已完成语义标定。`workspace.yaml` 的
`metadata.ui_calibration` 列出了这些控件；必须在 Runtime `--dry-run` 下逐项核验后，才能打开
`ui_calibration_confirmed` 总闸门。

## 启动 GUI Runtime

```powershell
cd C:\Users\Howmu\code\AuraID\auraid2_gui_runtime-main\auraid2_gui_runtime-main
& C:\Users\Howmu\.conda\envs\AuraID\python.exe -m auraid2_gui_runtime --port 8765
```

建议先以 Runtime 的 `--dry-run` 模式做动作轨迹验证，再连接真实桌面。由于 Runtime 没有窗口
聚焦 API，Apreo/xTALView 必须处于与标注截图一致的前台布局。

## 测试

```powershell
& C:\Users\Howmu\.conda\envs\AuraID\python.exe -m unittest discover -s tests -v
```

测试使用共享 `MockEbsdEnvironment`、可改变状态的 `MockGui` 和独立读取状态的
`MockStateReader`，不接触真实桌面或设备。它会区分“GUI 返回成功”和“环境状态确实改变”。
