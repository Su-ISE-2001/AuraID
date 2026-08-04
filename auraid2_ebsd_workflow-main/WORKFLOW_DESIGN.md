# EBSD 采集 Workflow 设计与约束

## 阶段与检查点

| 阶段 | 实现方法 | 成功检查点 |
|---|---|---|
| 前置校验 | `_preflight` | `00_preflight` |
| EBSD mode 与 Region | `enter_ebsd_region` | `10_region_ready` |
| 束流参数 | `configure_detector_parameters` | `20_beam_ready` |
| 样品定位 | `locate_sample` | `30_sample_located` |
| Z/FWD 安全检查 | `link_and_validate_fwd` | `40_fwd_verified` |
| EBSD Position | `move_to_ebsd_position` | `50_ebsd_positioned` |
| F9、WD 对焦、Tilt | `prepare_image_quality` | `60_focus_tilt_ready` |
| Detector Setup、Safe/Full 插入、新图像 | `prepare_xtal_detector` | `65_xtal_detector_ready` |
| 材质物相 | `configure_phases` | `70_phases_ready` |
| 五点 Index Quality 门控 | `assess_live_points_quality` | `75_live_points_quality_passed` |
| Map 参数 | `configure_map` | `80_map_ready` |
| Map 采集 | `acquire_map` | `90_acquired` |
| ANG/HDF5 | `export_results` | `95_ang_exported`、`96_hdf5_exported` |
| 完成 | `run` | `99_complete` |

## 配置与动作边界

- 所有点击目标使用归一化屏幕坐标；小控件使用中心点，不使用随机采样。
- 俯视图只用于观察/旋转对齐，不允许作为移动点击目标。
- 允许移动的视图只有正视图、探测器视图1和探测器视图2。
- Stage Z/FWD 的硬安全窗固定为 13–15 mm；配置只能缩窄该范围，不能扩大，超界立即失败。
- EBSD mode 与 Tilt Correction 在每次运行现场重新确认；只有操作员回答当前未启用时才点击，
  不依赖可能在失败重跑后过期的初始状态配置。
- 当前版本只允许操作员辅助切换应用：操作员将目标应用置于前台后直接返回终端确认，代码再用
  一次 `Alt+Tab` 返回目标应用；不会从 Apreo 盲目猜测“上一个窗口”就是 xTALView。
- Go To、双击定位和 EBSD Position 在固定等待后均要求操作员确认平台已经停止移动。
- xTALView 探头严格按 Safe 后 Full 的语义顺序插入，不能按按钮在屏幕上的左右顺序推断。
  每一级都先执行无点击的鼠标悬停、等待预览、保存正视图和状态证据，再由操作员确认路径无
  接触风险；否决时在该按钮点击前失败。
- 发出插入命令后会立即将鼠标预置到 xTALView 的 Stop Movement；操作员留在软件内持续观察，
  如有风险直接人工点击，终端输入不作为急停通道。固定等待不是到位判据；操作员必须报告
  `complete`，并确认 `State: Ready`、实际位置和无接触后才能继续。`stopped` 与 `abort` 只是
  事后状态报告，都会终止流程，不会发出延迟的 Stop 命令。
- Live Points 固定采集中心和四个象限五点，局部归一化坐标分别为 `(0.5, 0.5)`、
  `(0.25, 0.25)`、`(0.75, 0.25)`、`(0.25, 0.75)`、`(0.75, 0.75)`。使用五个未舍入
  Index Quality 的算术平均值；只有平均值严格大于 28 才允许进入 Map。
- 探头插入或 IQ 门控失败会阻止 Map 与导出，但不会自动回撤探头；状态记录会明确提示探头可能
  仍处于插入位置，现场操作员负责按设备规程恢复安全状态。
- 材质名称去重但保持原顺序；`existing_phases` 中已有的材质不会重复添加。
- 对焦最多在两个方向各搜索有限步数并返回已观测到的最佳位置；恢复后会重新计算最终画面，
  最终分数低于正数标定阈值时禁止进入 Tilt、物相和采集阶段，不能借历史高分通过。
- Full-screen map 必须使用右键打开上下文菜单。
- 单次 Runtime wait 不超过 30 秒，长采集等待会拆分，避免 HTTP 60 秒超时。
- 导出目录必须在任何硬件动作前存在且可写；ANG/HDF5 目标也在此前规划并确认不存在。
  两种格式使用同一个时间戳，清理 Windows 非法字符，拒绝覆盖、旧文件假成功和空文件。
- 当前没有跨进程 resume；每次运行需要操作员确认是新的完整采集，失败后必须先恢复安全状态。

## 当前无法自动验证的状态

现有 Runtime 只能执行底层动作和截图，Agent 后端处于禁用状态，也没有 OCR。因此下列状态必须
由操作员在运行现场确认：

- 相关视图是否处于播放状态；
- Link Z 后实际 Stage Z/FWD 数值；
- Total Acquisition Time 换算后的秒数；
- Apreo/xTALView 是否确实处于前台；
- 要求的材质是否都在 Active Phases；
- 探头 Safe/Full 插入路径是否与样品存在接触风险；
- Detector Setup 是否为 `State: Ready`、探头是否停止以及实际插入位置；
- 五个采样点的 Index Quality 数值；
- Map Acquisition 是否已经完成；
- Tilt Correction 初始是否已勾选。

代码会保存这些阶段的截图证据，但 GUI Runtime 返回 `status=ok` 仅表示鼠标/键盘原语已执行，
不代表软件或硬件状态已经变化。

每次 stdin 确认都会带目标应用名称。操作员必须先将该应用置于前台，再直接切回终端输入；代码
随后执行一次 `Alt+Tab` 返回目标应用。因为 Runtime 没有按窗口标题聚焦的能力，如果两次切换之间
经过其他窗口，工作流必须停止，不能继续使用绝对坐标。

## 后续标注

完整执行还依赖 EBSD mode 真实开关、Move to EBSD 确认框、Add Phases 对话框、导出/保存
对话框的子控件坐标，以及覆盖 Detector Setup 中 `State`、`Actual position (mm)` 与
`Actual position name` 的 `xtal_detector_insertion_status` 区域。`ui_012` 与 `ui_016` 当前
名称重复，因此开关坐标保持为 `null`。
其他从大区域截图手工细分的候选坐标也必须逐项在实际 1920x1200 布局下校准。只有完成全部校准
后才能将 `ui_calibration_confirmed` 设为 `true`；单纯填入一个合法矩形不会绕过此安全闸门。
