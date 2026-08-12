# EBSD 采集 Workflow 设计与约束

_Apreo 与 xTALView 的操作顺序、安全门、质量门控和导出验收条件_

---

## 📋 阶段与检查点

| 阶段 | 实现方法 | 成功检查点 |
| --- | --- | --- |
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

## 状态读取边界

Workflow 不再直接读取供应商 SDK 对象，也不在各阶段直接调用人工输入函数。所有环境观测统一通过
`EbsdStateReader` 返回 `ObservationResult`；结果同时携带 `value`、`source`、`confidence` 和
可选的 `evidence_path`。

- `OperatorStateReader` 是默认生产实现，包装原有人工输入和 `Alt+Tab` 回焦流程，因此真实设备
  流程的提示名称、确认时机与安全行为保持不变。
- `MockEbsdEnvironment` 是测试中的共享状态；`MockGui` 的语义动作会修改该状态，
  `MockStateReader` 再独立读取它。这样可以检测“GUI 调用返回 `ok`，但设备状态没有改变”的
  false success。
- `OcrStateReader` 是可选装饰器，目前覆盖 Stage Z/FWD、Index Quality 和
  Total Acquisition Time 三类数值。它依赖注入的 `OcrBackend`；OCR 无法解析或后端异常时，
  会回退到所配置的 Reader。项目尚未绑定具体 OCR 引擎，也不会默认启用 OCR。
- 碰撞路径、设备到位和风险动作仍由默认的人工 Reader 确认；不能仅凭 OCR 数值绕过这些安全门。

## 🔄 采集主流程

> ⚠️ **安全门：** 平台停止状态、Stage Z/FWD 数值、探头插入路径和 Map 完成状态必须由现场操作员确认。任一检查被否决时，流程在下一次硬件动作前终止；终止流程不会自动回撤已经插入的探头。

> 📌 **当前状态：** 下述内容是已经编码的目标执行顺序，不代表当前配置已允许操作硬件。`workspace.yaml` 仍将 `hardware_actions_enabled`、`ui_calibration_confirmed` 和 `operator_input_enabled` 设为 `false`；虽然所有 `controls` 已有坐标，`regions.xtal_detector_insertion_status` 仍为 `null`，且样品参数尚未补齐。`_preflight` 会在任何 GUI 动作之前终止，不能绕过该门控。

### 流程总览

```mermaid
flowchart TB
    accTitle: EBSD 采集主流程
    accDescr: EBSD 采集从 Apreo 定位与对焦开始，经过 xTALView 探头两级安全插入和五点质量门控，最后完成 Map 采集及 ANG、HDF5 导出；碰撞风险或质量不达标会终止流程

    start([🏁 开始完整采集])

    subgraph apreo ["⚙️ Apreo 准备与定位"]
        select_region[⚙️ 开启 mode 并选 Region] --> set_beam[⚙️ 设置探测器参数]
        set_beam --> locate_sample[🔍 对齐视图并定位样品]
        locate_sample --> verify_z[🔍 Link Z 并验证范围]
        verify_z --> move_ebsd[⚙️ 移至 EBSD position]
        move_ebsd --> focus_tilt[🔍 F9 对焦并启用 Tilt]
    end

    subgraph detector ["🔍 xTALView 探头插入"]
        open_setup[⚙️ 打开 Detector Setup] --> preview_safe[🔍 悬停 Safe 并预检]
        preview_safe --> safe_gate{Safe 路径无接触风险？}
        safe_gate -->|无风险| move_safe[⚙️ 插入至 Safe 位置]
        move_safe --> preview_full[🔍 悬停 Full 并预检]
        preview_full --> full_gate{Full 路径无接触风险？}
        full_gate -->|无风险| move_full[⚙️ 插入至 Full 位置]
        move_full --> acquire_image[📥 获取新探测器图像]
    end

    subgraph quality_map ["📊 质量门控与采集"]
        add_phases[⚙️ 添加全部材质物相] --> sample_points[📊 均匀采集五点]
        sample_points --> iq_gate{平均 IQ 大于 28？}
        iq_gate -->|通过| configure_map[⚙️ 配置 Full-screen map]
        configure_map --> acquire_map[📊 等待 Map 采集完成]
        acquire_map --> export_results[📤 导出 ANG 与 HDF5]
    end

    abort([❌ 终止采集并人工恢复])
    done([✅ 采集与导出完成])

    start --> select_region
    focus_tilt --> open_setup
    safe_gate -->|有风险| abort
    full_gate -->|有风险| abort
    acquire_image --> add_phases
    iq_gate -->|未通过| abort
    export_results --> done

    classDef process fill:#dbeafe,stroke:#2563eb,stroke-width:2px,color:#1e3a5f
    classDef decision fill:#fef9c3,stroke:#ca8a04,stroke-width:2px,color:#713f12
    classDef success fill:#dcfce7,stroke:#16a34a,stroke-width:2px,color:#14532d
    classDef danger fill:#fee2e2,stroke:#dc2626,stroke-width:2px,color:#7f1d1d

    class start,select_region,set_beam,locate_sample,verify_z,move_ebsd,focus_tilt,open_setup,preview_safe,move_safe,preview_full,move_full,acquire_image,add_phases,sample_points,configure_map,acquire_map,export_results process
    class safe_gate,full_gate,iq_gate decision
    class done success
    class abort danger
```

### 默认参数与硬门

| 配置项 | 默认值 | 执行规则 |
| --- | ---: | --- |
| `region` | `Flat Region` | 可选 `Flat Region`、`Edge1`、`Edge2`、`Pre-tilted Region` |
| `setup_magnification_x` | `300×` | 样品定位阶段的导航倍率 |
| `sample_magnification_x` | `600×` | 样品要求的最终倍率，可按样品调整 |
| `focus_magnification_factor` | `2.0` | 对焦倍率为最终倍率的两倍，默认 `1200×` |
| `accelerating_voltage_kv` | `10.00 kV` | 可按样品类型调整 |
| `beam_current_na` | `3.2 nA` | 可按样品类型调整 |
| Stage Z/FWD | `13–15 mm` | 含边界；超出范围立即终止 |
| Live Points | `5` 点 | 中心和四个象限各一点 |
| `index_quality_min_exclusive` | `28` | 五点原始 IQ 算术平均值必须严格大于该值 |
| `map_step_size_nm` | `500 nm` | 可按采集要求调整，但必须为正数 |

### Apreo 定位与成像准备

1. **进入 EBSD mode 并选择 Region。** 检查 `Turn on/off EBSD mode` 当前状态；仅在尚未开启时点击，避免把已经开启的模式关闭。打开 EBSD mode 后，在弹窗中点击 `select_region下拉菜单`，选择 `Flat Region`、`Edge1`、`Edge2` 或 `Pre-tilted Region`，然后点击 `Go To`。等待后必须确认 Region 正确且平台已经停止移动。
2. **设置探测器参数。** 根据样品类型修改“探测器参数栏”的导航倍率、加速电压和束流电流；默认依次为 `300×`、`10.00 kV` 和 `3.2 nA`。截图留证并确认界面显示值与配置一致。
3. **对齐视图并定位样品。** 同时观察装置正视图、装置俯视图、探测器视图1和探测器视图2。正视图与俯视图方向不一致时，可将俯视图旋转 `0°`、`90°`、`180°` 或 `270°` 作为对齐证据；俯视图只用于观察，不作为移动点击目标。确认相关视图左上角均为播放状态后，只能在装置正视图、探测器视图1或探测器视图2中双击目标位置；移动完成后确认平台已经停止且样品位于目标区域。
4. **关联并校验 Stage Z/FWD。** 点击 `Link Z to FWD`，将当前 Z 轴值转换为探测器至样品台距离，再读取“EBSD mode 可调节详细参数”中 Stage 的 Z/FWD 数值。只有数值处于 `13–15 mm`（含边界）时才能继续，超界立即终止。
5. **移动至 EBSD position。** 在“EBSD mode 可调节详细参数”的 `Position` 下点击 `EBSD`。确认 `Move to EBSD position` 对话框已经出现且本次移动安全后，点击 `OK`；等待并确认平台停止、对话框关闭。
6. **自动曝光。** 在探测器视图1下方将倍率设置为样品最终倍率的两倍，默认由 `600×` 得到 `1200×`，然后按 `F9` 执行自动曝光并等待曝光完成。
7. **调节 WD 对焦。** 逐步保存探测器视图1的截图并记录清晰度历史，不录制视频；以有限步长调节 `WD`，直到找到已观测位置中的最佳焦点。返回最佳位置后重新计算最终清晰度；未达到标定阈值时终止，不进入后续阶段。
8. **恢复最终倍率并启用倾斜校正。** 将倍率恢复为样品要求值，默认 `600×`。检查 `Tilt Correction` 当前状态，仅在未勾选时点击，并确认最终倍率与勾选状态正确。

### xTALView 探头插入与质量门控

9. **分两级安全插入探头。** 将窗口2的 xTALView 置于前台并进入 `Detector Setup`，先确认 `State: Ready`、探头停止且 CCD Camera 正视图可用。将鼠标移动到 `Move to Safe Inserted Position` 上但不点击，保存并分析装置正视图；只有操作员确认整个路径无接触风险后才点击。确认 Safe 移动完成、状态恢复为 `Ready`、实际位置正确且仍无接触后，再用完全相同的“悬停预览—正视图检查—人工确认”流程执行 `Move to Full Inserted Position`。当前实现不使用模型自动判断碰撞；任一级存在风险都必须在点击前终止。
10. **获取插入后的新图像。** 点击 `acquire new image`，等待新图像生成，并确认探测器视图已经更新且探头仍未接触样品。
11. **配置材质物相。** 进入 `Live Points Inspection`，点击 `Add Phases`。弹窗的 `main_frame` 是包含多个材质的动态候选列表；当前没有 OCR 或按文本定位具体候选行的能力，因此不宣称自动识别行。操作员必须按 `material_phases` 在 `main_frame` 中选择一个或多个材质；所需材质不在当前可见区域时，将鼠标置于 frame 内并向下滚动。操作员确认选择完成后，workflow 依次点击 `add_phase_button` 和 `close_button`，然后再由操作员确认所有要求材质均出现在 `Active Phases` 中。`existing_phases` 中已有的材质不重复添加。
12. **执行五点 Index Quality 门控。** 选择 `Single Pattern Acquisition`，在探测器视图的中心、左上、右上、左下和右下均匀采集五点。逐点保存 Pattern 与 `Phases analysis results`，并记录未舍入的原始 `Index Quality`。使用五点算术平均值判断：仅当平均值严格大于 `28` 时进入 Map；平均值小于或等于 `28`、数值缺失或非有限时立即终止 Map 与导出。此时探头可能仍在 Full 位置，必须由操作员按设备规程恢复安全状态。

### Map 采集与结果导出

13. **配置并完成 Map Acquisition。** 进入 `Map Acquisition`，在探测器视图窗口中右键打开菜单并选择 `Full-screen map`。在 `Resolution & Size` 中选择 `Fixed Map Size`，按要求设置 `Step Size`，默认 `500 nm`。记录 `Total Acquisition Time`，点击 `Map Start` 启动采集，按该时长加安全缓冲分段等待，最后由操作员确认处理已经完成。
14. **导出两种结果。** Map 完成后，ANG 依次执行 `File > Export as ANG`、在弹窗中输入绝对文件名、点击 `Save`、再点击最终通用 `OK`。HDF5 依次执行 `File > Export as HDF5`；其弹窗中的 `Save location` 由 xTALView 预填，在该位置已指向 `export.directory` 的前提下直接点击 `Confirm`，然后点击最终通用 `OK`。workflow 在导出前快照该目录，导出后只接受唯一新建且非空的 `.h5`/`.hdf5` 候选；若候选不是计划目标名，则在不覆盖任何已有文件的前提下重命名为“样品名称 + 同一运行时间戳”（计划名默认使用 `.hdf5`，也兼容 `.h5`）。候选为 0 个或多个时立即失败，不猜测文件。只有 ANG 和 HDF5 都通过验证后才写入 `99_complete`。

## ⚙️ 配置与动作边界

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
- 材质名称去重但保持原顺序；`existing_phases` 中已有的材质不会重复添加。Add Phases
  的 `main_frame` 只标定了动态列表区域，未标定各材质行；当前安全实现是操作员在该区域内
  选择和滚动，workflow 不会用固定行号或模糊坐标猜测物相。
- 对焦最多在两个方向各搜索有限步数并返回已观测到的最佳位置；恢复后会重新计算最终画面，
  最终分数低于正数标定阈值时禁止进入 Tilt、物相和采集阶段，不能借历史高分通过。
- Full-screen map 必须使用右键打开上下文菜单。
- 单次 Runtime wait 不超过 30 秒，长采集等待会拆分，避免 HTTP 60 秒超时。
- 导出目录必须在任何硬件动作前存在且可写；ANG/HDF5 目标也在此前规划并确认不存在。
  两种格式使用同一个时间戳，清理 Windows 非法字符，拒绝覆盖、旧文件假成功和空文件。
  HDF5 的 xTALView 预填 `Save location` 必须指向 `export.directory`；workflow 只在该目录中接受唯一
  新建且非空的 `.h5`/`.hdf5` 文件，必要时无覆盖重命名，候选数不等于 1 则失败。
- 当前没有跨进程 resume；每次运行需要操作员确认是新的完整采集，失败后必须先恢复安全状态。

## 🔍 当前无法自动验证的状态

现有 Runtime 只能执行底层动作和截图，Agent 后端处于禁用状态，也没有配置具体 OCR/Vision
后端。虽然已经提供可注入的 `OcrStateReader` 边界，但默认生产运行仍由操作员现场确认下列状态：

- 相关视图是否处于播放状态；
- Link Z 后实际 Stage Z/FWD 数值；
- Total Acquisition Time 换算后的秒数；
- Apreo/xTALView 是否确实处于前台；
- Add Phases 动态 `main_frame` 中需要的材质行是否已选中；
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

## ✍️ 标注与校准状态

EBSD mode 开关已明确映射到 Apreo 主界面的 `ui_012`，Select region 弹窗中的下拉菜单与
`Go To` 也已完成标注。本轮又向 `coordinate_sources` 加入 6 组组件数据：

- `Apreo_move_to_ebsd_position_components.json`；
- `EBSD_interface_LivePointsInspection_Add_Phases_components.json`；
- `EBSD_interface_MapAcquisition_File_components.json`；
- `EBSD_interface_MapAcquisition_File_ANG_components.json`；
- `EBSD_interface_MapAcquisition_File_HDF5_components.json`；
- `EBSD_interface_MapAcquisition_File_Save_OK_components.json`。

它们标定了 `apreo_move_to_ebsd_ok`、Add Phases 的 `main_frame`/`add_phase_button`/
`close_button`，以及 ANG/HDF5 菜单项、ANG 文件名与 Save、HDF5 Confirm 和两种导出共用的
最终 OK，共 10 个 controls。当前 `controls` 已无 `null`；旧的物相搜索框、首个搜索结果以及
两种格式共用的保存文件名输入假设已移除。

`regions.xtal_detector_insertion_status` 仍为 `null`；它必须覆盖 Detector Setup 的 `State`、
`Actual position (mm)` 与 `Actual position name`。因此生产 preflight 仍会阻断完整执行。
其他从大区域截图手工细分的候选坐标也必须逐项在实际 1920x1200 布局下校准。只有完成全部校准
后才能将 `ui_calibration_confirmed` 设为 `true`；单纯填入一个合法矩形不会绕过此安全闸门。
