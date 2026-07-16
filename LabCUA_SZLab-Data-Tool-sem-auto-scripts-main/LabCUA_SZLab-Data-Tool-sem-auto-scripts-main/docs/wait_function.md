# 等待函数说明 (Wait Function)

本文档介绍轨迹采集脚本中的**智能等待**机制：`wait_ui_ready` 与底层 `wait_until_ui_ready`。用于替代长时间固定 `time.sleep`，既能把“等待”记录进轨迹（每步 `wait` + 截图），又能根据**界面是否就绪**结束等待，便于模型理解“操作 → 等待 → 就绪 → 下一步”的因果关系。

---

## 1. 为什么需要专门的等待函数？

- **轨迹要可被模型理解**：若只用 `time.sleep(5)`，轨迹里没有“等了 5 秒”的步骤和对应截图，模型看不到“等完后的界面长什么样”。
- **用 `execute_action("wait", ...)` 循环**：每次等待一小段（如 0.5s）就发一次 `wait`、拿一张截图，轨迹里就有多步“等待 + 截图”，最后一步的截图即“就绪”状态。
- **何时结束等待**：
  - **按“指定区域是否稳定”结束**：在某个矩形区域内比较前后两帧是否有像素级变化；无变化则认为 UI 就绪。
  - **按“固定时长”结束**：不检测画面，只按给定秒数循环发 `wait`，适合无法用画面判断的场景（如弹窗、下拉菜单展开）。

因此提供了**两种模式**，由上层 `wait_ui_ready` 统一封装。

---

## 2. 函数分层

| 层级 | 函数 | 位置 | 作用 |
|------|------|------|------|
| 脚本层 | `wait_ui_ready` | `su8600powder1.py` | 对外入口：选择“按区域稳定”或“按时间等”，并传入区域、时长等参数。 |
| 底层 | `wait_until_ui_ready` | `cv_utils/img_utils.py` | 只做“按区域稳定性”的循环：每次 `execute_action("wait", check_interval)`，再比较前后截图，稳定则返回。 |

- **use_region=True** 时：`wait_ui_ready` 内部会调用 `wait_until_ui_ready`。
- **use_region=False** 时：`wait_ui_ready` 自己按 `seconds` 循环发 `wait`，不调用 `wait_until_ui_ready`。

---

## 3. 两种模式说明

### 3.1 模式一：按指定区域像素稳定性（use_region=True，默认）

- **含义**：在指定矩形区域（或默认 SEM 主图区域/全图）内，比较“当前截图”与“上一帧截图”；若差异小于阈值，认为该区域**无像素级变化**，即 UI 已就绪，结束等待。
- **不依赖“要等多少秒”**：结束时机由画面决定，可能几秒就稳定，也可能更久；`seconds` 在本模式下仅作为**安全超时**（防止永远不稳定）。
- **适用**：界面有明显“从变化到静止”的过程，如 SEM 成像稳定、对焦完成、拍摄完成、弹窗关闭后主界面不再闪烁等。

**流程简述**：

1. 用上一帧（或当前一帧）作为参考图。
2. 循环：
   - 若已超过 `max_wait`（或你传入的 `seconds`）→ 超时退出。
   - 调用 `execute_action("wait", content=str(check_interval), step_instruction=description)`（例如每 0.5s 一次）。
   - 取当前截图（通常来自 `collector.last_screenshot`）。
   - 用 `is_capture_complete(current, previous, check_region)` 判断该区域是否稳定。
   - 若稳定 → 结束，返回；否则把当前图设为下一轮的 previous，继续循环。

这样轨迹中会留下多步 `wait` 记录和截图，**最后一步的截图就是“已就绪”的界面**。

### 3.2 模式二：按固定时长（use_region=False）

- **含义**：不做任何画面检测，只按你给的 `seconds` 总时长，每隔 `interval`（如 0.5s）发一次 `execute_action("wait", ...)`，直到累计时间 ≥ `seconds`。
- **适用**：无法或不需要用画面判断“就绪”的场景，例如“最小化窗口后等 1 秒”“下拉菜单展开后等 1 秒”等。

**流程简述**：

1. 若 `seconds ≤ 0.5`，直接调用原有短等待（不进入循环）。
2. 否则在循环中反复执行 `execute_action("wait", content=str(interval), step_instruction=description)`，直到 `elapsed ≥ seconds`。
3. 结束后用 `get_observation()` 刷新 `last_screenshot`，保证后续步骤拿到的是“等完以后”的图。

---

## 4. wait_ui_ready 参数说明

在 `su8600powder1.py` 中调用示例：

```python
wait_ui_ready(
    collector_=collector_,
    description="Wait image to be stable after Z value update",
    use_region=True,
    seconds=2.0,
)
```

| 参数 | 类型 | 默认 | 说明 |
|------|------|------|------|
| `collector_` | TrajectoryCollector | 必填 | 采集器实例，用于发 `wait` 和取截图。 |
| `description` | str | 必填 | 本段等待的说明，会作为每步 `wait` 的 `step_instruction` 写入轨迹。 |
| `use_region` | bool | True | 是否按**指定区域像素稳定性**结束；False 表示按**固定时长**结束。 |
| `seconds` | float \| None | None | **use_region=False** 时：表示要等的总时长（秒），必填。**use_region=True** 时：仅作稳定性检测的**超时时间**（秒），不填则用 `max_wait_stability`。 |
| `region_left` | float \| None | None | 检测区域左边界，归一化坐标 0~1。 |
| `region_top` | float \| None | None | 检测区域上边界。 |
| `region_right` | float \| None | None | 检测区域右边界。 |
| `region_bottom` | float \| None | None | 检测区域下边界。 |
| `use_sem_region` | bool | True | 仅当 **use_region=True** 且未提供四个 region_* 时有效：True 使用脚本内 `SEM_IMAGE_REGION`，False 使用全图（None）。 |
| `interval` | float | 0.5 | 每次 `wait` 的间隔（秒），建议 0.5 或 1.0，便于轨迹细粒度与后期处理。 |
| `max_wait_stability` | float | 300.0 | **use_region=True** 且未提供有效 `seconds` 时，用作稳定性检测的最大等待时间（秒）。 |

**区域优先级**（use_region=True 时）：

1. 若 `region_left, region_top, region_right, region_bottom` 四个都给出 → 用这四者构成的矩形。
2. 否则若 `use_sem_region=True` → 用 `SEM_IMAGE_REGION`（脚本内常量）。
3. 否则 → 全图（`check_region=None`）。

---

## 5. 底层：wait_until_ui_ready 与稳定性判定

`cv_utils/img_utils.py` 中的 `wait_until_ui_ready(collector, check_region, check_interval, max_wait, step_instruction)` 只负责“按区域稳定”的循环逻辑，不处理“按时间等”的分支。

**稳定性判定**由 `is_capture_complete(current_screenshot, previous_screenshot, check_region, ...)` 完成：

- 在 `check_region` 指定的矩形内，将当前帧与上一帧转为灰度并比较。
- 计算**差异像素占比**（差值 > 10 的像素比例）和**相似度**（基于均方误差的 0~1 分数）。
- 若 **差异像素占比 < 0.01** 或 **相似度 > 0.99**，认为“无变化”，即就绪。

因此“指定区域有无像素级变化”就是指：该区域内前后两帧是否满足上述阈值；满足则结束等待。

---

## 6. 使用示例

**按 SEM 主图区域稳定结束（默认 SEM 区域，超时 20 秒）：**

```python
wait_ui_ready(
    collector_=collector_,
    description="Wait Beam Align (beam alignment) to finish",
    use_region=True,
    seconds=20.0,
)
```

**按自定义矩形区域稳定结束：**

```python
wait_ui_ready(
    collector_=collector_,
    description="Wait ROI stable",
    use_region=True,
    seconds=30.0,
    region_left=0.1,
    region_top=0.2,
    region_right=0.8,
    region_bottom=0.9,
)
```

**不检测区域，固定等 2 秒（例如下拉菜单展开）：**

```python
wait_ui_ready(
    collector_=collector_,
    description="Wait detector drop-down menu to open",
    use_region=False,
    seconds=2.0,
)
```

---

## 7. 与轨迹数据的关系

- 每次 `execute_action("wait", content=str(interval), step_instruction=description)` 都会在轨迹中增加一步，并保存该步对应的截图。
- **use_region=True** 时，循环会在“检测到区域稳定”时退出，因此**最后一步 wait 的截图就是“界面已就绪”的状态**，下一步操作应基于该截图理解。
- 这样模型在回放或学习轨迹时，能明确看到“等待 → 界面稳定 → 下一步操作”的时序与画面，避免“不知道等完以后界面长什么样”的问题。

---

## 8. 小结

| 需求 | 推荐用法 |
|------|----------|
| 等界面/图像稳定再往下走 | `use_region=True`，必要时传 `region_left/top/right/bottom` 或依赖 `SEM_IMAGE_REGION`；`seconds` 仅作超时。 |
| 只等固定时间，不看画面 | `use_region=False`，并传 `seconds=总时长`。 |
| 希望轨迹里每步都有截图、且结束时的截图代表“就绪” | 统一用 `wait_ui_ready`，避免在脚本里直接长时 `time.sleep`。 |

底层稳定性判定在 `cv_utils/img_utils.py` 的 `is_capture_complete` 与 `wait_until_ui_ready` 中实现；脚本层入口与参数封装在 `su8600powder1.py` 的 `wait_ui_ready`。
