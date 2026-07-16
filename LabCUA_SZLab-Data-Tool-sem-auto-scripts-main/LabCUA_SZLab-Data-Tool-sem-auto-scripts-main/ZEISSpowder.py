"""
ZEISS Xradia Versa automated trajectory acquisition script for powder CT sample.

本脚本是参考 `su8600powder1.py` 的结构，结合
《扫描设置_ZEISS Xradia Versa_Scout-and-Scan_QuickRefGuide_Objectives+FPX_CN》
中的推荐流程与参数，为 ZEISS Xradia Versa（Scout-and-Scan 界面）
编写的示例自动化脚本骨架。

当前版本主要完成（对应指南中的步骤 6、18–20 等）：
1. 日志与采集器（TrajectoryCollector）初始化
2. 常用等待函数 `time_sleep` / `wait_ui_ready`
3. 打开 / 激活 ZEISS 软件窗口
4. 设置扫描参数（物镜/Objective、体素大小、kV、功率、曝光、投影数、Bin 等）
5. 按推荐的 0.4X / FPX 粉末扫描条件循环执行多次 3D 扫描

注意：
- 所有坐标均为占位值，需要在实际机器上通过截图/标定后替换。
- 请结合你提供的 PDF（扫描设置_ZEISS Xradia Versa_Scout-and-Scan_QuickRefGuide_Objectives+FPX_CN）
  手动确认各参数、按钮的位置与名称。

=============================================================================
【整个脚本工作流程简介】
=============================================================================
1. 启动与配置（if __name__ == "__main__"）
   - 设置单屏桌面 DESKTOPS["Main_Screen"]、保存目录 ROOT_DIR、扫描次数 scan_count 等。
   - 创建 TrajectoryCollector：连接远程桌面服务(如 127.0.0.1:8001)，用于发送点击/按键动作并录制轨迹。

2. 主流程 try 块
   (1) 获取首帧截图，用当前分辨率更新 SEM_IMAGE_REGION（用于后续“区域是否变化”的检测）。
   (2) 若 need_open_software=True：执行第一步 step1_first_operation()，即打开软件（显示桌面→双击 ZEISS 图标→等待主窗口）。
       若为 False：弹出确认对话框，要求用户确认“软件已打开、样品就绪”等条件。
   (3) 执行第一步：step1_first_operation(collector) —— 你在这里写“第一个操作”（如点击某按钮）。
   (4) 循环 scan_count 次：
       每次调用 run_single_powder_scan()，内部依次：
         - set_powder_scan_parameters()：点击 Objective 下拉→输入物镜名→依次点击各输入框并填入
           voxel_size_um、tube_voltage_kV、power_W、exposure_s、projections、binning；
         - start_scan_and_wait()：点击 Start 按钮，然后 wait_ui_ready(..., wait_for_stable=True) 等待扫描结束。

3. 动作执行与轨迹记录
   - 所有实际操作都通过 collector.execute_action(action="click"/"doubleClick"/"press"/"scroll"/"wait", ...) 发出。
   - 每次 execute_action 会：把动作发到远程桌面执行（如 pyautogui），并记录到轨迹中（步骤说明、截图等）。
   - wait_ui_ready() 在等待期间会轮询截图，根据“区域是否变化/是否稳定”或固定秒数决定何时继续。

4. 异常与收尾
   - KeyboardInterrupt（如 ESC）：记录日志后退出。
   - 其他异常：打日志、弹窗提示、traceback。
   - finally：collector.end_collect() 结束采集并写入轨迹数据到 ROOT_DIR。
=============================================================================
"""

import os
import time
import datetime
import traceback

import pyautogui

from trajectory_collector import create_collector, TrajectoryCollector
from cv_utils.img_utils import wait_until_ui_ready, wait_until_region_changed, select_sample_from_sem
from cv_utils.region_change_utils import detect_region_change
from cv_utils.alignment_utils import check_sample_vs_red_line

import logging
from logging.handlers import RotatingFileHandler

# ==================== Logging ====================
os.makedirs("logs", exist_ok=True)
_log_formatter = logging.Formatter(
    "%(asctime)s - %(levelname)s - [%(filename)s:%(lineno)d]: %(message)s"
)
_file_handler = RotatingFileHandler(
    "logs/zeiss_powder.log",
    maxBytes=10 * 1024 * 1024,
    backupCount=5,
)
_file_handler.setFormatter(_log_formatter)
_console_handler = logging.StreamHandler()
_console_handler.setFormatter(_log_formatter)

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
if not logger.handlers:
    logger.addHandler(_file_handler)
    logger.addHandler(_console_handler)

# ==================== Desktop configuration ====================
# 单显示屏配置：只保留一个桌面端口即可。
# Format: "alias": "http://IP:PORT"
DESKTOPS = {
    "Main_Screen": "http://127.0.0.1:8001",
}

CURR_DIR = os.path.dirname(os.path.abspath(__file__))

# 在 ZEISS Scout-and-Scan 中的主成像/预览区域（占位，运行时会根据首帧截图更新）
SEM_IMAGE_REGION = (5 / 3840, 134 / 1080, 1280 / 3840, 980 / 1080)

# 你“选定的矩形 ROI 区域”（用于判断画面是否稳定不再变化、第五步样品对齐检测）
# 格式：(left, top, right, bottom) 归一化坐标，范围 0~1
# TODO: 用你的选区坐标替换
SELECTED_ROI_REGION: tuple[float, float, float, float] = SEM_IMAGE_REGION

# 第五步：样品 X 轴左右移动按钮的归一化坐标（旋转前，将样品对齐到红色竖线）
STEP5_BTN_MOVE_LEFT: tuple[float, float] = (0.329688, 0.719444)   # 左移按钮 (x, y)
STEP5_BTN_MOVE_RIGHT: tuple[float, float] = (0.456771, 0.718519)  # 右移按钮 (x, y)

# 第七步：旋转 90° 后，再次对齐时的左右移动按钮坐标
STEP7_BTN_MOVE_LEFT: tuple[float, float] = (0.425521, 0.720833)   # 左移按钮 (x, y)
STEP7_BTN_MOVE_RIGHT: tuple[float, float] = (0.456771, 0.715741)   # 右移按钮 (x, y)

# 第九步：样品检测与等待稳定的裁剪区域（屏幕截图位置）
STEP9_SAMPLE_CROP_REGION: tuple[float, float, float, float] = (0.092188, 0.101389, 0.371354, 0.604630)


def time_sleep(seconds: float) -> None:
    """统一封装 sleep，便于后续调试切换“单步执行”模式。"""
    step_by_step = False
    if step_by_step:
        pyautogui.confirm(text="Step by step", title="Debug", buttons=["ok"])
        time.sleep(1)
    else:
        time.sleep(seconds)


def wait_ui_ready(
    collector_: TrajectoryCollector,
    description: str,
    use_region: bool = True,
    seconds: float | None = None,
    region_left: float | None = None,
    region_top: float | None = None,
    region_right: float | None = None,
    region_bottom: float | None = None,
    use_sem_region: bool = True,
    interval: float = 0.5,
    max_wait_stability: float = 300.0,
    wait_for_stable: bool = False,
) -> None:
    """
    等待 UI 就绪（与 `su8600powder1.py` 中逻辑一致，便于复用）。

    1) use_region=True：
       - wait_for_stable=False：区域变化 -> 结束等待（适合等待界面响应/切换）
       - wait_for_stable=True：区域稳定 -> 结束等待（适合等待扫描结束）
    2) use_region=False：纯时间等待，结束后做一次区域变化检测日志记录。
    """
    if use_region:
        if all(v is not None for v in (region_left, region_top, region_right, region_bottom)):
            check_region = (region_left, region_top, region_right, region_bottom)
        elif use_sem_region:
            check_region = SEM_IMAGE_REGION
        else:
            check_region = None
        timeout = max_wait_stability if seconds is None or seconds <= 0 else seconds
        if wait_for_stable:
            wait_until_ui_ready(
                collector=collector_,
                check_region=check_region,
                check_interval=interval,
                max_wait=timeout,
                step_instruction=description,
            )
        else:
            wait_until_region_changed(
                collector=collector_,
                check_region=check_region,
                check_interval=interval,
                max_wait=timeout,
                step_instruction=description,
            )
        return

    # Mode 2: time-based wait
    if seconds is None or seconds <= 0:
        seconds = 0.5

    prev_screenshot = getattr(collector_, "last_screenshot", None)
    if seconds <= 0.5:
        time_sleep(seconds)
        curr_screenshot = collector_.get_observation()
        collector_.last_screenshot = curr_screenshot
    else:
        elapsed = 0.0
        start = time.time()
        while elapsed < seconds:
            collector_.execute_action(
                action="wait",
                content=str(interval),
                step_instruction=description,
            )
            elapsed = time.time() - start
        curr_screenshot = collector_.get_observation()
        collector_.last_screenshot = curr_screenshot

    if prev_screenshot is not None:
        if all(v is not None for v in (region_left, region_top, region_right, region_bottom)):
            check_region = (region_left, region_top, region_right, region_bottom)
        elif use_sem_region:
            check_region = SEM_IMAGE_REGION
        else:
            check_region = None
        try:
            result = detect_region_change(
                prev_img=prev_screenshot,
                curr_img=curr_screenshot,
                region=check_region,
            )
            logger.info(
                f"[wait_ui_ready-time] region_changed={result.changed}, "
                f"diff_ratio={result.diff_ratio:.4f}, similarity={result.similarity:.4f}"
            )
        except Exception as e:
            logger.info(f"[wait_ui_ready-time] 区域变化检测失败: {e}")


def region_changed_once(
    collector_: TrajectoryCollector,
    region: tuple[float, float, float, float] | None,
    interval_s: float = 0.5,
    log_prefix: str | None = None,
) -> tuple[bool, float, float]:
    """
    判断“选中的矩形区域”在前后两帧之间是否发生变化。

    - **region**: (left, top, right, bottom) 的归一化坐标，范围 0~1。
      传 None 则对整张图进行判断（不推荐，通常只看 ROI 更稳）。
    - **interval_s**: 两帧之间的等待时间。

    返回 (changed, diff_ratio, similarity)：
    - changed: True 表示发生变化
    - diff_ratio / similarity: 来自 `detect_region_change` 的结果，便于你调参/打日志
    """
    prev = collector_.get_observation()
    collector_.last_screenshot = prev
    if interval_s > 0:
        time_sleep(interval_s)
    curr = collector_.get_observation()
    collector_.last_screenshot = curr

    result = detect_region_change(prev_img=prev, curr_img=curr, region=region)
    if log_prefix:
        logger.info(
            f"[{log_prefix}] region_changed={result.changed}, "
            f"diff_ratio={result.diff_ratio:.4f}, similarity={result.similarity:.4f}"
        )
    return result.changed, float(result.diff_ratio), float(result.similarity)


# ==================== ZEISS-specific operations ====================

def step1_first_operation(collector_: TrajectoryCollector) -> None:
    """
    第一步：打开 ZEISS Scout-and-Scan 软件主窗口。

    顺序：点击任务栏“显示桌面” → 双击 ZEISS 图标（任务栏或桌面）→ 等待主窗口打开。
    坐标为占位值，请用 get_norm_coord 在 3840×2160 截图上标定后替换。
    """
    # 1. 显示桌面（最小化所有窗口，便于点到 ZEISS 图标）
    dx, dy = 0.958333, 0.010648  # 占位：任务栏“显示桌面”区域，请按实际标定
    collector_.execute_action(
        action="doubleClick",
        x=dx,
        y=dy,
        step_instruction="在桌面打开软件",
    )
    wait_ui_ready(
        collector_=collector_,
        description="等待桌面稳定",
        use_region=False,
        seconds=10.0,
    )

    # 2. 这里可以按需继续补充打开软件后的一些确认点击（如 YES / OK 等）
    #    当前先不写死，避免与你实际弹框不一致。
    #    如需要，可在此追加若干个 execute_action + wait_ui_ready。


def step2_set_output_directory(collector_: TrajectoryCollector, dir_path: str, scan_idx: int) -> None:
    """
    第二步：设置输出文件夹。

    顺序：
    1. 用鼠标点击 Scout-and-Scan 界面中“输出路径/数据存储路径”的输入框（或带 ... 的一行）；
    2. Ctrl+A 全选、Backspace 清空；
    3. 逐字符输入 dir_path，并回车确认。

    注意：
    - 下面的 (dx, dy) 为占位值，请用截图 + get_norm_coord 工具测出“路径输入框中心”的归一化坐标后替换。
    """
    # 1. 点击输出路径输入框（占位坐标）
    dx, dy = 0.377865, 0.299074  # TODO: 替换为你测量的路径输入框坐标 (x_norm, y_norm)
    collector_.execute_action(
        action="click",
        x=dx,
        y=dy,
        step_instruction="点击输出路径输入框（第二步）",
    )

    # 2. 全选并清空
    collector_.execute_action(
        action="press",
        content='"ctrl" + "a"',
        step_instruction="输出路径全选",
    )

    collector_.execute_action(
        action="press",
        content='"backspace"',
        step_instruction="输出路径清空",
    )


    # 3. 逐字符输入目录路径
    for ch in dir_path:
        collector_.execute_action(
            action="press",
            content=f'"{ch}"',
            step_instruction=f"输入输出路径字符: {ch}",
        )


    collector_.execute_action(
        action="press",
        content='"enter"',
        step_instruction="确认输出路径",
    )
    wait_ui_ready(
        collector_=collector_,
        description="等待输出路径设置生效（第二步）",
        use_region=False,
        seconds=1.0,
    )

    # 4. 在指定位置输入“当前日期-当前次数”
    #    例如：20260319-1
    name_x, name_y = 0.322396, 0.321296  # 你提供的输入框位置（占位坐标）
    collector_.execute_action(
        action="click",
        x=name_x,
        y=name_y,
        step_instruction="点击名称输入框（第二步新增）",
    )


    # 清空当前输入
    collector_.execute_action(
        action="press",
        content='"ctrl" + "a"',
        step_instruction="名称全选",
    )

    collector_.execute_action(
        action="press",
        content='"backspace"',
        step_instruction="名称清空",
    )


    date_str = datetime.datetime.now().strftime("%Y%m%d")
    name_str = f"{date_str}-{scan_idx + 1}"
    for ch in name_str:
        collector_.execute_action(
            action="press",
            content=f'"{ch}"',
            step_instruction=f"输入名称字符: {ch}",
        )
        time_sleep(0.03)

    collector_.execute_action(
        action="press",
        content='"enter"',
        step_instruction="确认名称",
    )
    wait_ui_ready(
        collector_=collector_,
        description="等待名称设置生效（第二步/名称）",
        use_region=False,
        seconds=1.0,
    )


def step3_plus_and_next(collector_: TrajectoryCollector) -> None:
    """
    第三步：点击“+”按钮，然后点击“前进的箭头”。

    坐标为占位值：请用 get_norm_coord 在 3840×2160 截图上标定：
    - “+”按钮中心：x_plus, y_plus
    - “前进/Next”：x_next, y_next
    """
    # 1) 点击 "+"
    x_plus, y_plus = 0.639583, 0.526852  # TODO: 替换为你的 '+' 按钮归一化坐标
    collector_.execute_action(
        action="click",
        x=x_plus,
        y=y_plus,
        step_instruction="第三步：点击 + 按钮",
    )
    wait_ui_ready(
        collector_=collector_,
        description="等待 + 操作完成",
        use_region=False,
        seconds=1.0,
    )

    # 2) 点击 "前进"
    x_next, y_next = 0.924479, 0.888889  # TODO: 替换为你的 '前进/Next' 按钮归一化坐标
    collector_.execute_action(
        action="click",
        x=x_next,
        y=y_next,
        step_instruction="第三步：点击 前进/Next 按钮",
    )
    wait_ui_ready(
        collector_=collector_,
        description="等待进入下一步页面",
        use_region=False,
        seconds=2.0,
    )


def step4_zoom_in_four_times(collector_: TrajectoryCollector) -> None:
    """
    第四步：连着点击 4 次“放大”按钮。

    放大按钮位置：x=0.354427, y=0.635185（归一化坐标，占位已按你的值写入）
    """
    x_zoom, y_zoom = 0.354427, 0.635185
    for k in range(4):
        collector_.execute_action(
            action="click",
            x=x_zoom,
            y=y_zoom,
            step_instruction=f"第四步：放大点击 {k + 1}/4",
        )
        # “连着点击”意味着不要等太久；这里给极短间隔防止丢点击
        wait_ui_ready(
            collector_=collector_,
            description="等待放大操作完成",
            use_region=False,
            seconds=0.1,
        )
    """确保样品足够可见"""
    dx, dy = 0.182552, 0.611574
    collector_.execute_action(
        action="click",
        x=dx,
        y=dy,
        step_instruction="调整倍镜与样品的距离",
    )
    
    wait_ui_ready(
        collector_=collector_,
        description="等待样品足够可见（选中区域不再变化）",
        use_region=True,
        use_sem_region=False,
        region_left=SELECTED_ROI_REGION[0],
        region_top=SELECTED_ROI_REGION[1],
        region_right=SELECTED_ROI_REGION[2],
        region_bottom=SELECTED_ROI_REGION[3],
        seconds=30.0,  # 稳定等待的最长超时（可按需要调整）
        interval=1.0,  # 每隔多久检测一次区域稳定性
        wait_for_stable=True,
    )


def _align_sample_to_red_line(
    collector_: TrajectoryCollector,
    btn_left: tuple[float, float],
    btn_right: tuple[float, float],
    step_name: str,
    max_iterations: int = 20,
    tolerance_px: float = 8.0,
    save_debug_dir: str | None = None,
) -> None:
    """
    通用：判断样品是否与红线重合，若不在则点击对应左右按钮直到对齐。
    step_name: 如 "第五步"、"第七步"，用于日志。
    """
    for it in range(max_iterations):
        screenshot = collector_.get_observation()
        collector_.last_screenshot = screenshot

        debug_path = None
        if save_debug_dir:
            os.makedirs(save_debug_dir, exist_ok=True)
            debug_path = os.path.join(
                save_debug_dir,
                f"{step_name}_align_{datetime.datetime.now().strftime('%H%M%S')}_{it}.png",
            )

        result = check_sample_vs_red_line(
            img=screenshot,
            region=SELECTED_ROI_REGION,
            tolerance_px=tolerance_px,
            save_debug_path=debug_path,
        )

        if result is None:
            logger.warning(f"[{step_name}] 第 {it + 1} 次：未检测到红线或样品，跳过")
            time_sleep(1.0)
            continue

        # 明确输出：往哪边移动、移动多少
        logger.info(f"[{step_name}] 第 {it + 1} 次：{result.move_instruction()}")

        if result.side == "aligned":
            logger.info(f"[{step_name}] 样品已对齐到红色竖线")
            return

        if result.side == "left":
            # 样品在红线左侧，需向右移动
            dx, dy = btn_right
            collector_.execute_action(
                action="click",
                x=dx,
                y=dy,
                step_instruction=f"{step_name}：往【右】移动约 {result.move_amount_px:.0f}px（点击右移按钮）",
            )
        else:
            # 样品在红线右侧，需向左移动
            dx, dy = btn_left
            collector_.execute_action(
                action="click",
                x=dx,
                y=dy,
                step_instruction=f"{step_name}：往【左】移动约 {result.move_amount_px:.0f}px（点击左移按钮）",
            )

        wait_ui_ready(
            collector_=collector_,
            description="等待样品移动完成",
            use_region=False,
            seconds=1.5,
        )

    logger.warning(f"[{step_name}] 达到最大迭代 {max_iterations} 次仍未对齐，继续后续流程")


def step5_align_sample_to_red_line(
    collector_: TrajectoryCollector,
    max_iterations: int = 20,
    tolerance_px: float = 8.0,
    save_debug_dir: str | None = None,
) -> None:
    """第五步：旋转前，判断样品是否与红线重合，若不在则移动直到对齐。"""
    _align_sample_to_red_line(
        collector_=collector_,
        btn_left=STEP5_BTN_MOVE_LEFT,
        btn_right=STEP5_BTN_MOVE_RIGHT,
        step_name="第五步",
        max_iterations=max_iterations,
        tolerance_px=tolerance_px,
        save_debug_dir=save_debug_dir,
    )


def step7_align_sample_after_rotate(
    collector_: TrajectoryCollector,
    max_iterations: int = 20,
    tolerance_px: float = 8.0,
    save_debug_dir: str | None = None,
) -> None:
    """第七步：旋转 90° 后，再次判断样品是否与红线重合，若不在则移动直到对齐（使用旋转后的左右按钮）。"""
    _align_sample_to_red_line(
        collector_=collector_,
        btn_left=STEP7_BTN_MOVE_LEFT,
        btn_right=STEP7_BTN_MOVE_RIGHT,
        step_name="第七步",
        max_iterations=max_iterations,
        tolerance_px=tolerance_px,
        save_debug_dir=save_debug_dir,
    )


def step6_rotate_view_90(collector_: TrajectoryCollector) -> None:
    """
    第六步：点击旋转按钮，将视角旋转 90°。
    """
    dx, dy = 0.1945531, 0.726852
    collector_.execute_action(
        action="click",
        x=dx,
        y=dy,
        step_instruction="第六步：点击旋转按钮，视角旋转 90°",
    )
    wait_ui_ready(
        collector_=collector_,
        description="等待视角旋转完成",
        use_region=False,
        seconds=5.0,
    )


def step8_set_experience_params(collector_: TrajectoryCollector) -> None:
    """
    第八步：设置经验参数。
    依次点击 4 个位置，再在 2 个输入框分别输入 80 和 10。
    """
    # 1–4：依次点击 4 个位置
    clicks = [
        (0.607031, 0.658333),
        (0.598437, 0.68287),
        (0.603125, 0.681944),
        (0.594271, 0.700463),
    ]
    for k, (dx, dy) in enumerate(clicks, 1):
        collector_.execute_action(
            action="click",
            x=dx,
            y=dy,
            step_instruction=f"第八步：点击第 {k} 个位置",
        )
        time_sleep(0.2)

    # 5：在 (0.595313, 0.706944) 输入 80
    def _input_at(x: float, y: float, value: str, desc: str) -> None:
        collector_.execute_action(action="click", x=x, y=y, step_instruction=f"第八步：点击 {desc} 输入框")
        time_sleep(0.15)
        collector_.execute_action(action="press", content='"ctrl" + "a"', step_instruction=f"{desc} 全选")
        time_sleep(0.05)
        collector_.execute_action(action="press", content='"backspace"', step_instruction=f"{desc} 清空")
        time_sleep(0.05)
        for ch in value:
            collector_.execute_action(action="press", content=f'"{ch}"', step_instruction=f"{desc} 输入 {ch}")
            time_sleep(0.05)
        collector_.execute_action(action="press", content='"enter"', step_instruction=f"{desc} 确认")
        time_sleep(0.15)

    _input_at(0.595313, 0.706944, "80", "参数1")
    _input_at(0.586458, 0.733796, "10", "参数2")

    wait_ui_ready(
        collector_=collector_,
        description="等待经验参数设置生效",
        use_region=False,
        seconds=1.0,
    )
    dx, dy = 0.604948, 0.772222#0.604948, "y_norm": 0.772222
    collector_.execute_action(
            action="click",
            x=dx,
            y=dy,
            step_instruction="点击应用",
        )

    # 等待整个屏幕发生变化后再进行下一步（界面响应完成）
    wait_ui_ready(
        collector_=collector_,
        description="等待点击应用界面响应完成",
        use_region=True,
        use_sem_region=False,
        region_left=0.922917,
        region_top=0.880093,
        region_right=0.947398,
        region_bottom=0.902315,
        seconds=60.0,
        interval=0.5,
        wait_for_stable=False,  # 区域变化则结束等待
    )
    dx, dy = 0.936198, 0.890278
    collector_.execute_action(
            action="click",
            x=dx,
            y=dy,
            step_instruction="点击进入下一个界面",
        )


def _wait_for_user_click_on_image(screenshot, prompt: str = "请点击样品几何中心位置") -> tuple[float, float] | None:
    """显示截图，等待用户点击，返回归一化坐标 (x_norm, y_norm)。"""
    import cv2
    import numpy as np
    img_arr = np.array(screenshot)
    img_cv = cv2.cvtColor(img_arr, cv2.COLOR_RGB2BGR)
    h, w = img_cv.shape[:2]
    result = [None]

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            result[0] = (x / w, y / h)
            logger.info(f"[第九步] 人工点击记录: 像素=({x},{y}), 归一化=({x/w:.6f},{y/h:.6f})")

    cv2.namedWindow(prompt, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(prompt, on_mouse)
    cv2.imshow(prompt, img_cv)
    while result[0] is None:
        if cv2.waitKey(50) & 0xFF == 27:
            break
    cv2.destroyAllWindows()
    return result[0]


def step9_click_then_double_click_sample_center(collector_: TrajectoryCollector) -> None:
    """
    第九步：依次点击 3 个位置 → 等待屏幕稳定 → 连续两次自动双击样品几何中心
    → 由人判断是否可行；若不可行，由人点击正确位置，程序记录并执行双击。
    """
    for k, (dx, dy) in enumerate([(0.320052, 0.727778), (0.466667, 0.8125), (0.400521, 0.26713)], 1):
        collector_.execute_action(action="click", x=dx, y=dy, step_instruction=f"第九步：点击第{k}个位置")
        time_sleep(0.2)
    wait_ui_ready(
        collector_=collector_,
        description="第九步：等待屏幕稳定",
        use_region=True,
        use_sem_region=False,
        region_left=STEP9_SAMPLE_CROP_REGION[0],
        region_top=STEP9_SAMPLE_CROP_REGION[1],
        region_right=STEP9_SAMPLE_CROP_REGION[2],
        region_bottom=STEP9_SAMPLE_CROP_REGION[3],
        seconds=30.0,
        interval=1.0,
        wait_for_stable=True,
    )

    def _do_double_click(nx: float, ny: float, desc: str) -> None:
        collector_.execute_action(action="doubleClick", x=nx, y=ny, step_instruction=desc)
        wait_ui_ready(collector_=collector_, description="等待双击完成", use_region=False, seconds=2.0)

    # 第一次自动双击
    screenshot = collector_.get_observation()
    collector_.last_screenshot = screenshot
    sample_x, sample_y, _, _ = select_sample_from_sem(
        screenshot=screenshot,
        crop_region=STEP9_SAMPLE_CROP_REGION,
        threshold_value=0.5,
        min_contour_area=50,
        top_n=1,
        output_dir=os.path.join(CURR_DIR, "output", "step9_sample"),
    )
    if sample_x is not None and sample_y is not None:
        _do_double_click(sample_x, sample_y, "第九步：第1次双击样品几何中心")
    else:
        logger.warning("[第九步] 第1次未检测到样品几何中心，跳过")

    # 第二次自动双击（重新检测）
    time_sleep(1.0)
    screenshot = collector_.get_observation()
    collector_.last_screenshot = screenshot
    sample_x, sample_y, _, _ = select_sample_from_sem(
        screenshot=screenshot,
        crop_region=STEP9_SAMPLE_CROP_REGION,
        threshold_value=0.5,
        min_contour_area=50,
        top_n=1,
        output_dir=os.path.join(CURR_DIR, "output", "step9_sample"),
    )
    if sample_x is not None and sample_y is not None:
        _do_double_click(sample_x, sample_y, "第九步：第2次双击样品几何中心")
    else:
        logger.warning("[第九步] 第2次未检测到样品几何中心，跳过")

    # 由人判断是否可行
    resp = pyautogui.confirm(
        text="自动选择的样品几何中心是否可行？",
        title="第九步：人工确认",
        buttons=["可行，继续", "不可行，需手动点击"],
    )
    if resp == "可行，继续":
        logger.info("[第九步] 用户确认自动选择可行，继续")
        return

    # 不可行：由人点击，程序记录位置并执行双击
    pyautogui.alert(
        text="请在弹出的图像窗口中点击样品几何中心位置，点击后窗口将关闭。",
        title="第九步：手动选择",
        button="确定",
    )
    screenshot = collector_.get_observation()
    collector_.last_screenshot = screenshot
    clicked = _wait_for_user_click_on_image(screenshot, "第九步：请点击样品几何中心")
    if clicked is not None:
        cx, cy = clicked
        logger.info(f"[第九步] 人工记录位置: x_norm={cx:.6f}, y_norm={cy:.6f}")
        # 保存到文件供后续参考
        record_path = os.path.join(CURR_DIR, "output", "step9_manual_click_record.txt")
        os.makedirs(os.path.dirname(record_path), exist_ok=True)
        with open(record_path, "a", encoding="utf-8") as f:
            f.write(f"{datetime.datetime.now().isoformat()} x_norm={cx:.6f} y_norm={cy:.6f}\n")
        _do_double_click(cx, cy, "第九步：按人工点击位置双击")
    else:
        logger.warning("[第九步] 用户未点击或取消，跳过手动双击")


def step10_input_90_and_center_sample(collector_: TrajectoryCollector, center_tolerance: float = 0.05) -> None:
    """
    第十步：点击输入框位置 → 输入 90 → 判断 STEP9 截图区域内样品是否处于中心；
    若不在中心，则点击调整按钮 3 次。
    """
    # 1. 点击输入框并输入 90
    collector_.execute_action(
        action="click",
        x=0.529427,
        y=0.768981,
        step_instruction="第十步：点击输入框",
    )
    time_sleep(0.15)
    collector_.execute_action(action="press", content='"ctrl" + "a"', step_instruction="第十步：全选")
    time_sleep(0.05)
    collector_.execute_action(action="press", content='"backspace"', step_instruction="第十步：清空")
    time_sleep(0.05)
    for ch in "90":
        collector_.execute_action(action="press", content=f'"{ch}"', step_instruction="第十步：输入90")
        time_sleep(0.05)
    collector_.execute_action(action="press", content='"enter"', step_instruction="第十步：确认")
    wait_ui_ready(collector_=collector_, description="等待输入生效", use_region=False, seconds=1.5)

    # 2. 判断 STEP9 截图区域内样品是否处于中心
    screenshot = collector_.get_observation()
    collector_.last_screenshot = screenshot
    sample_x, sample_y, _, _ = select_sample_from_sem(
        screenshot=screenshot,
        crop_region=STEP9_SAMPLE_CROP_REGION,
        threshold_value=0.5,
        min_contour_area=50,
        top_n=1,
        output_dir=os.path.join(CURR_DIR, "output", "step10_center_check"),
    )

    region_cx = (STEP9_SAMPLE_CROP_REGION[0] + STEP9_SAMPLE_CROP_REGION[2]) / 2
    region_cy = (STEP9_SAMPLE_CROP_REGION[1] + STEP9_SAMPLE_CROP_REGION[3]) / 2

    if sample_x is not None and sample_y is not None:
        dx = abs(sample_x - region_cx)
        dy = abs(sample_y - region_cy)
        is_centered = dx <= center_tolerance and dy <= center_tolerance
        logger.info(f"[第十步] 样品中心=({sample_x:.4f},{sample_y:.4f}), 区域中心=({region_cx:.4f},{region_cy:.4f}), 居中={is_centered}")
    else:
        is_centered = False
        logger.warning("[第十步] 未检测到样品，视为未居中")

    if not is_centered:
        for k in range(3):
            collector_.execute_action(
                action="click",
                x=0.539844,
                y=0.77037,
                step_instruction=f"第十步：点击调整按钮 {k+1}/3",
            )
            time_sleep(0.3)
        wait_ui_ready(collector_=collector_, description="等待调整完成", use_region=False, seconds=2.0)


def step11_confirm_and_set_1(collector_: TrajectoryCollector) -> None:
    """
    第十一步：在 (0.589063, 0.771296) 按下回车；在 (0.597917, 0.727315) 修改成 1。
    """
    # 1. 点击 (0.589063, 0.771296) 并按下回车
    collector_.execute_action(
        action="click",
        x=0.589063,
        y=0.771296,
        step_instruction="第十一步：点击输入框并回车",
    )
    time_sleep(0.15)
    collector_.execute_action(action="press", content='"enter"', step_instruction="第十一步：回车确认")
    time_sleep(0.3)

    # 2. 在 (0.597917, 0.727315) 修改成 1
    collector_.execute_action(
        action="click",
        x=0.597917,
        y=0.727315,
        step_instruction="第十一步：点击输入框",
    )
    time_sleep(0.15)
    collector_.execute_action(action="press", content='"ctrl" + "a"', step_instruction="第十一步：全选")
    time_sleep(0.05)
    collector_.execute_action(action="press", content='"backspace"', step_instruction="第十一步：清空")
    time_sleep(0.05)
    collector_.execute_action(action="press", content='"1"', step_instruction="第十一步：输入1")
    time_sleep(0.05)
    collector_.execute_action(action="press", content='"enter"', step_instruction="第十一步：回车确认")
    wait_ui_ready(collector_=collector_, description="等待修改生效", use_region=False, seconds=1.0)


def _region_clarity_score(screenshot, region: tuple[float, float, float, float]) -> float:
    """
    计算截图区域内图像的清晰度（拉普拉斯方差，越高越清晰）。
    用于第十四步判断第九步选区是否足够清晰。
    """
    import cv2
    import numpy as np
    img = np.array(screenshot)
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    else:
        gray = img
    h, w = gray.shape[:2]
    left, top, right, bottom = region
    x1, y1 = int(left * w), int(top * h)
    x2, y2 = int(right * w), int(bottom * h)
    roi = gray[y1:y2, x1:x2]
    if roi.size == 0:
        return 0.0
    laplacian_var = cv2.Laplacian(roi, cv2.CV_64F).var()
    return float(laplacian_var)


def _sample_area_ratio_in_region(screenshot, region: tuple[float, float, float, float], dark_threshold: int = 100) -> float:
    """计算截图区域内样品（深色区域）占总区域的比例，返回 0~1。"""
    import cv2
    import numpy as np
    img = np.array(screenshot)
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    else:
        gray = img
    h, w = gray.shape[:2]
    left, top, right, bottom = region
    x1, y1 = int(left * w), int(top * h)
    x2, y2 = int(right * w), int(bottom * h)
    roi = gray[y1:y2, x1:x2]
    total = roi.size
    if total == 0:
        return 0.0
    dark = np.sum(roi < dark_threshold)
    return float(dark) / total


def step12_adjust_until_sample_25pct(
    collector_: TrajectoryCollector,
    target_ratio: float = 0.25,
    max_iterations: int = 30,
    dark_threshold: int = 100,
) -> None:
    """
    第十二步：反复点击调节按钮 (0.59974, 0.749074)，直到第九步截图区域内样品占总区域的 25%。
    """
    btn_x, btn_y = 0.59974, 0.749074
    for it in range(max_iterations):
        screenshot = collector_.get_observation()
        collector_.last_screenshot = screenshot
        ratio = _sample_area_ratio_in_region(screenshot, STEP9_SAMPLE_CROP_REGION, dark_threshold)
        logger.info(f"[第十二步] 第 {it + 1} 次：样品占比={ratio*100:.1f}%，目标={target_ratio*100:.0f}%")
        if ratio >= target_ratio:
            logger.info(f"[第十二步] 样品占比已达 {ratio*100:.1f}%，完成")
            return
        collector_.execute_action(
            action="click",
            x=btn_x,
            y=btn_y,
            step_instruction=f"第十二步：点击调节按钮 {it+1}",
        )
        time_sleep(0.5)
        wait_ui_ready(collector_=collector_, description="等待调节生效", use_region=False, seconds=1.0)
    logger.warning(f"[第十二步] 达到最大迭代 {max_iterations} 次，当前占比未达目标")


def step13_click_sequence(collector_: TrajectoryCollector) -> None:
    """
    第十三步：按顺序点击 5 个归一化坐标。

    坐标列表（x_norm, y_norm）：
    1. (0.27526, 0.686111)
    2. (0.331771, 0.710185)
    3. (0.319531, 0.746296)
    4. (0.319531, 0.746296)
    5. (0.460417, 0.803704)
    """
    positions = [
        (0.27526, 0.686111),
        (0.331771, 0.710185),
        (0.319531, 0.746296),
        (0.319531, 0.746296),
        (0.460417, 0.803704),
    ]
    for i, (x_norm, y_norm) in enumerate(positions, start=1):
        collector_.execute_action(
            action="click",
            x=x_norm,
            y=y_norm,
            step_instruction=f"第十三步：点击第 {i}/5 个位置 ({x_norm:.6f}, {y_norm:.6f})",
        )
        time_sleep(0.5)
    wait_ui_ready(
        collector_=collector_,
        description="等待第十三步点击序列完成",
        use_region=False,
        seconds=1.0,
    )


def step14_input_100_and_adjust_until_clear(
    collector_: TrajectoryCollector,
    min_clarity: float = 150.0,
    max_iterations: int = 20,
) -> None:
    """
    第十四步：在 (0.639583, 0.772222) 输入 100 → 点击 (0.648698, 0.769907)
    → 判断第九步选区是否足够清晰；若足够清晰则停止，否则继续循环。

    清晰度由拉普拉斯方差衡量，min_clarity 越大要求越清晰（可调）。
    """
    input_x, input_y = 0.639583, 0.772222
    click_x, click_y = 0.648698, 0.769907

    for it in range(max_iterations):
        # 1. 点击输入框并输入 100
        collector_.execute_action(
            action="click",
            x=input_x,
            y=input_y,
            step_instruction=f"第十四步：点击输入框 ({it+1})",
        )
        time_sleep(0.15)
        collector_.execute_action(action="press", content='"ctrl" + "a"', step_instruction="第十四步：全选")
        time_sleep(0.05)
        collector_.execute_action(action="press", content='"backspace"', step_instruction="第十四步：清空")
        time_sleep(0.05)
        for ch in "100":
            collector_.execute_action(action="press", content=f'"{ch}"', step_instruction=f"第十四步：输入 {ch}")
            time_sleep(0.05)
        collector_.execute_action(action="press", content='"enter"', step_instruction="第十四步：确认")
        time_sleep(0.15)

        # 2. 点击 (0.648698, 0.769907)
        collector_.execute_action(
            action="click",
            x=click_x,
            y=click_y,
            step_instruction=f"第十四步：点击确认按钮 ({it+1})",
        )
        wait_ui_ready(
            collector_=collector_,
            description="等待第十四步操作生效",
            use_region=False,
            seconds=2.0,
        )

        # 3. 判断第九步选区是否足够清晰
        screenshot = collector_.get_observation()
        collector_.last_screenshot = screenshot
        clarity = _region_clarity_score(screenshot, STEP9_SAMPLE_CROP_REGION)
        logger.info(f"[第十四步] 第 {it + 1} 次：清晰度={clarity:.1f}，阈值={min_clarity}")

        if clarity >= min_clarity:
            logger.info(f"[第十四步] 第九步选区已足够清晰，完成")
            return

    logger.warning(f"[第十四步] 达到最大迭代 {max_iterations} 次，清晰度未达目标")


def step15_click_sequence(
    collector_: TrajectoryCollector,
    input_at_last: str | None = None,
) -> None:
    """
    第十五步：依次点击 36 个归一化坐标。
    第 21 个坐标 (0.31224, 0.659259) 为输入框：若 input_at_last 非空，则点击后输入该内容；否则仅点击。
    """
    positions = [
        (0.397135, 0.268519),
        (0.151302, 0.615741),
        (0.150781, 0.616667),
        (0.476302, 0.708796),
        (0.485156, 0.769907),
        (0.490625, 0.802778),
        (0.402604, 0.306944),
        (0.400521, 0.34537),
        (0.177604, 0.621759),
        (0.309115, 0.758333),
        (0.401823, 0.313889),
        (0.401823, 0.313889),
        (0.47526, 0.733796),
        (0.447396, 0.737037),
        (0.489063, 0.812963),
        (0.510156, 0.547222),
        (0.40651, 0.305093),
        (0.599219, 0.789352),
        (0.599219, 0.789352),
        (0.392708, 0.664352),
        (0.31224, 0.659259),
        (0.398177, 0.663426),
        (0.933594, 0.886574),
        (0.473958, 0.350926),
        (0.469531, 0.367593),
        (0.473177, 0.37963),
        (0.466927, 0.506481),
        (0.507031, 0.375926),
        (0.589844, 0.38379),
        (0.940365, 0.884722),
        (0.142708, 0.35),
        (0.126562, 0.985648),
        (0.91849, 0.875),
        (0.947396, 0.011574),
        (0.16276, 0.984259),
        (0.593229, 0.756019),
    ]
    n_total = len(positions)
    INPUT_POSITION = 21  # 第 21 个坐标为输入框
    for i, (x_norm, y_norm) in enumerate(positions, start=1):
        is_input_pos = i == INPUT_POSITION
        collector_.execute_action(
            action="click",
            x=x_norm,
            y=y_norm,
            step_instruction=f"第十五步：点击第 {i}/{n_total} 个位置 ({x_norm:.6f}, {y_norm:.6f})",
        )
        time_sleep(0.5)
        if is_input_pos and input_at_last:
            # 第 21 个位置为输入框，输入用户指定内容
            collector_.execute_action(action="press", content='"ctrl" + "a"', step_instruction="第十五步：全选")
            time_sleep(0.05)
            collector_.execute_action(action="press", content='"backspace"', step_instruction="第十五步：清空")
            time_sleep(0.05)
            for ch in input_at_last:
                collector_.execute_action(action="press", content=f'"{ch}"', step_instruction=f"第十五步：输入 {ch}")
                time_sleep(0.05)
            collector_.execute_action(action="press", content='"enter"', step_instruction="第十五步：确认输入")
            time_sleep(0.15)
    wait_ui_ready(
        collector_=collector_,
        description="等待第十五步点击完成",
        use_region=False,
        seconds=1.0,
    )


def set_powder_scan_parameters(
    collector_: TrajectoryCollector,
    objective_name: str,
    voxel_size_um: float,
    tube_voltage_kV: float,
    power_W: float,
    exposure_s: float,
    projections: int,
    binning: int,
) -> None:
    """
    在 Scout-and-Scan 的 Scan Setup 区域设置扫描参数。

    所有点击坐标为示意，需要根据 PDF 快速参考和实际软件界面进行标定。
    """
    screenshot_ = collector_.get_observation()
    collector_.last_screenshot = screenshot_

    # 1. 选择 Objective
    # 下拉框大致在左侧上方（占位）
    dx, dy = 0.18, 0.20
    collector_.execute_action(
        action="click",
        x=dx,
        y=dy,
        step_instruction="展开 Objective 下拉框",
    )
    wait_ui_ready(
        collector_=collector_,
        description="等待 Objective 下拉框展开",
        use_region=False,
        seconds=0.5,
    )
    # 这里简单地直接输入文字并回车（前提是焦点在 combo 的输入框）
    for ch in objective_name:
        collector_.execute_action(
            action="press",
            content=f'"{ch}"',
            step_instruction="输入 objective 名称",
        )
        time_sleep(0.05)
    collector_.execute_action(
        action="press",
        content='"enter"',
        step_instruction="确认 Objective 选择",
    )
    wait_ui_ready(
        collector_=collector_,
        description="等待 Objective 应用完成",
        use_region=False,
        seconds=1.0,
    )

    # 后续参数（体素大小、电压、功率、曝光、投影数、binning）都采用“点击输入框 -> 全选删除 -> 输入数字”的模式
    def _input_number_at_ratio(x_ratio: float, y_ratio: float, value: str, desc: str) -> None:
        collector_.execute_action(
            action="click",
            x=x_ratio,
            y=y_ratio,
            step_instruction=f"点击 {desc} 输入框",
        )
        time_sleep(0.1)
        collector_.execute_action(
            action="press",
            content='"ctrl" + "a"',
            step_instruction=f"{desc} 全选",
        )
        time_sleep(0.05)
        collector_.execute_action(
            action="press",
            content='"backspace"',
            step_instruction=f"{desc} 清空",
        )
        time_sleep(0.05)
        for ch in value:
            collector_.execute_action(
                action="press",
                content=f'"{ch}"',
                step_instruction=f"{desc} 输入 {ch}",
            )
            time_sleep(0.05)
        collector_.execute_action(
            action="press",
            content='"enter"',
            step_instruction=f"{desc} 确认",
        )
        wait_ui_ready(
            collector_=collector_,
            description=f"等待 {desc} 更新生效",
            use_region=False,
            seconds=0.8,
        )

    # 以下坐标均为占位，需要结合 PDF 和实际 UI 微调
    _input_number_at_ratio(0.30, 0.30, f"{voxel_size_um}", "Voxel size (um)")
    _input_number_at_ratio(0.30, 0.35, f"{tube_voltage_kV}", "Tube voltage (kV)")
    _input_number_at_ratio(0.30, 0.40, f"{power_W}", "Power (W)")
    _input_number_at_ratio(0.30, 0.45, f"{exposure_s}", "Exposure (s)")
    _input_number_at_ratio(0.30, 0.50, f"{projections}", "Projections")
    _input_number_at_ratio(0.30, 0.55, f"{binning}", "Binning")


def start_scan_and_wait(collector_: TrajectoryCollector, scan_name: str) -> None:
    """
    点击 Start Scan 按钮并等待扫描结束。
    """
    # 假设 Start Scan 按钮位于右下区域（占位）
    dx, dy = 0.90, 0.90
    collector_.execute_action(
        action="click",
        x=dx,
        y=dy,
        step_instruction=f"开始扫描: {scan_name}",
    )
    # 对于完整 CT 扫描，时间较长，这里先用固定时间+区域稳定检测
    wait_ui_ready(
        collector_=collector_,
        description=f"等待扫描完成: {scan_name}",
        use_region=True,
        seconds=600.0,  # 占位：10 分钟，可根据具体扫描时间调整
        interval=5.0,
        wait_for_stable=True,
    )


def run_single_powder_scan(
    collector_: TrajectoryCollector,
    idx: int,
    objective_name: str,
    voxel_size_um: float,
    tube_voltage_kV: float,
    power_W: float,
    exposure_s: float,
    projections: int,
    binning: int,
) -> None:
    """
    执行一次完整的粉末样品扫描流程（不包含搬运样品，仅在软件内部设参+执行）。
    """
    scan_name = f"powder_scan_{idx + 1}"
    logger.info("=" * 40)
    logger.info(f"开始第 {idx + 1} 次扫描: {scan_name}")
    logger.info("=" * 40)

    # 根据需要，你可以在这里增加：
    # - 视场/ROI 调整
    # - 预览采集 (Scout)
    # - 自动居中 / 调焦等

    set_powder_scan_parameters(
        collector_=collector_,
        objective_name=objective_name,
        voxel_size_um=voxel_size_um,
        tube_voltage_kV=tube_voltage_kV,
        power_W=power_W,
        exposure_s=exposure_s,
        projections=projections,
        binning=binning,
    )
    start_scan_and_wait(collector_=collector_, scan_name=scan_name)


# ==================== Main ====================

if __name__ == "__main__":
    # 初始连接桌面：单显示屏只用 Main_Screen
    initial_desktop = "Main_Screen"

    ROOT_DIR = "./save_zeiss_powder"
    OUTPUT_DIR = r"E:\\ZEISS_POWDER_OUTPUT"  # 第二步：默认输出路径，可按需修改
    APPLICATION = "zeiss_xradia_versa"
    QUERY = "powder_ct_auto_scan"
    USERNAME = "auto_user_zeiss"

    scan_count = 1  # 默认扫描次数，可按需修改
    need_open_software = False  # 如果软件尚未打开，可改为 True

    # ========= 典型粉末扫描参数（来自官方 QuickRef 指南的推荐思路） =========
    # - 加粗参考点：
    #   * 步骤 6：Objective=0.4X，Voltage=80kV(薄/低密度) 或 140kV(厚/高密度)，Exposure=1s，Bin=2，Filter=Air，Power=最大允许功率
    #   * 步骤 18：调整曝光时间使 counts > 5000
    #   * 步骤 19：全视场扫描常用 1601（FPX:2401, frames=5），内部断层可用 >2001（FPX:3501）
    #
    # 下方给出一套“中等吸收粉末样品”的默认参数，你可以按样品情况修改：
    OBJECTIVE_NAME = "0.4X"        # 参见 Table 3：0.4X 适合 6–50 mm 尺寸样品
    VOXEL_SIZE_UM = 6.0            # 体素大小 (um)，介于 3–30 um 范围内的一个较常用值（Bin2 条件下）
    TUBE_VOLTAGE_KV = 80.0         # 起始管电压 (kV)，薄/低密度样品优先使用 80 kV
    POWER_W = 7.0                  # 功率 (W)，建议设为当前 kV 下系统允许的最大功率附近
    EXPOSURE_S = 1.0               # 曝光时间 (s)，初始值 1s，后续可根据 counts>5000 要求手动调整
    PROJECTIONS = 1601             # 投影张数：全视场典型值 1601（内部断层可改为 2001/2401/3501）
    BINNING = 2                    # Binning 因子，指南中推荐在粉末扫描中使用 Bin=2

    # 第十五步：最后一个坐标处的输入内容，由用户决定（留空则仅点击不输入）
    STEP15_INPUT_AT_LAST = ""      # 例如 "1"、"100"、"sample1" 等，按需修改

    collector = create_collector(
        root_dir=ROOT_DIR,
        server_path=DESKTOPS[initial_desktop],
        application=APPLICATION,
        query=QUERY,
        username=USERNAME,
    )

    logger.info("=" * 50)
    logger.info("Start Acquisition: ZEISS Xradia Versa on powder sample")
    logger.info("=" * 50 + "\n")

    try:
        screenshot = collector.get_observation()
        collector.last_screenshot = screenshot
        # 根据当前桌面分辨率更新主成像区域（与 su8600 保持一致）
        SEM_IMAGE_REGION = (
            5 / screenshot.width,
            134 / screenshot.height,
            1280 / screenshot.width,
            980 / screenshot.height,
        )

        if need_open_software:
            # 第一步：打开 ZEISS 软件（显示桌面 → 双击图标 → 等待主窗口）
            step1_first_operation(collector_=collector)
        else:
            pyautogui.alert(
                text=(
                    "1、ZEISS Xradia Versa 软件已打开，当前在 Scout-and-Scan 主界面\n"
                    "2、粉末样品已安装并抽真空完成\n"
                    "3、样品高度 / 旋转中心已大致校准\n"
                    "4、X 射线管电流 / 电压范围已在安全范围内\n"
                    "5、当前用户具有保存数据的权限，目标保存路径已可用\n"
                    "6、运行过程中按 ESC 可以触发停止信号"
                ),
                title="运行前请确认如下条件已经满足",
                button="已满足可继续运行",
            )

        for i in range(scan_count):
            # 第二步（每次扫描前）：设置输出路径 + 输入“当前日期-当前次数”
            step2_set_output_directory(collector_=collector, dir_path=OUTPUT_DIR, scan_idx=i)

            # 第三步：点击 + 然后前进（进入加载/Load 步骤）
            step3_plus_and_next(collector_=collector)

            # 第四步：放大按钮连点 4 次
            step4_zoom_in_four_times(collector_=collector)

            # 第五步：判断样品是否在红色竖线上，若不在则移动直到对齐
            step5_align_sample_to_red_line(
                collector_=collector,
                max_iterations=20,
                tolerance_px=8.0,
                save_debug_dir=os.path.join(CURR_DIR, "output", "step5_align_debug"),
            )

            # 第六步：点击旋转按钮，视角旋转 90°
            step6_rotate_view_90(collector_=collector)

            # 第七步：旋转后再次判断样品是否与红线重合，若不在则移动直到对齐
            step7_align_sample_after_rotate(
                collector_=collector,
                max_iterations=20,
                tolerance_px=8.0,
                save_debug_dir=os.path.join(CURR_DIR, "output", "step7_align_debug"),
            )

            # 第八步：设置经验参数（4 次点击 + 输入 80 和 10）
            step8_set_experience_params(collector_=collector)

            # 第九步：点击 3 个位置 → 等待屏幕稳定 → 双击选中区域内样品的几何中心
            step9_click_then_double_click_sample_center(collector_=collector)

            # 第十步：点击输入 90 → 判断样品是否居中，若否则点击调整按钮 3 次
            step10_input_90_and_center_sample(collector_=collector)

            # 第十一步：在 (0.589063, 0.771296) 回车；在 (0.597917, 0.727315) 修改成 1
            step11_confirm_and_set_1(collector_=collector)

            # 第十二步：反复点击调节按钮，直到样品占 STEP9 区域 25%
            step12_adjust_until_sample_25pct(collector_=collector)

            # 第十三步：按顺序点击 5 个归一化坐标
            step13_click_sequence(collector_=collector)

            # 第十四步：输入 100 → 点击确认 → 判断第九步选区是否清晰，不够则继续
            step14_input_100_and_adjust_until_clear(
                collector_=collector,
                min_clarity=150.0,
                max_iterations=20,
            )

            # 第十五步：依次点击 36 个位置，第 21 个位置输入 STEP15_INPUT_AT_LAST
            step15_click_sequence(
                collector_=collector,
                input_at_last=STEP15_INPUT_AT_LAST or None,
            )

            run_single_powder_scan(
                collector_=collector,
                idx=i,
                objective_name=OBJECTIVE_NAME,
                voxel_size_um=VOXEL_SIZE_UM,
                tube_voltage_kV=TUBE_VOLTAGE_KV,
                power_W=POWER_W,
                exposure_s=EXPOSURE_S,
                projections=PROJECTIONS,
                binning=BINNING,
            )

    except KeyboardInterrupt as e:
        logger.info(f"\nScript terminated by ESC key: {e}")
    except Exception as e:
        logger.info(f"❌ ZEISS 脚本运行过程中出错: {e}")
        traceback.print_exc()
        pyautogui.alert(
            text=f"出错原因: {e}\n详情请查看日志",
            title="Fail",
            button="Confirm",
        )
    finally:
        collector.end_collect()

        logger.info("\n" + "=" * 50)
        logger.info("ZEISS 轨迹采集完成！")
        logger.info("说明：该轨迹包含 ZEISS Xradia Versa 粉末样品自动扫描流程的关键步骤。")
        logger.info(f"数据保存路径: {collector.trajectory_dir}")
        logger.info("=" * 50)
