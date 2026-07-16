"""
SU8600 automated trajectory acquisition script for powder sample
"""

import os
import time
import datetime
import math
import traceback

import pyautogui

from cv_utils.focus_utils import find_best_focus_with_drag
from trajectory_collector import create_collector, TrajectoryCollector
from cv_utils.coordinate_utils import generate_random_point_in_circle, generate_random_point_in_rectangle
from cv_utils.img_utils import select_sample_from_sem, wait_until_ui_ready, wait_until_region_changed
from cv_utils.region_change_utils import detect_region_change
from cv_utils.imagej_utils import run_grain_size_analysis_for_500x_images
from constants import SCROLL_UNIT

import logging
from logging.handlers import RotatingFileHandler
# Create logs directory if it doesn't exist
os.makedirs('logs', exist_ok=True)
# Configure logging
log_format_8600power = logging.Formatter('%(asctime)s - %(levelname)s - [%(filename)s:%(lineno)d]: %(message)s')
# File handler with rotation
file_handler = RotatingFileHandler(
    'logs/su8600powder.log',
    maxBytes=10*1024*1024,  # 10MB
    backupCount=5
)
file_handler.setFormatter(log_format_8600power)
# Console handler
console_handler = logging.StreamHandler()
console_handler.setFormatter(log_format_8600power)
# Setup root logger
logger = logging.getLogger()
logger.setLevel(logging.INFO)
logger.addHandler(file_handler)
logger.addHandler(console_handler)

# ==================== Desktop configuration ====================
# Format: "alias": "http://IP:PORT"
DESKTOPS = {
    # The physical machine is the same, but the ports are different, corresponding to different screens.
    "All_Screen": "http://127.0.0.1:8001",   # corresponding to Monitor -1
    "Main_Screen": "http://127.0.0.1:8002",   # corresponding to Monitor 0
    "Extended_Screen": "http://127.0.0.1:8003", # corresponding to Monitor 1
}

CURR_DIR = os.path.dirname(os.path.abspath(__file__))

# SEM main image
SEM_IMAGE_REGION=(5/3840, 134/1080, 1280/3840, 980/1080),

def time_sleep(seconds):
    step_by_step = False
    if step_by_step:
        pyautogui.confirm(text='Step by step',title='Debug',buttons=['ok'])
        time.sleep(1)
    else:
        time.sleep(seconds)


def wait_ui_ready(collector_: TrajectoryCollector,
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
                  wait_for_stable: bool = False):
    """
    Wait until UI is ready. Two modes:

    1) use_region=True (default):
       - wait_for_stable=False（默认）: 区域相同则继续等待，区域不同（变化）则结束。用于等界面响应、切换完成等。
       - wait_for_stable=True: 区域不同则继续等待，区域稳定（相同）则结束。用于等拍摄完成等。
       Region 与超时同上。

    2) use_region=False: 固定时长等待，seconds 为总时长。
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
            # 区域不同继续等待，区域稳定（相同）才结束
            wait_until_ui_ready(
                collector=collector_,
                check_region=check_region,
                check_interval=interval,
                max_wait=timeout,
                step_instruction=description,
            )
        else:
            # 区域相同继续等待，区域变化才结束
            wait_until_region_changed(
                collector=collector_,
                check_region=check_region,
                check_interval=interval,
                max_wait=timeout,
                step_instruction=description,
            )
        return

    # Mode 2: time-based wait; seconds required
    # 在时间等待模式下，结束后对选定区域做一次前后帧对比，判断是否发生变化
    if seconds is None or seconds <= 0:
        seconds = 0.5
    # 记录等待前一帧，用于后续区域变化判定
    prev_screenshot = getattr(collector_, "last_screenshot", None)
    if seconds <= 0.5:
        time_sleep(seconds)
        # 短暂等待后也刷新一次截图，并做一次快速判定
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
        # 刷新最后一帧截图
        curr_screenshot = collector_.get_observation()
        collector_.last_screenshot = curr_screenshot

    # 如果存在前一帧，则使用区域变化检测工具判定指定区域是否发生变化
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

def open_su8600(collector_: TrajectoryCollector, wait_open=True):
    # minimized window
    dx, dy = 0.466667, 0.008333
    collector_.execute_action(
        action="click",
        x=dx,
        y=dy,
        step_instruction="minimized window"
    )
    wait_ui_ready(
        collector_=collector_,
        description="Wait SU8600 main window minimized and stable",
        use_region=False,
        seconds=1.0,
    )

    if wait_open:
        # open SU8600
        dx, dy = 0.014323, 0.655556
        collector_.execute_action(
            action="doubleClick",
            x=dx,
            y=dy,
            step_instruction="Open SU8600"
        )
        # Use UI stability instead of fixed 10s sleep to detect when software has opened
        wait_ui_ready(
            collector_=collector_,
            description="Wait SU8600 main window fully opened",
            use_region=False,
            seconds=10.0,
        )

        # start SU8600
        dx, dy = 0.313281, 0.564815
        collector_.execute_action(
            action="click",
            x=dx,
            y=dy,
            step_instruction="Start"
        )
        # Use UI stability instead of fixed 90s sleep to detect when Start is done
        wait_ui_ready(
            collector_=collector_,
            description="Wait SU8600 Start finished and UI stable",
            use_region=False,
            seconds=90.0,
        )

def stage(collector_: TrajectoryCollector):
    # go to stage
    dx, dy = 0.43724, 0.098148
    collector_.execute_action(
        action="click",
        x=dx,
        y=dy,
        step_instruction="go to stage"
    )
    wait_ui_ready(
        collector_=collector_,
        description="Wait for switching to stage panel to finish",
        use_region=False,
        seconds=1.0,
    )

    # Exchange specimen
    dx, dy = 0.460677, 0.073148
    collector_.execute_action(
        action="click",
        x=dx,
        y=dy,
        step_instruction="Exchange specimen"
    )
    wait_ui_ready(
        collector_=collector_,
        description="Wait specimen exchange dialog / movement to finish",
        use_region=False,
        seconds=2.0,
    )

    # Chose 1inch
    dx, dy = 0.246354, 0.618519
    collector_.execute_action(
        action="click",
        x=dx,
        y=dy,
        step_instruction="Chose 1inch"
    )
    time_sleep(0.3)
    dx, dy = 0.341927, 0.686111
    collector_.execute_action(
        action="click",
        x=dx,
        y=dy,
        step_instruction="Chose 1inch Finish"
    )
    wait_ui_ready(
        collector_=collector_,
        description="Wait confirmation of 1 inch specimen to finish",
        use_region=False,
        seconds=2.0,
    )

    # Auto move stage
    dx, dy = 0.217448, 0.542593
    collector_.execute_action(
        action="click",
        x=dx,
        y=dy,
        step_instruction="Auto move stage"
    )
    # TODO: judge whether stage movement and vacuuming are finished and ready
    wait_ui_ready(
        collector_=collector_,
        description="Wait for stage movement and vacuum pumping to finish (UI stable)",
        use_region=False,
        seconds=110.0,
    )

    # Modify Z(Experience value 4.0)
    dx, dy = 0.430469, 0.305556
    collector_.execute_action(
        action="click",
        x=dx,
        y=dy,
        step_instruction="Modify Z"
    )
    time_sleep(0.1)
    collector_.execute_action(
        action="press",
        content='"backspace"',
        step_instruction="Modify Z(backspace)"
    )
    time_sleep(0.1)
    collector_.execute_action(
        action="press",
        content='"4"',
        step_instruction="Modify Z(4)"
    )
    time_sleep(0.1)
    collector_.execute_action(
        action="press",
        content='"."',
        step_instruction="Modify Z(.)"
    )
    time_sleep(0.1)
    collector_.execute_action(
        action="press",
        content='"0"',
        step_instruction="Modify Z(0)"
    )
    time_sleep(0.1)
    collector_.execute_action(
        action="press",
        content='"enter"',
        step_instruction="Modify Z(enter)"
    )
    wait_ui_ready(
        collector_=collector_,
        description="Wait image to be stable after Z value update",
        use_region=False,
        seconds=2.0,
    )

def optics_on(collector_: TrajectoryCollector):
    dx, dy = 0.424219, 0.099074
    collector_.execute_action(
        action="click",
        x=dx,
        y=dy,
        step_instruction="Go to Optics"
    )
    wait_ui_ready(
        collector_=collector_,
        description="Wait for entering Optics panel to finish",
        use_region=False,
        seconds=1.0,
    )
    dx, dy = 0.430469, 0.139815
    collector_.execute_action(
        action="click",
        x=dx,
        y=dy,
        step_instruction="Electron ON"
    )
    wait_ui_ready(
        collector_=collector_,
        description="Wait for Electron ON to finish and imaging to be stable",
        use_region=False,
        seconds=60.0,
        region_left=5/collector_.last_screenshot.width,
        region_top=5/collector_.last_screenshot.height,
        region_right=1910/collector_.last_screenshot.width,
        region_bottom=1040/collector_.last_screenshot.height,
        wait_for_stable=False,
    )

def alignment(collector_: TrajectoryCollector, beam_align=False, aperture_align=False, stig_corr_x='', stig_corr_y=''):
    if stig_corr_x and stig_corr_y:
        stigmator_x, stigmator_y = 1573, 346
        dx, dy = stigmator_x/collector_.last_screenshot.width, stigmator_y/collector_.last_screenshot.height
        collector_.execute_action(
            action="click",
            x=dx,
            y=dy,
            step_instruction="Stigmator X"
        )
        time_sleep(0.1)
        collector_.execute_action(
            action="press",
            content='"backspace"',
            step_instruction="Modify X(backspace)"
        )
        time_sleep(0.1)
        for k in stig_corr_x:
            collector_.execute_action(
                action="press",
                content=f'"{k}"',
                step_instruction=f"Modify X({k})"
            )
            time_sleep(0.1)
        collector_.execute_action(
            action="press",
            content='"enter"',
            step_instruction="Modify X(enter)"
        )
        wait_ui_ready(
            collector_=collector_,
            description="Wait X stigmator parameter update to take effect",
            use_region=True,
            seconds=2.0,
            wait_for_stable=True,
        )
    
        stigmator_x, stigmator_y = 1574, 374
        dx, dy = stigmator_x/collector_.last_screenshot.width, stigmator_y/collector_.last_screenshot.height
        collector_.execute_action(
            action="click",
            x=dx,
            y=dy,
            step_instruction="Stigmator Y"
        )
        time_sleep(0.1)
        collector_.execute_action(
            action="press",
            content='"backspace"',
            step_instruction="Modify Y(backspace)"
        )
        time_sleep(0.1)
        for k in stig_corr_y:
            collector_.execute_action(
                action="press",
                content=f'"{k}"',
                step_instruction=f"Modify Y({k})"
            )
            time_sleep(0.1)
        time_sleep(0.1)
        collector_.execute_action(
            action="press",
            content='"enter"',
            step_instruction="Modify Y(enter)"
        )
        wait_ui_ready(
            collector_=collector_,
            description="Wait Y stigmator parameter update to take effect",
            use_region=True,
            seconds=2.0,
        )

    auto_x, auto_y = 1526, 134
    if beam_align:
        dx, dy = auto_x/collector_.last_screenshot.width, auto_y/collector_.last_screenshot.height
        collector_.execute_action(
            action="click",
            x=dx,
            y=dy,
            step_instruction="Alignment Auto"
        )
        wait_ui_ready(
            collector_=collector_,
            description="Wait Alignment Auto UI response",
            use_region=True,
            seconds=1.0,
        )
        beam_x, beam_y = 1344, 134
        dx, dy = beam_x/collector_.last_screenshot.width, beam_y/collector_.last_screenshot.height
        collector_.execute_action(
            action="click",
            x=dx,
            y=dy,
            step_instruction="Beam align"
        )
        wait_ui_ready(
            collector_=collector_,
            description="Wait Beam Align (beam alignment) to finish",
            use_region=True,
            region_left=None,
            region_top=None,
            region_right=None,
            region_bottom=None,
            seconds=20.0,
            interval=2,
            wait_for_stable=True,
        )

    if aperture_align:
        dx, dy = auto_x/collector_.last_screenshot.width, auto_y/collector_.last_screenshot.height
        collector_.execute_action(
            action="click",
            x=dx,
            y=dy,
            step_instruction="Alignment Auto"
        )
        wait_ui_ready(
            collector_=collector_,
            description="Wait Alignment Auto (aperture) UI response",
            use_region=True,
            seconds=1.0,
        )
        aperture_x, aperture_y = 1346, 162
        dx, dy = aperture_x/collector_.last_screenshot.width, aperture_y/collector_.last_screenshot.height
        collector_.execute_action(
            action="click",
            x=dx,
            y=dy,
            step_instruction="Aperture align"
        )
        # TODO: detect when Aperture alignment is finished
        wait_ui_ready(
            collector_=collector_,
            description="Wait Aperture Align to finish",
            use_region=True,
            region_left=None,
            region_top=None,
            region_right=None,
            region_bottom=None,
            seconds=60.0,
            interval=2,
            wait_for_stable=True,
        )

    off_x, off_y = 1346, 296
    dx, dy = off_x/collector_.last_screenshot.width, off_y/collector_.last_screenshot.height
    collector_.execute_action(
        action="click",
        x=dx,
        y=dy,
        step_instruction="Alignment off"
    )
    wait_ui_ready(
        collector_=collector_,
        description="Wait Alignment Off state to be stable",
        use_region=True,
        seconds=1.0,
    )

def change_detector(collector_: TrajectoryCollector, detect: str):
    dx, dy = 1164/collector_.last_screenshot.width, 110/collector_.last_screenshot.height
    collector_.execute_action(
        action="click",
        x=dx,
        y=dy,
        step_instruction="Select detector"
    )
    wait_ui_ready(
        collector_=collector_,
        description="Wait detector drop-down menu to open",
        use_region=False,
        seconds=1.0,
    )
    detect_coord = {'UD': (1164,145), 'TD': (1164,163), 'LD': (1164,188), 'BF-STEM': (1164,211), 'AUX1': (1164,234), 'AUX2': (1164,256), 'NONE': (1164,278),
                    'SEM MAP': (1164,313), 'Chamber scope': (1164,336)}
    if detect in detect_coord:
        dx, dy = detect_coord[detect][0]/collector_.last_screenshot.width, detect_coord[detect][1]/collector_.last_screenshot.height
        collector_.execute_action(
            action="click",
            x=dx,
            y=dy,
            step_instruction=f"Detector is {detect}"
        )
        wait_ui_ready(
            collector_=collector_,
            description=f"Wait detector={detect} selection to take effect",
            use_region=True,
            region_left=1100/collector_.last_screenshot.width,
            region_top=90/collector_.last_screenshot.height,
            region_right=1225/collector_.last_screenshot.width,
            region_bottom=350/collector_.last_screenshot.height,
            seconds=1.0,
            wait_for_stable=True,
        )
    else:
        logger.info(f"[WARN] detector={detect} is not supported yet")

def abcc(collector_):
    # auto adjust bright and contrast
    screenshot_ = collector.get_observation()
    collector.last_screenshot = screenshot_
    dx, dy = 1622/screenshot_.width, 821/screenshot_.height
    collector_.execute_action(
        action="click",
        x=dx,
        y=dy,
        step_instruction="ABCC"
    )
    wait_ui_ready(
        collector_=collector_,
        description="Wait auto brightness/contrast adjustment to finish",
        use_region=True,
        seconds=5.0,
        interval=1,
    )

def find_cluster(collector_: TrajectoryCollector, use_abcc=False, need_expand=True, top_n=3):
    # TODO: judge whether current magnification is high or low
    # Switch to low magnification
    dx, dy = 0.116667, 0.043519
    collector_.execute_action(
        action="click",
        x=dx,
        y=dy,
        step_instruction="Mag mode switch to low"
    )
    wait_ui_ready(
        collector_=collector_,
        description="Wait switching to low magnification mode to finish",
        use_region=True,
        seconds=3.0,
        wait_for_stable=True,
    )

    if use_abcc:
        abcc(collector_)

    # TODO: judge whether drop-down is already expanded and XYR is already selected
    if need_expand:
        dx, dy = 0.328646, 0.125926
        collector_.execute_action(
            action="click",
            x=dx,
            y=dy,
            step_instruction="Expand drop-down box"
        )
        time_sleep(0.1)
    dx, dy = 0.325781, 0.307407
    collector_.execute_action(
        action="click",
        x=dx,
        y=dy,
        step_instruction="handshape XYR"
    )
    wait_ui_ready(
        collector_=collector_,
        description="Wait handshape XYR mode switching to finish",
        use_region= False,
        seconds=1.0,
    )

    # Select sample area using image processing
    if not hasattr(find_cluster, "count"):
        find_cluster.count = 0  # 给函数绑定静态属性
    if find_cluster.count == 0:
        resp_ = pyautogui.confirm(
            text='是否需要自动找簇',
            title='自动/手动选择簇',
            buttons=['机器自动找簇', '人工手动找簇']
        )
        time.sleep(2)
        if resp_ == '机器自动找簇':
            find_cluster.find_cluster = 'auto'
        else:
            find_cluster.find_cluster = 'manual'
    find_cluster.count += 1
    if find_cluster.find_cluster == 'auto':
        screenshot_ = collector.get_observation()
        collector.last_screenshot = screenshot_
        time_str = datetime.datetime.now().strftime("%Y%m%d%H%M%S")
        threshold_value_ratio = 0.5
        sample_x = None
        while sample_x is None:
            sample_x, sample_y, _, _ = select_sample_from_sem(
                screenshot=screenshot_,
                crop_region=(5/screenshot_.width, 134/screenshot_.height, 1222/screenshot_.width, 980/screenshot_.height),
                threshold_value=threshold_value_ratio,
                min_contour_area=100,
                top_n=top_n,  # Select the top N profiles with the largest area, then randomly select one
                output_dir=os.path.join(CURR_DIR, "output", f"{time_str}_find_cluster"),
            )
            threshold_value_ratio = threshold_value_ratio - 0.1
        collector_.execute_action(
            action="doubleClick",
            x=sample_x,
            y=sample_y,
            step_instruction="Find sample cluster"
        )
        # TODO: 这里我不太确定要不要用region没有找到参考点
        wait_ui_ready(
            collector_=collector_,
            description="Wait FOV to move to cluster center and image to be stable",
            use_region=True,
            seconds=10.0,
            wait_for_stable=True,
        )
    else:
        pyautogui.alert(
            text="请手动选择想要拍摄样品台的位置",
            title=f"等待确认第{find_cluster.count}次样品簇已手动选择好",
            button="已选择好位置"
        )
        time.sleep(2)

def find_particle(collector_: TrajectoryCollector, use_abcc=False):
    # Switch to high magnification
    dx, dy = 0.115885, 0.049074
    collector_.execute_action(
        action="click",
        x=dx,
        y=dy,
        step_instruction="Mag mode switch to high"
    )
    wait_ui_ready(
        collector_=collector_,
        description="Wait switching to high magnification mode to finish",
        use_region=True,
        seconds=2.0,
    )

    if use_abcc:
        abcc(collector_)

    # Select particle area using image processing
    scroll_cnt_ = 0
    time_str = datetime.datetime.now().strftime("%Y%m%d%H%M%S")
    threshold_value_ratio = 0.4
    threshold_value_ = threshold_value_ratio
    while scroll_cnt_ < 10:
        screenshot_ = collector.get_observation()

        collector.last_screenshot = screenshot_
        scan_center = (640/screenshot_.width, 573/screenshot_.height)
        sample_x, sample_y, threshold_value_, bounding = select_sample_from_sem(
            screenshot=screenshot_,
            crop_region=(5/screenshot_.width, 134/screenshot_.height, 1222/screenshot_.width, 980/screenshot_.height),
            threshold_value=threshold_value_,
            min_contour_area=0.1,
            top_n=3 if scroll_cnt_ == 0 else 1,  # Select the top N profiles with the largest area, then randomly select one
            output_dir=os.path.join(CURR_DIR, "output", f"{time_str}_find_particle"),
            use_close=False,
            convex_first=True if scroll_cnt_ == 0 else False,
        )
        if sample_x is None:
            threshold_value_ratio = threshold_value_ratio - 0.1
            threshold_value_ = threshold_value_ratio
            continue
        collector_.execute_action(
            action="doubleClick",
            x=sample_x,
            y=sample_y,
            step_instruction="Find particle, goto particle center"
        )
        sleep_time = math.ceil(sum((a - b) ** 2 for a, b in zip((sample_x, sample_y), scan_center)) ** 0.5 * 40)
        wait_ui_ready(
            collector_=collector_,
            description="Wait FOV to move to particle center and image to be stable",
            use_region= False,
            seconds=float(sleep_time),
        )
        y_ratio = bounding[1]
        if y_ratio > 0.99:
            collector_.execute_action(
                action="click",
                x=scan_center[0],
                y=scan_center[1],
                step_instruction="Zoom out"
            )
            collector_.execute_action(
                action="scroll",
                x=scan_center[0],
                y=scan_center[1],
                content=str(int(-1*SCROLL_UNIT)),
                step_instruction="Zoom out"
            )
            wait_ui_ready(
                collector_=collector_,
                description="Wait image to be stable after zooming out",
                use_region=False,
                seconds=1.0,
            )
        elif y_ratio > 0.8:
            break
        else:
            scroll_step = int((1-y_ratio)//(0.1 if scroll_cnt_ == 0 else 0.1))
            logger.info(f"@@@@ scroll_step={scroll_step}, y_ratio={y_ratio}")
            for _ in range(scroll_step):
                collector_.execute_action(
                    action="click",
                    x=scan_center[0],
                    y=scan_center[1],
                    step_instruction="Zoom in(find_particle)"
                )
                collector_.execute_action(
                    action="scroll",
                    x=scan_center[0],
                    y=scan_center[1],
                    content=str(int(SCROLL_UNIT)),
                    step_instruction="Zoom in(find_particle)"
                )
                wait_ui_ready(
                    collector_=collector_,
                    description="Wait image to be stable after zooming in",
                    use_region=False,
                    seconds=1.0,
                )
            scroll_cnt_ += 1
    return threshold_value_

def focus_particle(collector_: TrajectoryCollector, threshold_value_, use_abcc=False):
    # Mouse function switch to focus
    dx, dy = 0.327344, 0.222222
    collector_.execute_action(
        action="click",
        x=dx,
        y=dy,
        step_instruction="handshape FOCUS"
    )
    time_sleep(0.1)

    screenshot_ = collector.get_observation()
    collector.last_screenshot = screenshot_
    time_str = datetime.datetime.now().strftime("%Y%m%d%H%M%S")
    scan_center = (640 / screenshot_.width, 573 / screenshot_.height)
    sample_x, sample_y, thresh, bounding = select_sample_from_sem(
        screenshot=screenshot_,
        crop_region=(5 / screenshot_.width, 134 / screenshot_.height, 1222 / screenshot_.width, 980 / screenshot_.height),
        threshold_value=threshold_value_,
        min_contour_area=0.1,
        top_n=1,  # Select the top N profiles with the largest area, then randomly select one
        output_dir=os.path.join(CURR_DIR, "output", f"{time_str}_focus_particle"),
        use_close=False,
        convex_first=True,
    )
    scroll_cnt_ = 0
    x_ratio, y_ratio = bounding[0], bounding[1]
    logger.info(f"@@@@[focus_particle] before zoom in x_ratio={x_ratio}, y_ratio={y_ratio}")
    while x_ratio < 0.89 or y_ratio < 0.89:
        collector_.execute_action(
            action="click",
            x=scan_center[0],
            y=scan_center[1],
            step_instruction="Zoom in(focus_particle)"
        )
        collector_.execute_action(
            action="scroll",
            x=scan_center[0],
            y=scan_center[1],
            content=str(int(SCROLL_UNIT)),
            step_instruction="Zoom in(focus_particle)"
        )
        scroll_cnt_ += 1
        wait_ui_ready(
            collector_=collector_,
            description="Wait image to be stable after zooming in (focus_particle)",
            use_region=True,
            seconds=1.0,
        )
        screenshot_ = collector.get_observation()
        collector.last_screenshot = screenshot_
        sample_x, sample_y, thresh, bounding = select_sample_from_sem(
            screenshot=screenshot_,
            crop_region=(5 / screenshot_.width, 134 / screenshot_.height, 1222 / screenshot_.width, 980 / screenshot_.height),
            threshold_value=threshold_value_ * (1 - 0.1*scroll_cnt_),
            min_contour_area=0.1,
            top_n=1,  # Select the top N profiles with the largest area, then randomly select one
            output_dir=os.path.join(CURR_DIR, "output", f"{time_str}_focus_particle"),
            use_close=False,
            convex_first=True,
        )
        x_ratio, y_ratio = bounding[0], bounding[1]
        logger.info(f"@@@@[focus_particle] after zoom in x_ratio={x_ratio}, y_ratio={y_ratio}")
        

    if use_abcc:
        abcc(collector_)

    # Start focusing
    time_str = datetime.datetime.now().strftime("%Y%m%d%H%M%S")
    # 算法选择：1-Laplacian, 2-Tenengrad, 3-Brenner, 4-方差法, 5-FID
    algorithm = 4 #  默认使用Tenengrad算法，可以根据需要修改为1-5之间的数字
    check_region = ((5+bounding[2])/screenshot_.width, (134+bounding[3])/screenshot_.height,
                    (5+bounding[2]+bounding[4])/screenshot_.width, (134+bounding[3]+bounding[5])/screenshot_.height)
    logger.info(f"best focus check_region={check_region}")
    best_found, best_sharpness = find_best_focus_with_drag(
        collector=collector,
        focus_control_region=(640 / screenshot_.width, 500 / screenshot_.height, 700 / screenshot_.width, 620 / screenshot_.height),  # 焦距微调控制区域
        check_region=check_region,  # 清晰度检测区域（SEM图像区域）
        drap_steps=100,  # 每次滚轮滚动的步数
        max_iterations=50,  # 最大迭代次数
        algorithm=algorithm,  # 清晰度评估算法编号（1-5）
        save_dir=os.path.join(CURR_DIR, "output", f"{time_str}_focus_shapness"),
    )
    if best_found:
        logger.info(f"[INFO] Best focus found, sharpness score: {best_sharpness:.2f}, trying fine adjustment")
        best_found, best_sharpness = find_best_focus_with_drag(
            collector=collector,
            focus_control_region=(640 / screenshot_.width, 500 / screenshot_.height, 700 / screenshot_.width, 620 / screenshot_.height),  # 焦距微调控制区域
            check_region=check_region,  # 清晰度检测区域（SEM图像区域）
            drap_steps=10,  # 每次滚轮滚动的步数
            max_iterations=10,  # 最大迭代次数
            algorithm=algorithm,  # 清晰度评估算法编号（1-5）
            save_dir=os.path.join(CURR_DIR, "output", f"{time_str}_focus_fine_shapness"),
        )
        logger.info(f"[INFO] Success[{best_found}], 微调后的结果: {best_sharpness:.2f}")
    else:
        logger.info(f"[WARN] 未找到最佳焦距，当前清晰度分数: {best_sharpness:.2f}")

    return scroll_cnt_

def capture_particle(collector_: TrajectoryCollector, scroll_cnt_, need_set_dir=False):
    # From focusing field of view to large field of view
    abcc(collector_)
    screenshot_ = collector.get_observation()
    collector.last_screenshot = screenshot_
    scan_center = (640/screenshot_.width, 573/screenshot_.height)
    for _ in range(scroll_cnt_):
        collector_.execute_action(
            action="click",
            x=scan_center[0],
            y=scan_center[1],
            step_instruction="Zoom out(capture_particle)"
        )
        collector_.execute_action(
            action="scroll",
            x=scan_center[0],
            y=scan_center[1],
            content=str(int(-1*SCROLL_UNIT)),
            step_instruction="Zoom out(capture_particle)"
        )
        wait_ui_ready(
            collector_=collector_,
            description="Wait image to be stable after stepwise zooming out",
            use_region=True,
            seconds=1.0,
        )

    # Set directory and file name to save
    if need_set_dir:
        dx, dy = 1016/screenshot_.width, 56/screenshot_.height
        collector_.execute_action(
            action="rightClick",
            x=dx,
            y=dy,
            step_instruction="Capture/Saving condition settings"
        )
        time_sleep(0.5)
        dx, dy = 1640/screenshot_.width, 405/screenshot_.height
        collector_.execute_action(
            action="click",
            x=dx,
            y=dy,
            step_instruction="Select"
        )
        time_sleep(0.5)
        # TODO: Determine if a folder already exists
        dx, dy = 1496/screenshot_.width, 214/screenshot_.height
        collector_.execute_action(
            action="click",
            x=dx,
            y=dy,
            step_instruction="Click directory input"
        )
        time_sleep(0.2)
        dir_path = r"E:\TEST\AutoSE"
        for a in dir_path:
            collector_.execute_action(
                action="press",
                content=f'"{a}"',
                step_instruction="Input save directory"
            )
            time_sleep(0.1)
        collector_.execute_action(
            action="press",
            content='"enter"',
            step_instruction="Input save directory"
        )
        time_sleep(0.1)
        dx, dy = 1500/screenshot_.width, 660/screenshot_.height
        collector_.execute_action(
            action="click",
            x=dx,
            y=dy,
            step_instruction="Click file name input"
        )
        time_sleep(0.2)
        file_name = f"{datetime.datetime.now().strftime('%Y%m%d%H%M')}_test"
        for a in file_name:
            collector_.execute_action(
                action="press",
                content=f'"{a}"',
                step_instruction="Input file name"
            )
            time_sleep(0.1)
        dx, dy = 1615/screenshot_.width, 728/screenshot_.height
        collector_.execute_action(
            action="click",
            x=dx,
            y=dy,
            step_instruction="Save"
        )
        time_sleep(0.2)

        # Set auto increment
        dx, dy = 1650/screenshot_.width, 480/screenshot_.height
        collector_.execute_action(
            action="click",
            x=dx,
            y=dy,
            step_instruction="Save"
        )
        time_sleep(0.2)
        collector_.execute_action(
            action="press",
            content='"1"',
            step_instruction="Input auto increase"
        )
        time_sleep(0.1)
        dx, dy = 1657/screenshot_.width, 1005/screenshot_.height
        collector_.execute_action(
            action="click",
            x=dx,
            y=dy,
            step_instruction="Close"
        )
        time_sleep(0.2)

    # Capture
    # TODO: 判断拍摄是否完成
    dx, dy = 1016/screenshot_.width, 56/screenshot_.height
    collector_.execute_action(
        action="click",
        x=dx,
        y=dy,
        step_instruction="Capture"
    )
    # Use image-stability-based wait loop to detect when capture is finished
    wait_ui_ready(
        collector_=collector_,
        description="Wait capture to finish (image stable)",
        use_region=True,
        seconds=30.0,
        interval=1,
        wait_for_stable=True,
    )

def run_or_freeze(collector_: TrajectoryCollector):
    dx, dy = 0.327344, 0.222222
    collector_.execute_action(
        action="click",
        x=dx,
        y=dy,
        step_instruction="handshape FOCUS back to MOUSE"
    )
    wait_ui_ready(
        collector_=collector_,
        description="Wait switching from FOCUS handshape back to MOUSE handshape to finish",
        use_region=False,
        seconds=1.0,
    )
    dx, dy = 0.328646, 0.125926
    collector_.execute_action(
        action="click",
        x=dx,
        y=dy,
        step_instruction="Pack up drop-down box"
    )
    wait_ui_ready(
        collector_=collector_,
        description="Wait UI to be stable after closing drop-down",
        use_region=False,
        seconds=1.0,
    )
    # TODO: detect whether current state is run or freeze
    dx, dy = 612/collector_.last_screenshot.width, 52/collector_.last_screenshot.height
    collector_.execute_action(
        action="click",
        x=dx,
        y=dy,
        step_instruction="Run/Freeze"
    )
    wait_ui_ready(
        collector_=collector_,
        description="Wait Run/Freeze state switching to finish",
        use_region=True,
        seconds=3.0,
    )


# ==================== Main ====================
if __name__ == "__main__":
    # Initialize configuration (use all desktops as initial connection objects)
    initial_desktop = "All_Screen"

    ROOT_DIR = "./save_human_data_mixed"
    APPLICATION = "chrome"
    QUERY = "Cross-desktop collaboration testing"
    USERNAME = "auto_user_mixed"

    capture_num = 3
    need_open_software = False

    # Create a unique collector instance (guaranteed to be a complete sequence)
    collector = create_collector(
        root_dir=ROOT_DIR,
        server_path=DESKTOPS[initial_desktop],
        application=APPLICATION,
        query=QUERY,
        username=USERNAME
    )

    logger.info(f"{'=' * 50}")
    logger.info("Start Acquisition: SU8600 on powder sample")
    logger.info(f"{'=' * 50}\n")

    try:
        # ==================== Make sure it works ====================
        screenshot = collector.get_observation()
        collector.last_screenshot = screenshot
        SEM_IMAGE_REGION = (5/screenshot.width, 134/screenshot.height, 1280/screenshot.width, 980/screenshot.height)

        if need_open_software:
            open_su8600(collector_=collector, wait_open=True)
            stage(collector_=collector)
        else:
            pyautogui.alert(
                text="1、 SU8600软件已打开、样品已进入\n"
                     "2、 样品台尺寸和位置配置完毕\n"
                     "3、 电压、电流、强度、焦距等信息已适配此样品\n"
                     "4、 像散(Stigmator)已手动完成align\n"
                     "5、 当前处于高倍镜、Mouse Mode为初始鼠标状态且未展开、文件保存目录已配置\n"
                     "6、 Scan Fast or CSS is OK\n"
                     "7、 运行过程中按ESC可以触发停止信号",
                title="运行前请确认如下条件已经满足",
                button="已满足可继续运行"
            )
        resp = pyautogui.confirm(
            text='请确认当前电子束状态',
            title='电子束状态',
            buttons=['电子束已打开并完成校准', '电子束未打开需要打开并校准']
        )
        time.sleep(2)
        if resp == '电子束未打开需要打开并校准':
            optics_on(collector_=collector)
            alignment(collector_=collector, beam_align=True, aperture_align=False, stig_corr_x='', stig_corr_y='')
        change_detector(collector_=collector, detect="UD")
        # TODO: change Fast 1/2 CSS 1/2
        for i in range(capture_num):
            find_cluster(collector_=collector, use_abcc=False, need_expand=True, top_n=1)
            threshold_value = find_particle(collector_=collector, use_abcc=False)
            alignment(collector_=collector, beam_align=False, aperture_align=True, stig_corr_x='', stig_corr_y='')
            scroll_cnt = focus_particle(collector_=collector, threshold_value_=threshold_value, use_abcc=False)
            capture_particle(collector_=collector, scroll_cnt_=scroll_cnt, need_set_dir=False)
            run_or_freeze(collector_=collector)

        # 所有拍照流程完成后，调用 ImageJ 对 500 倍图像做晶粒度统计
        # run_grain_size_analysis_for_500x_images()

    except KeyboardInterrupt as e:
        logger.info(f"\nScript terminated by ESC key: {e}")
    except Exception as e:
        logger.info(f"❌ 运行过程中出错: {e}")
        traceback.print_exc()
        pyautogui.alert(text=f"出错原因: {e}\n详情请查看日志", title="Fail", button="Confirm")
    finally:
        # 结束采集，生成一份包含以上所有步骤的日志文件
        collector.end_collect()

        logger.info("\n" + "=" * 50)
        logger.info("轨迹采集完成！")
        logger.info("说明：该轨迹包含了跨越不同桌面的连续操作序列")
        logger.info(f"数据保存路径: {collector.trajectory_dir}")
        logger.info("=" * 50)
