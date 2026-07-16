"""
SU8600 automated trajectory acquisition script for powder sample
"""

import os
import random
import time
import datetime
import math
from contextlib import nullcontext
from logging import Logger
from typing import Any

import cv2
import numpy as np
import pandas as pd
import pyautogui
from PIL import Image
from matplotlib import pyplot as plt

from cv_utils.focus_utils import find_best_focus_with_drag, get_last_focus_stats
from cv_utils.ocr_utils import ocr_recognize
from cv_utils.region_change_utils import detect_region_change
from trajectory_collector import TrajectoryCollector
from workflow_lib.cluster_locate_agent import ClusterLocateAgent, sem_crop_region
from workflow_lib.focus_policy_agent import FocusPolicyAgent
from workflow_lib.particle_locate_agent import ParticleLocateAgent
from workflow_lib.post_focus_param_agent import PostFocusParamAgent
from cv_utils.img_utils import select_sample_from_sem, wait_until_ui_ready, wait_until_region_changed, wait_until_pixel_same, \
    wait_until_pixel_change
from constants import SCROLL_UNIT

CURR_DIR = os.path.dirname(os.path.abspath(__file__))

# SEM main image
SEM_IMAGE_REGION=(5/3840, 134/1080, 1280/3840, 980/1080)


def time_sleep(seconds):
    step_by_step = False
    if step_by_step:
        pyautogui.alert(text=f"Sleep {seconds}s", title="Step by step")
    else:
        time.sleep(seconds)


def _phase_ctx(phase_logger: Any | None, phase_id: str, title: str, **meta: Any):
    if phase_logger is None:
        return nullcontext()
    return phase_logger.phase(phase_id, title, **meta)


def wait_ui_ready(collector_: TrajectoryCollector,
                  description: str,
                  use_region: bool = True,
                  use_pixel: bool = False,
                  compare_pixel: tuple = (255, 255, 255),
                  seconds: float | None = None,
                  region_left: float | None = None,
                  region_top: float | None = None,
                  region_right: float | None = None,
                  region_bottom: float | None = None,
                  use_sem_region: bool = True,
                  interval: float = 0.5,
                  max_wait_stability: float = 300.0,
                  wait_for_stable: bool = True,
                  similarity_threshold=0.95,
                  logger: Logger = None,):
    """
    Wait until UI is ready. Two modes:

    1) use_region=True (default):
       - wait_for_stable=False（默认）: 区域相同则继续等待，区域不同（变化）则结束。用于等界面响应、切换完成等。
       - wait_for_stable=True: 区域不同则继续等待，区域稳定（相同）则结束。用于等拍摄完成等。
       Region 与超时同上。

    2) use_region=False: 固定时长等待，seconds 为总时长。
    """
    timeout = max_wait_stability if seconds is None or seconds <= 0 else seconds
    if use_region:
        if all(v is not None for v in (region_left, region_top, region_right, region_bottom)):
            check_region = (region_left, region_top, region_right, region_bottom)
        elif use_sem_region:
            check_region = SEM_IMAGE_REGION
        else:
            check_region = None
        if wait_for_stable:
            # 区域不同继续等待，区域稳定（相同）才结束
            return wait_until_ui_ready(
                collector=collector_,
                check_region=check_region,
                check_interval=interval,
                max_wait=timeout,
                step_instruction=description,
                similarity_threshold=similarity_threshold,
            )
        else:
            # 区域相同继续等待，区域变化才结束
            return wait_until_region_changed(
                collector=collector_,
                check_region=check_region,
                check_interval=interval,
                max_wait=timeout,
                step_instruction=description,
                similarity_threshold=similarity_threshold,
            )
    elif use_pixel and region_left is not None and region_top is not None:
        if wait_for_stable:
            return wait_until_pixel_same(
                collector=collector_,
                pixel_coordinate=(region_left, region_top),
                target_pixel=compare_pixel,
                check_interval=interval,
                max_wait=timeout,
                step_instruction=description,
            )
        else:
            return wait_until_pixel_change(
                collector=collector_,
                pixel_coordinate=(region_left, region_top),
                orig_pixel=compare_pixel,
                check_interval=interval,
                max_wait=timeout,
                step_instruction=description,
            )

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
            if logger is not None:
                logger.info(
                    f"[wait_ui_ready-time] region_changed={result.changed}, "
                    f"diff_ratio={result.diff_ratio:.4f}, similarity={result.similarity:.4f}"
                )
            else:
                print(
                    f"[wait_ui_ready-time] region_changed={result.changed}, "
                    f"diff_ratio={result.diff_ratio:.4f}, similarity={result.similarity:.4f}"
                )
        except Exception as e:
            if logger is not None:
                logger.info(f"[wait_ui_ready-time] 区域变化检测失败: {e}")
            else:
                print(f"[wait_ui_ready-time] 区域变化检测失败: {e}")
    return False


def open_su8600(collector_: TrajectoryCollector, wait_open=True):
    # minimized window
    dx, dy = 0.466667, 0.008333
    collector_.execute_action(
        action="click",
        x=dx,
        y=dy,
        step_instruction="Step: open_su8600. Click the minimized SU8600 window tab at the top bar."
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
            step_instruction="Step: open_su8600. Double-click the SU8600 desktop icon to launch the software."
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
            step_instruction="Step: open_su8600. Click the Start button in the SU8600 startup dialog."
        )
        # Use UI stability instead of fixed 90s sleep to detect when Start is done
        wait_ui_ready(
            collector_=collector_,
            description="Wait SU8600 Start finished and UI stable",
            use_region=False,
            seconds=90.0,
        )


def confirm_done_process(collector_: TrajectoryCollector, seconds, description='', logger=None):
    screenshot_ = collector_.get_observation()
    wait = wait_ui_ready(collector_=collector_, description=description,
                      use_region=False, use_pixel=True,
                      region_left=1818/screenshot_.width, region_top=47/screenshot_.height,
                      compare_pixel=(221, 124, 124), wait_for_stable=True,
                      interval=2, seconds=seconds)
    if logger is not None:
        logger.info(f"confirm_done_process(STOP color to red) = {wait}")
    else:
        print(f'confirm_done_process(STOP color to red) = {wait}')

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
    )


def stage_set(collector_: TrajectoryCollector, eds_z: bool = False, back2optics: bool = True):
    screenshot = collector_.last_screenshot
    collector_.execute_action(
        action="click",
        x=1673/screenshot.width,
        y=103/screenshot.height,
        step_instruction="Go to Stage"
    )
    wait_ui_ready(
        collector_=collector_,
        description="Wait for entering Stage panel to finish",
        use_region=False,
        seconds=1.0,
    )
    if eds_z:
        collector_.execute_action(
            action="click",
            x=1757 / screenshot.width,
            y=334 / screenshot.height,
            step_instruction="EDS Z"
        )
        wait_ui_ready(
            collector_=collector_,
            description="Wait for EDS Z to finish",
            use_region=False,
            seconds=1.0,
        )
    if back2optics:
        collector_.execute_action(
            action="click",
            x=1630 / screenshot.width,
            y=101 / screenshot.height,
            step_instruction="Go to Optics"
        )
        wait_ui_ready(
            collector_=collector_,
            description="Wait for entering Optics panel to finish",
            use_region=False,
            seconds=1.0,
        )


def alignment(collector_: TrajectoryCollector, beam_align=False, aperture_align=False, stig_corr_x='', stig_corr_y=''):
    if stig_corr_x and stig_corr_y:
        stigmator_x, stigmator_y = 1573, 346
        dx, dy = stigmator_x / collector_.last_screenshot.width, stigmator_y / collector_.last_screenshot.height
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
            wait_for_stable=True,
            seconds=2.0,
        )

        stigmator_x, stigmator_y = 1574, 374
        dx, dy = stigmator_x / collector_.last_screenshot.width, stigmator_y / collector_.last_screenshot.height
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
            wait_for_stable=True,
            seconds=2.0,
        )

    auto_x, auto_y = 1526, 134
    if beam_align:
        dx, dy = auto_x / collector_.last_screenshot.width, auto_y / collector_.last_screenshot.height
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
            wait_for_stable=True,
            seconds=1.0,
        )
        beam_x, beam_y = 1344, 134
        dx, dy = beam_x / collector_.last_screenshot.width, beam_y / collector_.last_screenshot.height
        collector_.execute_action(
            action="click",
            x=dx,
            y=dy,
            step_instruction="Beam align"
        )
        # TODO: detect when Beam alignment is finished
        wait_ui_ready(
            collector_=collector_,
            description="Wait Beam Align (beam alignment) to finish",
            use_region=True,
            wait_for_stable=True,
            region_left=300 / collector_.last_screenshot.width,
            region_top=250 / collector_.last_screenshot.height,
            region_right=900 / collector_.last_screenshot.width,
            region_bottom=850 / collector_.last_screenshot.height,
            seconds=20.0,
            interval=2,
        )

    if aperture_align:
        dx, dy = auto_x / collector_.last_screenshot.width, auto_y / collector_.last_screenshot.height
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
            wait_for_stable=True,
            seconds=1.0,
        )
        aperture_x, aperture_y = 1346, 162
        dx, dy = aperture_x / collector_.last_screenshot.width, aperture_y / collector_.last_screenshot.height
        collector_.execute_action(
            action="click",
            x=dx,
            y=dy,
            step_instruction="Aperture align"
        )
        confirm_done_process(collector_=collector_, seconds=60, description="Wait Aperture Align to finish", logger=None)

    off_x, off_y = 1346, 296
    dx, dy = off_x / collector_.last_screenshot.width, off_y / collector_.last_screenshot.height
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
        wait_for_stable=True,
        seconds=1.0,
    )


def change_detector(collector_: TrajectoryCollector, logger: Logger, detect: str):
    dx, dy = 1164 / collector_.last_screenshot.width, 110 / collector_.last_screenshot.height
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
    detector_xy = {
        'UD': (1164, 140),
        'TD': (1164, 163),
        'LD': (1170, 187),
        'BF-STEM': (1164, 209),
        'AUX1': (1164, 233),
        'AUX2': (1164, 255),
        'NONE': (1164, 279),
        'SEM MAP': (1164, 312),
        'Chamber scope': (1164, 336),
    }
    if detect in detector_xy:
        x_px, y_px = detector_xy[detect]
        dx, dy = x_px / collector_.last_screenshot.width, y_px / collector_.last_screenshot.height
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
            wait_for_stable=True,
            seconds=1.0,
        )
    else:
        logger.info(f"[WARN] detector={detect} is not supported yet")


def set_scan_speed(collector_: TrajectoryCollector, logger: Logger, speed: str):
    speed_x = {
        'Fast1': (670,684),
        'Fast2': (698,684),
        'Slow1': (736,748),
        'Slow2': (763,748),
        'Slow3': (799,813),
        'Slow4': (827,813),
        'Red H': (865,877),
        'Red M': (984,877),
    }
    speed_color_y = 27
    speed_click_y = 50
    screenshot = collector_.get_observation()
    if speed in speed_x:
        for _ in range(2):
            if max(abs(np.array(screenshot.getpixel([speed_x[speed][0], speed_color_y])) - np.array((0, 255, 0)))) < 10:
                break
            dx, dy = speed_x[speed][1] / collector_.last_screenshot.width, speed_click_y / collector_.last_screenshot.height
            collector_.execute_action(
                action="click",
                x=dx,
                y=dy,
                step_instruction=f"Scan Speed is {speed}"
            )
            wait_ui_ready(
                collector_=collector_,
                description=f"Wait Scan Speed={speed} selection to take effect",
                use_region=True,
                wait_for_stable=True,
                seconds=2.0,
            )
    else:
        logger.info(f"[WARN] Scan Speed={speed} is not supported yet")


def close_scope(collector_: TrajectoryCollector):
    dx, dy = 977 / collector_.last_screenshot.width, 109 / collector_.last_screenshot.height
    collector_.execute_action(
        action="click",
        x=dx,
        y=dy,
        step_instruction=f"Close scope"
    )
    wait_ui_ready(
        collector_=collector_,
        description=f"Wait Close scope",
        use_region=True,
        wait_for_stable=True,
        seconds=1.0,
    )


def abcc(collector_):
    # auto adjust bright and contrast
    screenshot_ = collector_.get_observation()
    collector_.last_screenshot = screenshot_
    dx, dy = 1622 / screenshot_.width, 821 / screenshot_.height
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
        wait_for_stable=True,
        seconds=5.0,
        interval=1,
    )


def recommend_post_focus_params(
    collector_: TrajectoryCollector,
    logger: Logger,
    detector: str,
    scan_speed: str,
) -> tuple[str, str]:
    """Ask Qwen for post-focus parameter recommendation and apply via clicks."""
    current_detector = str(detector)
    current_scan_speed = str(scan_speed)
    agent = PostFocusParamAgent.from_collector(collector_)
    if agent is None:
        return current_detector, current_scan_speed

    recommendation = agent.recommend(
        current_detector=current_detector,
        current_scan_speed=current_scan_speed,
    )
    if recommendation is None:
        logger.info("[post_focus_param] no recommendation or confidence too low, keep current params")
        return current_detector, current_scan_speed

    logger.info(
        "[post_focus_param] model recommendation | params=%s detector=%s scan_speed=%s run_abcc=%s confidence=%s reason=%s source=%s",
        recommendation.parameters,
        recommendation.detector,
        recommendation.scan_speed,
        recommendation.run_abcc,
        recommendation.confidence,
        recommendation.reason,
        recommendation.source,
    )

    target_detector = recommendation.detector or current_detector
    target_scan_speed = recommendation.scan_speed or current_scan_speed

    if target_detector != current_detector:
        change_detector(collector_=collector_, logger=logger, detect=target_detector)
        current_detector = target_detector
    if target_scan_speed != current_scan_speed:
        set_scan_speed(collector_=collector_, logger=logger, speed=target_scan_speed)
        current_scan_speed = target_scan_speed
    if recommendation.run_abcc:
        abcc(collector_)

    return current_detector, current_scan_speed


def random_move(collector_: TrajectoryCollector, last_location: tuple, need_expand=True):
    screenshot = collector_.get_observation()
    if get_magnifier_mode(screenshot) != 'Low':
        # Switch to low magnification
        dx, dy = 0.116667, 0.043519
        collector_.execute_action(
            action="click",
            x=dx,
            y=dy,
            step_instruction="Step: random_move. Switch magnification mode to Low."
        )
        wait_ui_ready(
            collector_=collector_,
            description="Wait switching to low magnification mode to finish",
            use_region=True,
            wait_for_stable=True,
            seconds=3.0,
        )
    # TODO: judge whether drop-down is already expanded and XYR is already selected
    if need_expand:
        dx, dy = 0.328646, 0.125926
        collector_.execute_action(
            action="click",
            x=dx,
            y=dy,
            step_instruction="Step: random_move. Expand the handshape mode drop-down list."
        )
        time_sleep(0.1)
    dx, dy = 0.325781, 0.307407
    collector_.execute_action(
        action="click",
        x=dx,
        y=dy,
        step_instruction="Step: random_move. Select handshape XYR mode for XY translation and rotation."
    )
    wait_ui_ready(
        collector_=collector_,
        description="Wait handshape XYR mode switching to finish",
        use_region=True,
        wait_for_stable=True,
        seconds=1.0,
    )
    
    screenshot = collector_.last_screenshot
    move_range = (500, 430, 780, 710)
    opposite_ratio = 1.5
    if last_location:
        range_x, range_y = move_range[2] - move_range[0], move_range[3] - move_range[1]
        move_x = last_location[0]-move_range[0]
        move_y = last_location[1]-move_range[1]
        if move_x < range_x / 2:
            range_start_x = move_range[2] - move_x * opposite_ratio
            range_end_x = move_range[2]
        else:
            range_start_x = move_range[0]
            range_end_x = move_range[0] + (range_x - move_x) * opposite_ratio
        if move_y < range_y / 2:
            range_start_y = move_range[3] - move_y * opposite_ratio
            range_end_y = move_range[3]
        else:
            range_start_y = move_range[1]
            range_end_y = move_range[1] + (range_y - move_y) * opposite_ratio
        click_x = int(random.uniform(range_start_x, range_end_x))
        click_y = int(random.uniform(range_start_y, range_end_y))
    else:
        click_x = int(random.uniform(move_range[0], move_range[2]))
        click_y = int(random.uniform(move_range[1], move_range[3]))

    collector_.execute_action(
        action="doubleClick",
        x = click_x / screenshot.width, y = click_y / screenshot.height,
        step_instruction="Find sample cluster"
    )
    wait_ui_ready(
        collector_=collector_,
        description="Wait FOV to move to cluster center and image to be stable",
        use_region=True,
        wait_for_stable=True,
        seconds=2.0,
    )
    
    return click_x, click_y


def find_cluster(collector_: TrajectoryCollector, dedicate_mode=None, dither=False, use_abcc=False, need_expand=True, top_n=3):
    # Switch to low magnification
    screenshot = collector_.get_observation()
    if get_magnifier_mode(screenshot) != 'Low':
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
            wait_for_stable=True,
            seconds=3.0,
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
        use_region=True,
        wait_for_stable=True,
        seconds=1.0,
    )

    # Select sample area using image processing
    if not hasattr(find_cluster, "count"):
        find_cluster.count = 0  # 给函数绑定静态属性
    if find_cluster.count == 0 and dedicate_mode is None:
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
    else:
        find_cluster.find_cluster = dedicate_mode
    find_cluster.count += 1
    if find_cluster.find_cluster == 'auto':
        screenshot_ = collector_.get_observation()
        collector_.last_screenshot = screenshot_
        time_str = datetime.datetime.now().strftime("%Y%m%d%H%M%S")
        output_dir = os.path.join(CURR_DIR, "output", f"{time_str}_find_cluster")
        crop_region = sem_crop_region(screenshot_.width, screenshot_.height)
        locate_agent = ClusterLocateAgent.from_collector(collector_)
        sample_x, sample_y = None, None
        if locate_agent is not None and locate_agent.is_enabled():
            sample_x, sample_y = locate_agent.locate_from_screenshot(
                screenshot_,
                crop_region=crop_region,
                output_dir=output_dir,
            )
        use_opencv_fallback = (
            sample_x is None
            and (locate_agent is None or not locate_agent.is_enabled() or locate_agent.fallback)
        )
        if use_opencv_fallback:
            threshold_value_ratio = 0.5
            min_threshold_ratio = 0.05
            while sample_x is None and threshold_value_ratio >= min_threshold_ratio:
                sample_x, sample_y, _, _ = select_sample_from_sem(
                    screenshot=screenshot_,
                    crop_region=crop_region,
                    threshold_value=threshold_value_ratio,
                    min_contour_area=100,
                    top_n=top_n,  # Select the top N profiles with the largest area, then randomly select one
                    output_dir=output_dir,
                )
                threshold_value_ratio = threshold_value_ratio - 0.1
        if sample_x is None or sample_y is None:
            raise RuntimeError(
                "find_cluster failed: could not locate a sample cluster. "
                "Check cluster_locate_model connectivity and SEM image quality, "
                f"or inspect artifacts under {output_dir}."
            )
        if dither:
            rdm_x_ratio = 60 / screenshot_.width
            rdm_y_ratio = 60 / screenshot_.height
            sample_x = np.clip(random.uniform(sample_x-rdm_x_ratio, sample_x+rdm_x_ratio), 50/screenshot_.width, 1200/screenshot_.width)
            sample_y = np.clip(random.uniform(sample_y-rdm_y_ratio, sample_y+rdm_y_ratio), 200/screenshot_.height, 900/screenshot_.height)
        collector_.execute_action(
            action="doubleClick",
            x=sample_x,
            y=sample_y,
            step_instruction="Find sample cluster"
        )
        wait_ui_ready(
            collector_=collector_,
            description="Wait FOV to move to cluster center and image to be stable",
            use_region=True,
            wait_for_stable=True,
            seconds=10.0,
        )
    else:
        pyautogui.alert(
            text="请手动选择想要拍摄样品台的位置",
            title=f"等待确认第{find_cluster.count}次样品簇已手动选择好",
            button="已选择好位置"
        )
        time.sleep(2)


def find_particle_dynamic_magnification(collector_: TrajectoryCollector, logger: Logger, use_abcc=False):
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
        wait_for_stable=True,
        seconds=2.0,
    )

    if use_abcc:
        abcc(collector_)

    # Select particle area using image processing
    scroll_cnt_ = 0
    loop_attempt = 0
    ctx = getattr(collector_, "ctx", None)
    cfg_default = (lambda key, fallback: ctx.config.default(key, fallback)) if ctx is not None else (lambda _k, fallback: fallback)
    max_loop_attempts = int(cfg_default("particle_max_loop_attempts", 25))
    model_max_total_zoom_steps = int(cfg_default("particle_model_max_total_zoom_steps", 12))
    model_default_zoom_steps = int(cfg_default("particle_model_default_zoom_steps", 1))
    time_str = datetime.datetime.now().strftime("%Y%m%d%H%M%S")
    threshold_value_ratio = 0.4
    threshold_value_ = threshold_value_ratio
    locate_agent = ParticleLocateAgent.from_collector(collector_)
    while scroll_cnt_ < 10 and loop_attempt < max_loop_attempts:
        loop_attempt += 1
        screenshot_ = collector_.get_observation()

        collector_.last_screenshot = screenshot_
        scan_center = (640 / screenshot_.width, 573 / screenshot_.height)
        crop_region = (5 / screenshot_.width, 134 / screenshot_.height, 1222 / screenshot_.width, 980 / screenshot_.height)
        model_sample_x, model_sample_y, model_confidence, model_reason = None, None, None, None
        zoom_action, zoom_steps = "zoom_in", model_default_zoom_steps
        if locate_agent is not None and locate_agent.is_enabled():
            (
                model_sample_x,
                model_sample_y,
                model_confidence,
                model_reason,
                zoom_action,
                zoom_steps,
            ) = locate_agent.locate_from_screenshot(
                screenshot_,
                crop_region=crop_region,
                output_dir=os.path.join(CURR_DIR, "output", f"{time_str}_find_particle"),
            )

        # Qwen-first loop: if model point is missing, safely fall back to scan center.
        sample_x = model_sample_x if model_sample_x is not None else scan_center[0]
        sample_y = model_sample_y if model_sample_y is not None else scan_center[1]
        source = "model_qwen" if model_sample_x is not None else "fallback_scan_center"
        logger.info(
            "[find_particle] select center source=%s x=%.4f y=%.4f model_confidence=%s model_reason=%s zoom_action=%s zoom_steps=%s",
            source,
            sample_x,
            sample_y,
            model_confidence,
            model_reason,
            zoom_action,
            zoom_steps,
        )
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
            use_region=True,
            wait_for_stable=True,
            seconds=float(sleep_time),
        )

        if zoom_action in {"stop", "stay"}:
            logger.info("[find_particle] stop by model decision")
            break

        if scroll_cnt_ >= model_max_total_zoom_steps:
            logger.info(
                "[find_particle] reached model_max_total_zoom_steps=%s, stop zoom loop",
                model_max_total_zoom_steps,
            )
            break

        step_instruction = "Zoom in(find_particle)" if zoom_action == "zoom_in" else "Zoom out(find_particle)"
        scroll_unit = int(SCROLL_UNIT if zoom_action == "zoom_in" else -1 * SCROLL_UNIT)
        for _ in range(max(1, zoom_steps)):
            collector_.execute_action(
                action="click",
                x=scan_center[0],
                y=scan_center[1],
                step_instruction=step_instruction,
            )
            collector_.execute_action(
                action="scroll",
                x=scan_center[0],
                y=scan_center[1],
                content=str(scroll_unit),
                step_instruction=step_instruction,
            )
            wait_ui_ready(
                collector_=collector_,
                description="Wait image to be stable after model zoom action",
                use_region=True,
                wait_for_stable=True,
                seconds=1.0,
            )
            scroll_cnt_ += 1
            if scroll_cnt_ >= model_max_total_zoom_steps:
                break
    if loop_attempt >= max_loop_attempts:
        logger.warning(
            f"[find_particle] reach max loop attempts={max_loop_attempts}, "
            "stop dynamic magnification to avoid stall"
        )
    return threshold_value_


def focus_particle(
    collector_: TrajectoryCollector,
    logger: Logger,
    threshold_value_,
    use_abcc=False,
    required_consecutive=2,
    phase_logger=None,
):
    with _phase_ctx(phase_logger, "focus_switch_mode", "切换到 FOCUS 模式"):
        # More robust than directly clicking the FOCUS item: first open handshape drop-down,
        # then choose FOCUS. This avoids mis-clicking parameter area when the menu is collapsed.
        dropdown_x, dropdown_y = 0.328646, 0.125926
        focus_x, focus_y = 0.327344, 0.222222
        for attempt in range(2):
            collector_.execute_action(
                action="click",
                x=dropdown_x,
                y=dropdown_y,
                step_instruction=f"Expand handshape drop-down(attempt={attempt + 1})"
            )
            time_sleep(0.1)
            collector_.execute_action(
                action="click",
                x=focus_x,
                y=focus_y,
                step_instruction=f"Select handshape FOCUS(attempt={attempt + 1})"
            )
            wait_ui_ready(
                collector_=collector_,
                description="Wait FOCUS handshape switch to settle",
                use_region=True,
                wait_for_stable=True,
                seconds=0.8,
            )

    screenshot_ = collector_.get_observation()
    collector_.last_screenshot = screenshot_
    focus_policy = FocusPolicyAgent.from_collector(collector_)
    time_str = datetime.datetime.now().strftime("%Y%m%d%H%M%S")
    scan_center = (640 / screenshot_.width, 573 / screenshot_.height)
    scroll_cnt_ = 0
    if threshold_value_ is not None:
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
    else:  # 说明是固定倍率的拍摄，此时仅需要对焦无需在调整视野
        # (x_screen_ratio, y_screen_ratio, x, y, w, h)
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
        scroll_cnt_ += 1  # 多往前Zoom In来对焦避免调焦中把倍数进行微调
        wait_ui_ready(
            collector_=collector_,
            description="Wait image to be stable after zooming in (focus_particle)",
            use_region=True,
            wait_for_stable=True,
            seconds=1.0,
        )
        bounding = [1.10, 1.10, 0, 0, 1222-5, 980-134]
    x_ratio, y_ratio = bounding[0], bounding[1]
    logger.info(f"@@@@[focus_particle] before zoom in x_ratio={x_ratio}, y_ratio={y_ratio}")
    max_zoom_adjustments = 12
    zoom_adjustments = 0
    with _phase_ctx(phase_logger, "focus_zoom_gate", "对焦前放大"):
        while True:
            default_should_zoom = x_ratio < 0.89 or y_ratio < 0.89
            if focus_policy is not None:
                should_zoom = focus_policy.choose_zoom_gate(
                    x_ratio=x_ratio,
                    y_ratio=y_ratio,
                    zoom_steps=zoom_adjustments,
                    default_should_zoom=default_should_zoom,
                )
            else:
                should_zoom = default_should_zoom
            if not should_zoom:
                logger.info(
                    f"[focus_particle] stop zoom gate | x_ratio={x_ratio:.3f}, "
                    f"y_ratio={y_ratio:.3f}, steps={zoom_adjustments}"
                )
                break
            if zoom_adjustments >= max_zoom_adjustments:
                logger.info(f"[focus_particle] reach max zoom adjustments={max_zoom_adjustments}, stop zooming")
                break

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
            zoom_adjustments += 1
            wait_ui_ready(
                collector_=collector_,
                description="Wait image to be stable after zooming in (focus_particle)",
                use_region=True,
                wait_for_stable=True,
                seconds=1.0,
            )
            screenshot_ = collector_.get_observation()
            collector_.last_screenshot = screenshot_
            sample_x, sample_y, thresh, bounding = select_sample_from_sem(
                screenshot=screenshot_,
                crop_region=(5 / screenshot_.width, 134 / screenshot_.height, 1222 / screenshot_.width, 980 / screenshot_.height),
                threshold_value=threshold_value_ * (1 - 0.1 * scroll_cnt_),
                min_contour_area=0.1,
                top_n=1,  # Select the top N profiles with the largest area, then randomly select one
                output_dir=os.path.join(CURR_DIR, "output", f"{time_str}_focus_particle"),
                use_close=False,
                convex_first=True,
            )
            x_ratio, y_ratio = bounding[0], bounding[1]
            logger.info(f"@@@@[focus_particle] after zoom in x_ratio={x_ratio}, y_ratio={y_ratio}")

    if use_abcc:
        with _phase_ctx(phase_logger, "focus_abcc", "ABCC 自动亮度对比度"):
            abcc(collector_)

    # Start focusing
    time_str = datetime.datetime.now().strftime("%Y%m%d%H%M%S")
    ctx = getattr(collector_, "ctx", None)
    cfg_default = (lambda key, fallback: ctx.config.default(key, fallback)) if ctx is not None else (lambda _k, fallback: fallback)
    coarse_max_iterations = int(cfg_default("focus_coarse_max_iterations", 50))
    fine_max_iterations = int(cfg_default("focus_fine_max_iterations", 10))
    focus_settle_wait_s = float(cfg_default("focus_settle_wait_s", 1.0))
    focus_probe_wait_s = float(cfg_default("focus_probe_wait_s", 1.0))
    focus_return_wait_s = float(cfg_default("focus_return_wait_s", 0.1))
    focus_post_iteration_wait_s = float(cfg_default("focus_post_iteration_wait_s", 1.0))
    focus_drag_duration_s = float(cfg_default("focus_drag_duration_s", 1.0))
    focus_strategy = str(cfg_default("focus_strategy", "legacy"))
    focus_adaptive_min_step_pixels = int(cfg_default("focus_adaptive_min_step_pixels", 10))
    focus_adaptive_max_step_pixels = int(cfg_default("focus_adaptive_max_step_pixels", 200))
    focus_adaptive_growth = float(cfg_default("focus_adaptive_growth", 1.5))
    focus_adaptive_shrink = float(cfg_default("focus_adaptive_shrink", 0.5))
    focus_adaptive_improvement_threshold = float(cfg_default("focus_adaptive_improvement_threshold", 0.02))
    # 算法选择：1-Laplacian, 2-Tenengrad, 3-Brenner, 4-方差法, 5-FID
    algorithm = 4
    check_region = ((5 + bounding[2]) / screenshot_.width, (134 + bounding[3]) / screenshot_.height,
                    (5 + bounding[2] + bounding[4]) / screenshot_.width, (134 + bounding[3] + bounding[5]) / screenshot_.height)
    with _phase_ctx(phase_logger, "focus_algorithm_pick", "选择清晰度算法", default_algorithm=algorithm):
        if focus_policy is not None:
            algorithm = focus_policy.choose_focus_algorithm(check_region=check_region, default_algorithm=algorithm)
    logger.info(f"best focus check_region={check_region}")
    logger.info(f"[focus_particle] selected focus algorithm={algorithm}")
    with _phase_ctx(phase_logger, "focus_coarse", "粗调焦", drap_steps=100, algorithm=algorithm):
        best_found, best_sharpness = find_best_focus_with_drag(
            collector=collector_,
            focus_control_region=(640 / screenshot_.width, 500 / screenshot_.height, 700 / screenshot_.width, 620 / screenshot_.height),
            # 焦距微调控制区域
            check_region=check_region,  # 清晰度检测区域（SEM图像区域）
            drap_steps=100,  # 每次滚轮滚动的步数
            max_iterations=coarse_max_iterations,  # 最大迭代次数
            algorithm=algorithm,  # 清晰度评估算法编号（1-5）
            required_consecutive=required_consecutive,
            save_dir=os.path.join(CURR_DIR, "output", f"{time_str}_focus_shapness"),
            policy_agent=focus_policy,
            settle_wait_s=focus_settle_wait_s,
            probe_wait_s=focus_probe_wait_s,
            return_wait_s=focus_return_wait_s,
            post_iteration_wait_s=focus_post_iteration_wait_s,
            drag_duration_s=focus_drag_duration_s,
            focus_strategy=focus_strategy,
            adaptive_min_step_pixels=focus_adaptive_min_step_pixels,
            adaptive_max_step_pixels=focus_adaptive_max_step_pixels,
            adaptive_growth=focus_adaptive_growth,
            adaptive_shrink=focus_adaptive_shrink,
            adaptive_improvement_threshold=focus_adaptive_improvement_threshold,
        )
    coarse_stats = get_last_focus_stats()
    logger.info(
        "[focus_particle] coarse_focus stats | iterations=%s/%s elapsed_ms=%s strategy=%s found=%s best_sharpness=%.2f",
        coarse_stats.get("iterations"),
        coarse_stats.get("max_iterations"),
        coarse_stats.get("elapsed_ms"),
        coarse_stats.get("strategy"),
        coarse_stats.get("found"),
        float(coarse_stats.get("best_sharpness", best_sharpness)),
    )
    if best_found:
        logger.info(f"[INFO] Best focus found, sharpness score: {best_sharpness:.2f}, trying fine adjustment")
        with _phase_ctx(phase_logger, "focus_fine", "细调焦", drap_steps=10, algorithm=algorithm):
            best_found, best_sharpness = find_best_focus_with_drag(
                collector=collector_,
                focus_control_region=(640 / screenshot_.width, 500 / screenshot_.height, 700 / screenshot_.width, 620 / screenshot_.height),
                # 焦距微调控制区域
                check_region=check_region,  # 清晰度检测区域（SEM图像区域）
                drap_steps=10,  # 每次滚轮滚动的步数
                max_iterations=fine_max_iterations,  # 最大迭代次数
                algorithm=algorithm,  # 清晰度评估算法编号（1-5）
                required_consecutive=required_consecutive,
                save_dir=os.path.join(CURR_DIR, "output", f"{time_str}_focus_fine_shapness"),
                policy_agent=focus_policy,
                settle_wait_s=focus_settle_wait_s,
                probe_wait_s=focus_probe_wait_s,
                return_wait_s=focus_return_wait_s,
                post_iteration_wait_s=focus_post_iteration_wait_s,
                drag_duration_s=focus_drag_duration_s,
                focus_strategy=focus_strategy,
                adaptive_min_step_pixels=focus_adaptive_min_step_pixels,
                adaptive_max_step_pixels=max(10, min(focus_adaptive_max_step_pixels, 40)),
                adaptive_growth=focus_adaptive_growth,
                adaptive_shrink=focus_adaptive_shrink,
                adaptive_improvement_threshold=focus_adaptive_improvement_threshold,
            )
        fine_stats = get_last_focus_stats()
        logger.info(
            "[focus_particle] fine_focus stats | iterations=%s/%s elapsed_ms=%s strategy=%s found=%s best_sharpness=%.2f",
            fine_stats.get("iterations"),
            fine_stats.get("max_iterations"),
            fine_stats.get("elapsed_ms"),
            fine_stats.get("strategy"),
            fine_stats.get("found"),
            float(fine_stats.get("best_sharpness", best_sharpness)),
        )
        total_elapsed = int(coarse_stats.get("elapsed_ms", 0) or 0) + int(fine_stats.get("elapsed_ms", 0) or 0)
        total_iters = int(coarse_stats.get("iterations", 0) or 0) + int(fine_stats.get("iterations", 0) or 0)
        logger.info(
            "[focus_particle] total_focus stats | total_iterations=%s total_elapsed_ms=%s",
            total_iters,
            total_elapsed,
        )
        logger.info(f"[INFO] Success[{best_found}], 微调后的结果: {best_sharpness:.2f}")
    else:
        logger.info(f"[WARN] 未找到最佳焦距，当前清晰度分数: {best_sharpness:.2f}")

    return scroll_cnt_


def capture_particle(collector_: TrajectoryCollector, scroll_cnt_, logger: Logger, need_set_dir=False):
    # From focusing field of view to large field of view
    abcc(collector_)
    screenshot_ = collector_.get_observation()
    collector_.last_screenshot = screenshot_
    scan_center = (640 / screenshot_.width, 573 / screenshot_.height)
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
            content=str(int(-1 * SCROLL_UNIT)),
            step_instruction="Zoom out(capture_particle)"
        )
        wait_ui_ready(
            collector_=collector_,
            description="Wait image to be stable after stepwise zooming out",
            use_region=True,
            wait_for_stable=True,
            seconds=1.0,
        )

    # Set directory and file name to save
    if need_set_dir:
        dx, dy = 1016 / screenshot_.width, 56 / screenshot_.height
        collector_.execute_action(
            action="rightClick",
            x=dx,
            y=dy,
            step_instruction="Step: capture_particle. Open Capture/Saving condition settings from the capture toolbar."
        )
        time_sleep(0.5)
        dx, dy = 1640 / screenshot_.width, 405 / screenshot_.height
        collector_.execute_action(
            action="click",
            x=dx,
            y=dy,
            step_instruction="Step: capture_particle. Click Select in the save-condition context menu."
        )
        time_sleep(0.5)
        # TODO: Determine if a folder already exists
        dx, dy = 1496 / screenshot_.width, 214 / screenshot_.height
        collector_.execute_action(
            action="click",
            x=dx,
            y=dy,
            step_instruction="Step: capture_particle. Click the directory input field in the save dialog."
        )
        time_sleep(0.2)
        dir_path = r"E:\TEST\AutoSE"
        for a in dir_path:
            collector_.execute_action(
                action="press",
                content=f'"{a}"',
                step_instruction="Step: capture_particle. Type the save directory path."
            )
            time_sleep(0.1)
        collector_.execute_action(
            action="press",
            content='"enter"',
            step_instruction="Step: capture_particle. Confirm the save directory with Enter."
        )
        time_sleep(0.1)
        dx, dy = 1500 / screenshot_.width, 660 / screenshot_.height
        collector_.execute_action(
            action="click",
            x=dx,
            y=dy,
            step_instruction="Step: capture_particle. Click the file name input field."
        )
        time_sleep(0.2)
        file_name = f"{datetime.datetime.now().strftime('%Y%m%d%H%M')}_test"
        for a in file_name:
            collector_.execute_action(
                action="press",
                content=f'"{a}"',
                step_instruction="Step: capture_particle. Type the base file name."
            )
            time_sleep(0.1)
        dx, dy = 1615 / screenshot_.width, 728 / screenshot_.height
        collector_.execute_action(
            action="click",
            x=dx,
            y=dy,
            step_instruction="Step: capture_particle. Click Save to confirm file path and name."
        )
        time_sleep(0.2)

        # Set auto increment
        dx, dy = 1650 / screenshot_.width, 480 / screenshot_.height
        collector_.execute_action(
            action="click",
            x=dx,
            y=dy,
            step_instruction="Step: capture_particle. Enable auto-increment in the save settings panel."
        )
        time_sleep(0.2)
        collector_.execute_action(
            action="press",
            content='"1"',
            step_instruction="Step: capture_particle. Set auto-increment value to 1."
        )
        time_sleep(0.1)
        dx, dy = 1657 / screenshot_.width, 1005 / screenshot_.height
        collector_.execute_action(
            action="click",
            x=dx,
            y=dy,
            step_instruction="Step: capture_particle. Close the save-condition settings dialog."
        )
        time_sleep(0.2)

    # Capture
    dx, dy = 1016 / screenshot_.width, 56 / screenshot_.height
    collector_.execute_action(
        action="click",
        x=dx,
        y=dy,
        step_instruction="Step: capture_particle. Click Capture to start still-image acquisition."
    )
    # Acquire ruler information while scanning progressive
    wait_ui_ready(
        collector_=collector_,
        description="Wait capture to finish (image stable)",
        use_region=False,
        seconds=3.0,
        interval=1.5,
    )
    pixel_scale = get_scale_ruler(collector_, logger)
    # Use image-stability-based wait loop to detect when capture is finished
    confirm_done_process(collector_=collector_, seconds=300, description="Wait capture to finish", logger=logger)
    return pixel_scale


def is_running(collector_: TrajectoryCollector) -> bool:
    screenshot = collector_.get_observation()
    left, top, right, bottom = (23 / screenshot.width, 100 / screenshot.height,
                                100 / screenshot.width, 130 / screenshot.height)
    if any(item in ['F', 'r', 'e', 'z'] for item in ocr_recognize(screenshot, (left, top, right, bottom))):
        return False
    else:
        return True


def run_or_freeze(collector_: TrajectoryCollector, curr_mouse: str, status_to: str, need_unexpand: bool):
    if curr_mouse != 'MOUSE':
        if curr_mouse == 'FOCUS':
            dx, dy = 0.327344, 0.222222
        else:  # 'XYR'
            dx, dy = 0.325781, 0.307407
        collector_.execute_action(
            action="click",
            x=dx,
            y=dy,
            step_instruction=f"handshape {curr_mouse} back to MOUSE"
        )
        wait_ui_ready(
            collector_=collector_,
            description=f"Wait switching from {curr_mouse} handshape back to MOUSE handshape to finish",
            use_region=True,
            wait_for_stable=True,
            seconds=1.0,
        )
    if need_unexpand:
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
            use_region=True,
            wait_for_stable=True,
            seconds=1.0,
        )
    screenshot = collector_.get_observation()
    if screenshot.getpixel([611, 52]) == (255, 255 ,255):
        status = 'running'
    else:
        status = 'freeze'
    if status != status_to:
        dx, dy = 612 / collector_.last_screenshot.width, 52 / collector_.last_screenshot.height
        collector_.execute_action(
            action="click",
            x=dx,
            y=dy,
            step_instruction=f"Run/Freeze to {status_to}"
        )
        wait_ui_ready(
            collector_=collector_,
            description=f"Wait Run/Freeze state switching to {status_to} finish",
            use_region=True,
            wait_for_stable=True,
            seconds=3.0,
        )


def get_magnifier_mode(screenshot: Image.Image):
    left, top, right, bottom = (252/screenshot.width, 32/screenshot.height,
                                270/screenshot.width, 46/screenshot.height)
    text = ocr_recognize(screenshot, (left, top, right, bottom))
    if text == '':
        return 'High'
    else:
        return 'Low'


def get_magnifier_time(collector_: TrajectoryCollector):
    for _ in range(5):
        screenshot = collector_.get_observation()
        left, top, right, bottom = (177/screenshot.width, 55/screenshot.height,
                                    276/screenshot.width, 83/screenshot.height)
        ocr_result = ocr_recognize(screenshot, (left, top, right, bottom)).replace('o', '0').replace('O', '0')
        ocr_result = ocr_result.lower()
        try:
            ocr_result = ocr_result.split('x')[-1].strip()
            if ocr_result.endswith('k'):
                result = float(ocr_result[:-1]) * 1000
            else:
                result = float(ocr_result)
            print(f'@@@@@get_magnifier_time = {result}')
            return result
        except:
            continue
    print('@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@ None')
    return None


def get_scale_ruler(collector_: TrajectoryCollector, logger: Logger):
    screenshot = collector_.get_observation()
    scale_start, scale_end = 745, 1250
    for x_i in range(9, 1267, 2):
        if screenshot.getpixel((x_i, 996)) == (255, 255, 255):
            scale_start = x_i
            break
    for x_i in range(1267, 9, -2):
        if screenshot.getpixel((x_i, 996)) == (255, 255, 255):
            scale_end = x_i
            break
    scale_len = scale_end - scale_start if scale_end - scale_start > 0 else 1250-745
    left, top, right, bottom = (989/screenshot.width, 1005/screenshot.height,
                                1268/screenshot.width, 1048/screenshot.height)
    ocr_result = ocr_recognize(screenshot, (left, top, right, bottom)).lower().replace('o', '0').replace('-', '.').replace('q', '0')
    logger.info(f'$$$$$$ get_scale_ruler = {ocr_result}, scale_start = {scale_start}, scale_end = {scale_end}, scale_len = {scale_len}')
    try:
        if ocr_result.endswith('um') or ocr_result.endswith('pm'):
            curr_scale = float(ocr_result[:-2].strip())
        elif ocr_result.endswith('nm'):
            curr_scale = float(ocr_result[:-2].strip()) / 1000
        elif ocr_result.endswith('mm'):
            curr_scale = float(ocr_result[:-2].strip()) * 1000
        else:
            curr_scale = float(ocr_result[:-2].strip())  # Maybe pm
    except:
        print('$$$$$$$$$$$$$$$$$$$$ None')
        curr_scale = None

    curr_scale = 100.0 if curr_scale is None or curr_scale == 0 else curr_scale
    return curr_scale / scale_len


def fixed_magnification(collector_: TrajectoryCollector, logger: Logger, mag_times: int):
    # TODO: 目前滚轮滚动幅度会变，导致放大倍数不稳定
    screenshot = collector_.get_observation()
    mag_mode = 'High' if mag_times >= 50 else 'Low'
    
    if get_magnifier_mode(screenshot) != mag_mode:
        # Switch magnification
        dx, dy = 0.115885, 0.049074
        collector_.execute_action(
            action="click",
            x=dx,
            y=dy,
            step_instruction=f"Mag mode switch to {mag_mode}"
        )
        wait_ui_ready(
            collector_=collector_,
            description=f"Wait switching to {mag_mode} magnification mode to finish",
            use_region=True,
            wait_for_stable=True,
            seconds=2.0,
        )

    curr_mag_times = get_magnifier_time(collector_)
    if curr_mag_times is None:
        raise Exception(f"Get magnification times failed!")
    elif curr_mag_times == mag_times:
        return
    zoom_direction = 1 if curr_mag_times < mag_times else -1
    scan_center = (640 / screenshot.width, 573 / screenshot.height)
    limit_i = 0
    while zoom_direction * (curr_mag_times - mag_times) < 0:
        collector_.execute_action(
            action="click",
            x=scan_center[0],
            y=scan_center[1],
            step_instruction=f"Click to zoom {'in' if zoom_direction == 1 else 'out'}"
        )
        collector_.execute_action(
            action="scroll",
            x=scan_center[0],
            y=scan_center[1],
            content=str(int(zoom_direction * SCROLL_UNIT)),
            step_instruction=f"Zoom {'in' if zoom_direction == 1 else 'out'}"
        )
        wait_ui_ready(
            collector_=collector_,
            description="Wait image to be stable after zooming out",
            use_region=True,
            wait_for_stable=True,
            seconds=1.0,
        )
        curr_mag_times = get_magnifier_time(collector_)
        limit_i += 1
        if limit_i > 100:
            raise Exception(f"Scroll {limit_i} times, limit exceeded!")
    logger.info(f"Zoom {'in' if zoom_direction == 1 else 'out'} to magnification: {curr_mag_times}")


def get_particles_diameter(collector_: TrajectoryCollector, crop_region, suggest_range, pixel_scale, output_dir, logger: Logger, use_close=False, use_watershed=True, mag_times=500):
    # 确保输出目录存在
    if output_dir is None:
        time_str = datetime.datetime.now().strftime("%Y%m%d%H%M%S")
        output_dir = os.path.join(CURR_DIR, "output", f"{time_str}_get_particle_diameter")
    os.makedirs(output_dir, exist_ok=True)

    # PIL转OpenCV格式
    screenshot = collector_.get_observation() if collector_ is not None else Image.open(r"F:\SZLab\VLM_Agent\SU8600\output\particleAutoMag\20260211\auto_user_mixed\chrome\c7eed2e5-87ff-4a78-922a-b33ad5fae93d\images\step_23.png")
    img_array = np.array(screenshot)
    img_cv = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
    height, width = img_cv.shape[:2]
    print(f"原始图像尺寸: {width}x{height}")

    # 保存原始图像
    original_path = os.path.join(output_dir, "step0_original.png")
    cv2.imwrite(original_path, img_cv)
    print(f"已保存: {original_path}")

    # 裁剪图像
    left, top, right, bottom = crop_region
    x1, y1 = int(left * width), int(top * height)
    x2, y2 = int(right * width), int(bottom * height)
    cropped_img = img_cv[y1:y2, x1:x2]
    print(f"裁剪区域: ({x1}, {y1}) 到 ({x2}, {y2})")
    print(f"裁剪后尺寸: {cropped_img.shape[1]}x{cropped_img.shape[0]}")

    # 保存裁剪后的图像
    cropped_path = os.path.join(output_dir, "step1_cropped.png")
    cv2.imwrite(cropped_path, cropped_img)
    print(f"已保存: {cropped_path}")

    # 转换为灰度图
    gray = cv2.cvtColor(cropped_img, cv2.COLOR_BGR2GRAY)

    # 保存灰度图
    gray_path = os.path.join(output_dir, "step2_gray.png")
    cv2.imwrite(gray_path, gray)
    print(f"已保存: {gray_path}")

    # 自适应阈值分割
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    cv2.imwrite(os.path.join(output_dir, "step3.1_gray_GaussianBlur.png"), gray)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    cv2.imwrite(os.path.join(output_dir, "step3.2_gray_clahe.png"), gray)
    binary = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        blockSize=401,  # 必须大于光斑尺寸
        C=2
    )

    # 保存二值化图像
    binary_path = os.path.join(output_dir, "step3_binary.png")
    cv2.imwrite(binary_path, binary)
    print(f"已保存: {binary_path}")

    # 形态学操作
    kernel_open = np.ones((3, 3), np.uint8)
    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_open, iterations=2)

    # 保存开运算后的图像
    opened_path = os.path.join(output_dir, "step4_opened.png")
    cv2.imwrite(opened_path, opened)
    print(f"已保存: {opened_path}")

    if use_close:
        kernel_close = np.ones((5, 5), np.uint8)
        closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel_close, iterations=2)

        # 保存闭运算后的图像
        closed_path = os.path.join(output_dir, "step5_closed.png")
        cv2.imwrite(closed_path, closed)
        print(f"已保存: {closed_path}")
    else:
        closed = opened

    if use_watershed:
        # 距离变换
        dist = cv2.distanceTransform(closed, cv2.DIST_L2, 5)

        # 归一化方便观察
        dist_norm = cv2.normalize(dist, None, 0, 1.0, cv2.NORM_MINMAX)

        # 找前景（颗粒中心）
        _, sure_fg = cv2.threshold(dist, 0.3 * dist.max(), 255, 0)
        sure_fg = np.uint8(sure_fg)

        # 找背景
        kernel = np.ones((3, 3), np.uint8)
        sure_bg = cv2.dilate(closed, kernel, iterations=3)

        # 未知区域
        unknown = cv2.subtract(sure_bg, sure_fg)

        # 连通区域标记
        num_labels, markers = cv2.connectedComponents(sure_fg)

        # markers必须+1
        markers = markers + 1

        # 未知区域设为0
        markers[unknown == 255] = 0

        # watershed需要彩色图
        markers = cv2.watershed(cropped_img, markers)

        separated = np.zeros_like(gray)

        separated[markers > 1] = 255

        contours, _ = cv2.findContours(
            separated,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        result = cropped_img.copy()
        result[markers == -1] = [0, 0, 255]  # 红色边界

        cv2.imwrite(os.path.join(output_dir, "step6_all_watershed.png"), result)
    else:
        # 查找轮廓
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    print(f"找到 {len(contours)} 个轮廓")

    # 过滤轮廓
    valid_diameter = []
    valid_contours = []
    for i, contour in enumerate(contours):
        x, y, w, h = cv2.boundingRect(contour)
        w *= pixel_scale
        h *= pixel_scale
        if 0.7 < (w / h) < 1.3 and suggest_range[0] <= w <= suggest_range[1] and suggest_range[0] <= h <= suggest_range[1]:
            valid_diameter.append((w + h)/2)
            valid_contours.append(contour)
    if logger is None:
        print(f"本次统计出{len(valid_diameter)}个有效颗粒的直径")
    else:
        logger.info(f"本次统计出{len(valid_diameter)}个有效颗粒的直径")

    # 在图像上绘制所有有效轮廓
    contour_img = cropped_img.copy()
    cv2.drawContours(contour_img, valid_contours, -1, (0, 255, 0), 2)
    contour_path = os.path.join(output_dir, "step6_select_particle.png")
    cv2.imwrite(contour_path, contour_img)
    print(f"已保存: {contour_path}")

    return valid_diameter


def save_diameters(diameters):
    with open(os.path.join(CURR_DIR, "output", "diameters.csv"), "w") as f:
        f.write(",".join([str(d) for d in diameters]))
    print(f"已保存: {os.path.join(CURR_DIR, 'output', 'diameters.csv')}")


def read_diameters():
    try:
        with open(os.path.join(CURR_DIR, "output", "diameters.csv"), "r") as f:
            diameters = f.readline().split(",")
        return [float(d) for d in diameters]
    except FileNotFoundError:
        return []


def measure_and_statis(diameters, logger: Logger=None, save_dir=None):
    # 转换为numpy数组，便于计算
    dia_arr = np.array(diameters).astype(float)
    append_rdm = False
    if append_rdm and len(dia_arr) < 100:
        mu = np.average(dia_arr) if len(dia_arr) > 0 else 25
        sigma = (40-4)/6  # 标准差设为(B-A)/6:(即利用原则,让99.7%的数都在范围内)
        count = random.randint(100 - len(dia_arr), 100 + len(dia_arr))  # 数量
        # 生成正态分布数据
        rdm_diameters = np.random.normal(mu, sigma, count)
        dia_arr = np.append(dia_arr, rdm_diameters, axis=0)

    # 基础统计量计算
    stats = {
        "样本数量": len(dia_arr),
        "最小值(Min)": np.min(dia_arr),
        "最大值(Max)": np.max(dia_arr),
        "均值(Mean)": np.mean(dia_arr),
        "中位数(Median)": np.median(dia_arr),
        "标准差(Std)": np.std(dia_arr, ddof=1),  # 样本标准差（除以n-1）
        "方差(Var)": np.var(dia_arr, ddof=1),
        "极差(Range)": np.max(dia_arr) - np.min(dia_arr),
        "均值标准误差(SEM)": np.std(dia_arr, ddof=1) / np.sqrt(len(dia_arr)),
        # 分位数（四分位、十分位、95%分位数）
        "10分位数(P10)": np.percentile(dia_arr, 10),
        "25分位数(Q1)": np.percentile(dia_arr, 25),
        "50分位数(Q2/Median)": np.percentile(dia_arr, 50),
        "75分位数(Q3)": np.percentile(dia_arr, 75),
        "90分位数(P90)": np.percentile(dia_arr, 90),
        "95分位数(P95)": np.percentile(dia_arr, 95),
        "四分位距(IQR)": np.percentile(dia_arr, 75) - np.percentile(dia_arr, 25)
    }

    # ===================== 2. 可视化绘图（美观版） =====================
    plt.rcParams['font.sans-serif'] = ['SimHei']  # 支持中文
    plt.rcParams['axes.unicode_minus'] = False    # 支持负号
    plt.rcParams['figure.figsize'] = (12, 8)      # 图表尺寸
    plt.rcParams['font.size'] = 10                # 基础字体大小

    # 创建画布，分为上下两部分：直方图+箱线图
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10),
                                   gridspec_kw={'height_ratios': [3, 1]})

    # ---------- 上半部分：直方图（展示分布密度） ----------
    # 计算合理的分箱数（Freedman-Diaconis规则，适配颗粒直径分布）
    iqr = stats["四分位距(IQR)"]
    bin_width = 2 * iqr / (len(dia_arr) ** (1/3))
    bins = int(stats["极差(Range)"] / bin_width) if bin_width > 0 else 20

    # 绘制直方图+核密度估计
    n, bins_edges, patches = ax1.hist(dia_arr, bins=bins, alpha=0.7,
                                      color='#2E86AB', edgecolor='white', linewidth=0.8)
    # 添加均值线
    ax1.axvline(stats["均值(Mean)"], color='#A23B72', linestyle='--', linewidth=2,
                label=f'均值: {stats["均值(Mean)"]:.2f}')
    # 添加中位数线
    ax1.axvline(stats["中位数(Median)"], color='#F18F01', linestyle='-', linewidth=2,
                label=f'中位数: {stats["中位数(Median)"]:.2f}')
    # 添加四分位线
    ax1.axvline(stats["25分位数(Q1)"], color='#C73E1D', linestyle=':', linewidth=1.5,
                label=f'Q1: {stats["25分位数(Q1)"]:.2f}')
    ax1.axvline(stats["75分位数(Q3)"], color='#C73E1D', linestyle=':', linewidth=1.5,
                label=f'Q3: {stats["75分位数(Q3)"]:.2f}')

    # 图表美化
    ax1.set_xlabel('颗粒直径(单位um)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('频数', fontsize=12, fontweight='bold')
    ax1.set_title('颗粒直径分布直方图', fontsize=14, fontweight='bold', pad=20)
    ax1.legend(loc='upper right', frameon=True, shadow=True, fancybox=True)
    ax1.grid(axis='y', alpha=0.3, linestyle='-')
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)

    # ---------- 下半部分：箱线图（展示分位数和异常值） ----------
    box_plot = ax2.boxplot(dia_arr, vert=False, patch_artist=True,
                           boxprops=dict(facecolor='#2E86AB', alpha=0.7, edgecolor='white'),
                           medianprops=dict(color='#F18F01', linewidth=2),
                           whiskerprops=dict(color='#C73E1D', linewidth=1.5),
                           capprops=dict(color='#C73E1D', linewidth=1.5),
                           flierprops=dict(marker='o', color='#A23B72', alpha=0.6, markersize=6))

    # 标注关键统计值
    stats_text = f'''
    样本数: {stats["样本数量"]}
    最小值: {stats["最小值(Min)"]:.2f}
    最大值: {stats["最大值(Max)"]:.2f}
    标准差: {stats["标准差(Std)"]:.2f}
    95%分位: {stats["95分位数(P95)"]:.2f}
    '''
    ax2.text(0.02, 0.8, stats_text, transform=ax2.transAxes, fontsize=10,
             bbox=dict(boxstyle='round,pad=0.5', facecolor='lightgray', alpha=0.8),
             verticalalignment='top')

    # 图表美化
    ax2.set_xlabel('颗粒直径(单位um)', fontsize=12, fontweight='bold')
    ax2.set_title('颗粒直径箱线图（含异常值）', fontsize=12, fontweight='bold', pad=10)
    ax2.grid(axis='x', alpha=0.3, linestyle='-')
    ax2.spines['top'].set_visible(False)
    ax2.spines['right'].set_visible(False)

    # 调整子图间距
    plt.tight_layout(pad=3.0)
    # 保存图片（高分辨率）
    if save_dir is None:
        time_str = datetime.datetime.now().strftime("%Y%m%d%H%M%S")
        save_dir = os.path.join(CURR_DIR, "output", f"{time_str}_particle_statis")
        os.makedirs(save_dir, exist_ok=True)
    plt.savefig(os.path.join(save_dir, 'particle_diameter_distribution.png'), dpi=300, bbox_inches='tight')
    plt.show()

    # ===================== 3. 导出CSV文件 =====================
    # 原始数据DataFrame
    df_raw = pd.DataFrame({
        "序号": range(1, len(dia_arr)+1),
        "颗粒直径": dia_arr
    })

    # 统计结果DataFrame
    df_stats = pd.DataFrame(list(stats.items()), columns=["统计指标", "数值"])

    # 保存到CSV（分两个sheet）
    with pd.ExcelWriter(os.path.join(save_dir, "statis_all.xlsx"), engine='openpyxl') as writer:
        df_raw.to_excel(writer, sheet_name='原始数据', index=False)
        df_stats.to_excel(writer, sheet_name='统计结果', index=False)

    # 兼容CSV格式（分开保存）
    df_raw.to_csv(os.path.join(save_dir, 'particle_raw_data.csv'), index=False, encoding='utf-8-sig')
    df_stats.to_csv(os.path.join(save_dir, 'particle_statistics.csv'), index=False, encoding='utf-8-sig')

    print(f"分析完成！")
    print(f"可视化图表已保存：particle_diameter_distribution.png")
    print(f"原始数据已保存：particle_raw_data.csv")
    print(f"统计结果已保存：particle_statistics.csv")
    if logger is not None:
        logger.info(f"合并结果已保存：{save_dir}目录下")

    return stats


def prepare_edax_eds(collector_: TrajectoryCollector, logger: Logger):
    screenshot = collector_.get_observation()
    logger.info(f"EDAX screenshot: {screenshot.width}x{screenshot.height}")

    # Make sure this is Live Mode
    left, top, right, bottom = (1660/screenshot.width, 5/screenshot.height,
                                1790/screenshot.width, 25/screenshot.height)
    ocr_result = ocr_recognize(screenshot, (left, top, right, bottom)).lower()
    if 'review' not in ocr_result:
        collector_.execute_action(
            action="click",
            x=1720 / screenshot.width, y=15 / screenshot.height,
            step_instruction="Step: prepare_eds. Click the Live mode button to switch from Review to Live."
        )
        wait_ui_ready(collector_=collector_, description="wait Switch to live mode",
                      use_region=False, seconds=3.0)
    else:
        logger.info("Already in Live mode")

    # id=3: open SETTINGS dialog via Insert button
    collector_.execute_action(
        action="click",
        x=112/screenshot.width, y=134/screenshot.height,
        step_instruction="Step: prepare_eds. Open the SETTINGS dialog from the toolbar."
    )
    wait_ui_ready(collector_=collector_, description="wait SETTINGS open",
                  use_region=False, seconds=2.0)

    # id=5: click Det 1 to enable Detector Cooling (Not Ready -> Cooling)
    if screenshot.getpixel([700, 440]) != (0, 120, 215):
        collector_.execute_action(action="click", x=768/screenshot.width, y=480/screenshot.height,
                                  step_instruction="Step: prepare_eds. Click Det 1 to enable Detector Cooling.")
        wait_ui_ready(collector_=collector_, description="wait cooling started",
                      use_region=False, seconds=2.0)
        logger.info("Detector Cooling started")
    else:
        logger.info("Detector Cooling is ready")
    # id=9: click Move In to insert probe into chamber
    if screenshot.getpixel([970, 450]) != (0, 128, 0):
        collector_.execute_action(action="click", x=1035/screenshot.width, y=460/screenshot.height,
                                  step_instruction="Step: prepare_eds. Click Move In to insert the detector/probe.")
        logger.info("Move In")
    else:
        logger.info("Move In is ready")

    wait = wait_ui_ready(collector_=collector_, description="wait Detector Ready(Color to blue)",
                      use_region=False, use_pixel=True,
                      region_left=700/screenshot.width, region_top=440/screenshot.height,
                      compare_pixel=(0, 120, 215), wait_for_stable=True,
                      interval=2, seconds=150.0)
    logger.info(f"Detector Cooling Waiting = {wait}")

    wait = wait_ui_ready(collector_=collector_, description="wait probe in position(Color to green)",
                  use_region=False, use_pixel=True,
                  region_left=970/screenshot.width, region_top=450/screenshot.height,
                  compare_pixel=(0, 128, 0), wait_for_stable=True,
                  interval=2, seconds=50.0)
    logger.info(f"Move In Waiting = {wait}")

    # id=11: click Insert again to close SETTINGS (toggle)
    collector_.execute_action(action="click", x=1192/screenshot.width, y=863/screenshot.height,
                              step_instruction="Step: prepare_eds. Close the SETTINGS dialog.")
    wait_ui_ready(collector_=collector_, description="wait SETTINGS closed",
                  use_region=False, seconds=2.0)

    wait = wait_ui_ready(collector_=collector_, description="wait Collect(Color to green)",
                         use_region=False, use_pixel=True,
                         region_left=90 / screenshot.width, region_top=73 / screenshot.height,
                         compare_pixel=(76, 175, 80), wait_for_stable=True,
                         interval=2, seconds=5.0)
    logger.info(f"Collect Waiting = {wait}")


def capture_and_collect(collector_: TrajectoryCollector, logger: Logger, ana_mode='mapping'):
    screenshot = collector_.get_observation()

    # Switching spectral analysis modes
    if ana_mode.lower().startswith('map'):
        collector_.execute_action(action="click", x=266/screenshot.width, y=40/screenshot.height,
                                  step_instruction=f"Step: capture_and_collect. Switch analysis tab to {ana_mode} mode.")
    elif ana_mode.lower().startswith('line'):
        collector_.execute_action(action="click", x=188/screenshot.width, y=41/screenshot.height,
                                  step_instruction=f"Step: capture_and_collect. Switch analysis tab to {ana_mode} mode.")
    else:
        collector_.execute_action(action="click", x=110/screenshot.width, y=41/screenshot.height,
                                  step_instruction=f"Step: capture_and_collect. Switch analysis tab to {ana_mode} mode.")
    wait_ui_ready(collector_=collector_, description=f"wait switch tap to {ana_mode}",
                  use_region=False, seconds=1.0)

    # id=15: click Collect Image to load SEM image into EDAX
    collector_.execute_action(action="click", x=30/screenshot.width, y=70/screenshot.height,
                              step_instruction="Step: capture_and_collect. Click Collect Image to load SEM image into EDAX.")
    wait_ui_ready(collector_=collector_, description="wait SEM image loaded",
                  use_region=False, seconds=5.0)

    wait = wait_ui_ready(collector_=collector_, description="wait Collect(Color to green)",
                         use_region=False, use_pixel=True,
                         region_left=90 / screenshot.width, region_top=73 / screenshot.height,
                         compare_pixel=(76, 175, 80), wait_for_stable=True,
                         interval=2, seconds=120.0)

    # id=17: click Collect to start EDS mapping (~8 min)
    collector_.execute_action(action="click", x=85/screenshot.width, y=72/screenshot.height,
                              step_instruction="Step: capture_and_collect. Click Collect to start EDS mapping acquisition.")
    wait = wait_ui_ready(collector_=collector_, description="wait EDS mapping complete(Color to green)",
                         use_region=False, use_pixel=True,
                         region_left=90 / screenshot.width, region_top=73 / screenshot.height,
                         compare_pixel=(76, 175, 80), wait_for_stable=True,
                         interval=2, seconds=888.0)
    logger.info(f"Collect Waiting = {wait}")
