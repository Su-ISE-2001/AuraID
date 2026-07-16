"""
Sigma560 automated EBSD acquisition script (Oxford AZtec)
Coordinate source: events_202604141028.jsonl (resolution 1920x1080)
"""
import argparse
import os
import random
import re
import time
import traceback
from logging import Logger
from pathlib import Path

import pyautogui

from cv_utils.ocr_utils import ocr_recognize, ocr_find_coord
from trajectory_collector import create_collector, TrajectoryCollector
from su8600.function_modules import wait_ui_ready, time_sleep
from constants import SCROLL_UNIT
from cv_utils.region_change_utils import detect_region_change

import logging
from logging.handlers import RotatingFileHandler

os.makedirs('logs', exist_ok=True)
log_format = logging.Formatter('%(asctime)s - %(levelname)s - [%(filename)s:%(lineno)d]: %(message)s')
file_handler = RotatingFileHandler(
    f'logs/{Path(__file__).stem}.log',
    maxBytes=10 * 1024 * 1024,
    backupCount=5
)
file_handler.setFormatter(log_format)
console_handler = logging.StreamHandler()
console_handler.setFormatter(log_format)
logger = logging.getLogger()
logger.setLevel(logging.INFO)
logger.addHandler(file_handler)
logger.addHandler(console_handler)

DESKTOPS = {
    # The physical machine is the same, but the ports are different, corresponding to different screens.
    "All_Screen": "http://127.0.0.1:8001",   # corresponding to Monitor -1
    "Main_Screen": "http://127.0.0.1:8002",   # corresponding to Monitor 0
    "Extended_Screen": "http://127.0.0.1:8003", # corresponding to Monitor 1
    "AZtec_All_Screen": "http://192.168.10.2:8001",   # corresponding to Monitor -1
    "AZtec_Main_Screen": "http://127.0.0.1:8002",   # corresponding to Monitor 0
    "AZtec_Extended_Screen": "http://127.0.0.1:8003", # corresponding to Monitor 1
}


def ebsd_detector_ctl(collector_: TrajectoryCollector, logger: Logger, opt: str):
    screenshot = collector_.last_screenshot
    collector_.execute_action(
        action="click",
        x=1737 / screenshot.width, y=1010 / screenshot.height,
        step_instruction="AZtec open detector control"
    )
    wait_ui_ready(collector_=collector_, description="wait AZtec open detector control",
                  use_region=False, seconds=1.0)
    if opt.lower() == 'insert':
        collector_.execute_action(
            action="click",
            x=1505 / screenshot.width, y=745 / screenshot.height,
            step_instruction="AZtec open detector control Insertion"
        )
        collector_.execute_action(
            action="click",
            x=1650 / screenshot.width, y=544 / screenshot.height,
            step_instruction="AZtec detector control Insert 1st"
        )
        wait_ui_ready(collector_=collector_, description="wait click done",
                      use_region=False, seconds=1.0)
        wait = wait_ui_ready(collector_=collector_, description="wait Detector Insert 1st(bright back to Light)",
                          use_region=False, use_pixel=True,
                          region_left=1626/screenshot.width, region_top=843/screenshot.height,
                          compare_pixel=(114, 155, 194), wait_for_stable=True,
                          interval=2, seconds=30.0)
        logger.info(f"Detector Insert 1st Waiting = {wait}")
        collector_.execute_action(
            action="click",
            x=1650 / screenshot.width, y=544 / screenshot.height,
            step_instruction="AZtec detector control Insert 2nd"
        )
        wait_ui_ready(collector_=collector_, description="wait click done",
                      use_region=False, seconds=1.0)
        wait = wait_ui_ready(collector_=collector_, description="wait Detector Insert 1st(bright back to Light)",
                          use_region=False, use_pixel=True,
                          region_left=1712/screenshot.width, region_top=843/screenshot.height,
                          compare_pixel=(114, 155, 194), wait_for_stable=True,
                          interval=2, seconds=50.0)
        logger.info(f"Detector Insert 2nd Waiting = {wait}")
        collector_.execute_action(
            action="click",
            x=1508 / screenshot.width, y=829 / screenshot.height,
            step_instruction="AZtec open detector control Proximity"
        )
        wait = wait_ui_ready(collector_=collector_, description="Confirm whether is enabled",
                          use_region=False, use_pixel=True,
                          region_left=1599/screenshot.width, region_top=875/screenshot.height,
                          compare_pixel=(12, 43, 78), wait_for_stable=True,
                          interval=0.5, seconds=2.0)
        if wait:
            collector_.execute_action(
                action="click",
                x=1599 / screenshot.width, y=875 / screenshot.height,
                step_instruction="AZtec detector control Proximity cancel Enable"
            )
    else:
        logger.warning(f'Do not support {opt}, not implemented yet!')
        raise Exception(f"[FAIL]EBSD detector control: {opt}!")

    collector_.execute_action(
        action="click",
        x=1896 / screenshot.width, y=670 / screenshot.height,
        step_instruction="AZtec close detector control"
    )
    wait_ui_ready(collector_=collector_, description="wait AZtec close detector control",
                  use_region=False, seconds=1.0)


def sem_scan(collector_: TrajectoryCollector):
    screenshot = collector_.get_observation()
    collector_.execute_action(
        action="click",
        x=912 / screenshot.width, y=76 / screenshot.height,
        step_instruction="Sigma560 Scan 1"
    )


def sem_freeze(collector_: TrajectoryCollector):
    wait_ui_ready(collector_=collector_, description="wait can do freeze",
                  use_region=False, seconds=1.0)
    screenshot = collector_.get_observation()
    collector_.execute_action(
        action="click",
        x=433 / screenshot.width, y=73 / screenshot.height,
        step_instruction="Sigma560 Freeze"
    )
    wait_ui_ready(collector_=collector_, description="wait can do freeze",
                  use_region=False, seconds=1.0)
    collector_.execute_action(
        action="click",
        x=433 / screenshot.width, y=73 / screenshot.height,
        step_instruction="Sigma560 Freeze"
    )
    wait_ui_ready(collector_=collector_, description="wait can do freeze",
                  use_region=False, seconds=1.0)
    collector_.execute_action(
        action="click",
        x=433 / screenshot.width, y=73 / screenshot.height,
        step_instruction="Sigma560 Freeze"
    )


def sem_set_mag(collector_: TrajectoryCollector, logger: Logger, magnification: int):
    screenshot = collector_.last_screenshot
    collector_.execute_action(
        action="click",
        x=867 / screenshot.width, y=75 / screenshot.height,
        step_instruction="Sigma560 Expand Focus dropbox"
    )
    mag_coord_dict = {300:118, 500:139, 1000:162, 2000:183, 5000:205, 8000:228,
                      10000:249, 20000:271, 50000:292, 80000:315, 100000:337,
                      200000:358, 300000:381, 400000:403}
    if magnification in mag_coord_dict:
        collector_.execute_action(
            action="click",
            x=840 / screenshot.width, y=mag_coord_dict[magnification] / screenshot.height,
            step_instruction=f"Sigma560 select Focus to {magnification}"
        )
        wait_ui_ready(collector_=collector_, description="wait Sigma560 focus done",
                      use_region=False, seconds=2.0)
    else:
        logger.info(f"Sigma560 magnification set to {magnification}")
        raise Exception(f"Magnification only support {mag_coord_dict.keys()}")


def sem_move_sample(collector_: TrajectoryCollector, last_location: tuple):
    screenshot = collector_.last_screenshot
    move_range = (500, 330, 1100, 730)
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
        action="keyDown",
        content='shift',
        step_instruction="Move sample shift down"
    )
    collector_.execute_action(
        action="doubleClick",
        x = click_x / screenshot.width, y = click_y / screenshot.height,
        step_instruction="Move sample double click"
    )
    collector_.execute_action(
        action="keyUp",
        content='shift',
        step_instruction="Move sample shift up"
    )
    wait_ui_ready(collector_=collector_, description="wait Move sample ready",
                  use_region=False, seconds=1.0)
    return click_x, click_y


def ebsd_map_confirm(collector_: TrajectoryCollector):
    screenshot = collector_.last_screenshot
    collector_.execute_action(
        action="click",
        x = 54 / screenshot.width, y = 142 / screenshot.height,
        step_instruction="Sigma560 Expand EBSD dropbox"
    )
    collector_.execute_action(
        action="click",
        x = 52 / screenshot.width, y = 184 / screenshot.height,
        step_instruction="Sigma560 select EBSD"
    )
    collector_.execute_action(
        action="click",
        x = 233 / screenshot.width, y = 105 / screenshot.height,
        step_instruction="Sigma560 Expand EBSD Map dropbox"
    )
    collector_.execute_action(
        action="click",
        x = 173 / screenshot.width, y = 174 / screenshot.height,
        step_instruction="Sigma560 select EBSD Map"
    )

def scan_new_site(collector_: TrajectoryCollector, logger: Logger, need_set_scan=False):
    """
    Phase 1 - Scan Image:
    最小化前台窗口 → 切换 Scan Image → 新建 Site → START 采集电子图像 → 确认扫描参数
    """
    screenshot = collector_.last_screenshot

    # # 最小化前台窗口，露出 AZtec 界面
    # collector_.execute_action(
    #     action="click",
    #     x=1796 / screenshot.width, y=9 / screenshot.height,
    #     step_instruction="minimize foreground window to expose AZtec"
    # )
    # wait_ui_ready(collector_=collector_, description="wait AZtec window exposed",
    #               use_region=True, wait_for_stable=True, seconds=120.0)

    # 切换到 Scan Image tab
    collector_.execute_action(
        action="click",
        x=396 / screenshot.width, y=116 / screenshot.height,
        step_instruction="click Scan Image tab"
    )
    wait_ui_ready(collector_=collector_, description="wait Scan Image panel ready",
                  use_region=False, seconds=2.0)

    # 配置扫描的图像大小及时间
    if need_set_scan:
        screenshot = collector_.get_observation()
        left, top, right, bottom = (268 / screenshot.width, 166 / screenshot.height,
                                    1476 / screenshot.width, 960 / screenshot.height)
        coord_result = ocr_find_coord(screenshot, (left, top, right, bottom), 'settings')
        if coord_result[0] and coord_result[1]:
            collector_.execute_action(
                action="click",
                x=coord_result[0] / screenshot.width, y=coord_result[1] / screenshot.height,
                step_instruction="[Scan Image] Setting"
            )
            wait_ui_ready(collector_=collector_, description="[Scan Image] wait Settings",
                          use_region=False, seconds=1.0)
    
        screenshot = collector_.get_observation()
        left, top, right, bottom = (743 / screenshot.width, 206 / screenshot.height,
                                    970 / screenshot.width, 617 / screenshot.height)
        coord_result = ocr_find_coord(screenshot, (left, top, right, bottom), 'size')
        if coord_result[0] and coord_result[1]:
            collector_.execute_action(
                action="click",
                x=(coord_result[0]+80) / screenshot.width, y=coord_result[1] / screenshot.height,
                step_instruction="[Scan Image] Setting->ScanSize"
            )
            wait_ui_ready(collector_=collector_, description="[Scan Image] wait Setting->ScanSize",
                          use_region=False, seconds=1.0)
            screenshot = collector_.get_observation()
            coord_result = ocr_find_coord(screenshot, (left, top, right, bottom), '1024')
            if coord_result[0] and coord_result[1]:
                collector_.execute_action(
                    action="click",
                    x=coord_result[0] / screenshot.width, y=coord_result[1] / screenshot.height,
                    step_instruction="[Scan Image] Setting->ScanSize->1024"
                )
                wait_ui_ready(collector_=collector_, description="[Scan Image] wait Setting->ScanSize->1024",
                              use_region=False, seconds=1.0)
        screenshot = collector_.get_observation()
        coord_result = ocr_find_coord(screenshot, (left, top, right, bottom), 'Dwell')
        if coord_result[0] and coord_result[1]:
            collector_.execute_action(
                action="click",
                x=(coord_result[0]+100) / screenshot.width, y=coord_result[1] / screenshot.height,
                step_instruction="[Scan Image] Setting->DwellTime"
            )
            wait_ui_ready(collector_=collector_, description="[Scan Image] wait Setting->DwellTime",
                          use_region=False, seconds=1.0)
            screenshot = collector_.get_observation()
            coord_result = ocr_find_coord(screenshot, (left, top, right, bottom), 'IQus')
            if coord_result[0] and coord_result[1]:
                collector_.execute_action(
                    action="click",
                    x=coord_result[0] / screenshot.width, y=coord_result[1] / screenshot.height,
                    step_instruction="[Scan Image] Setting->DwellTime->10us"
                )
                wait_ui_ready(collector_=collector_, description="[Scan Image] wait Setting->DwellTime->10us",
                              use_region=False, seconds=1.0)


    # 点击 New Site 新建采集位置
    screenshot = collector_.get_observation()
    left, top, right, bottom = (266 / screenshot.width, 152 / screenshot.height,
                                1300 / screenshot.width, 200 / screenshot.height)
    coord_result = ocr_find_coord(screenshot, (left, top, right, bottom), 'new')
    collector_.execute_action(
        action="click",
        x=(coord_result[0] or 457) / screenshot.width, y=(coord_result[1] or 185) / screenshot.height,
        step_instruction="click New Site"
    )
    wait_ui_ready(collector_=collector_, description="wait new site created",
                  use_region=False, seconds=2.0)

    # 点击 START 开始第一次电子图像扫描
    left, top, right, bottom = (266 / screenshot.width, 152 / screenshot.height,
                                1300 / screenshot.width, 200 / screenshot.height)
    coord_result = ocr_find_coord(screenshot, (left, top, right, bottom), 'start')
    collector_.execute_action(
        action="click",
        x=(coord_result[0] or 628) / screenshot.width, y=(coord_result[1] or 186) / screenshot.height,
        step_instruction="click START to acquire electron image"
    )
    wait = wait_ui_ready(collector_=collector_, description="wait electron image acquired",
                      use_region=False, use_pixel=True,
                      region_left=942/screenshot.width, region_top=182/screenshot.height,
                      compare_pixel=(100, 171, 145), wait_for_stable=True,
                      interval=2, seconds=130.0)
    logger.info(f"[EBSD] wait electron image acquired = {wait}")

    # # 扫描区域微调确认（两次点击）
    # collector_.execute_action(
    #     action="click",
    #     x=619 / screenshot.width, y=192 / screenshot.height,
    #     step_instruction="adjust scan region (first)"
    # )
    # wait_ui_ready(collector_=collector_, description="wait",
    #               use_region=False, seconds=1.0)
    # collector_.execute_action(
    #     action="click",
    #     x=641 / screenshot.width, y=194 / screenshot.height,
    #     step_instruction="adjust scan region (second)"
    # )
    # wait_ui_ready(collector_=collector_, description="wait",
    #               use_region=False, seconds=1.0)

    # # 打开 Scan Image Settings 确认参数
    # collector_.execute_action(
    #     action="click",
    #     x=783 / screenshot.width, y=185 / screenshot.height,
    #     step_instruction="open Scan Image Settings"
    # )
    # wait_ui_ready(collector_=collector_, description="wait Settings open",
    #               use_region=False, seconds=1.0)
    #
    # # 点击 Number of Frames 输入框
    # collector_.execute_action(
    #     action="click",
    #     x=958 / screenshot.width, y=214 / screenshot.height,
    #     step_instruction="click Number of Frames field"
    # )
    # wait_ui_ready(collector_=collector_, description="wait",
    #               use_region=False, seconds=1.0)
    #
    # # 关闭 Scan Image Settings
    # collector_.execute_action(
    #     action="click",
    #     x=628 / screenshot.width, y=185 / screenshot.height,
    #     step_instruction="close Scan Image Settings"
    # )
    # wait_ui_ready(collector_=collector_, description="wait Settings closed",
    #               use_region=False, seconds=2.0)
    #
    # # START 第二次扫描，等待图像稳定
    # collector_.execute_action(
    #     action="click",
    #     x=644 / screenshot.width, y=181 / screenshot.height,
    #     step_instruction="click START for second scan pass"
    # )
    # wait_ui_ready(collector_=collector_, description="wait second scan stable",
    #               use_region=True, wait_for_stable=True, seconds=70.0)
    #
    # # 第二次扫描后工具栏状态确认
    # collector_.execute_action(
    #     action="click",
    #     x=633 / screenshot.width, y=193 / screenshot.height,
    #     step_instruction="toolbar action after second scan"
    # )
    # wait_ui_ready(collector_=collector_, description="wait",
    #               use_region=False, seconds=2.0)
    #
    # # 再次打开 Scan Image Settings 验证参数
    # collector_.execute_action(
    #     action="click",
    #     x=791 / screenshot.width, y=185 / screenshot.height,
    #     step_instruction="open Scan Image Settings again"
    # )
    # wait_ui_ready(collector_=collector_, description="wait Settings open",
    #               use_region=False, seconds=2.0)
    #
    # # 在 Settings 内两次点击 Number of Frames 确认
    # collector_.execute_action(
    #     action="click",
    #     x=871 / screenshot.width, y=314 / screenshot.height,
    #     step_instruction="click Number of Frames field (first)"
    # )
    # wait_ui_ready(collector_=collector_, description="wait",
    #               use_region=False, seconds=1.0)
    # collector_.execute_action(
    #     action="click",
    #     x=871 / screenshot.width, y=309 / screenshot.height,
    #     step_instruction="click Number of Frames field (confirm)"
    # )
    # wait_ui_ready(collector_=collector_, description="wait",
    #               use_region=False, seconds=1.0)
    #
    # # 关闭 Settings 对话框
    # collector_.execute_action(
    #     action="click",
    #     x=791 / screenshot.width, y=192 / screenshot.height,
    #     step_instruction="close Settings dialog"
    # )
    # wait_ui_ready(collector_=collector_, description="wait Settings closed",
    #               use_region=False, seconds=2.0)

    # # 回到正常 Scan Image 视图
    # collector_.execute_action(
    #     action="click",
    #     x=637 / screenshot.width, y=186 / screenshot.height,
    #     step_instruction="return to Scan Image view"
    # )
    # wait_ui_ready(collector_=collector_, description="wait Scan Image ready",
    #               use_region=False, seconds=2.0)

    logger.info("[EBSD] scan_new_site complete")


def optimize_pattern(collector_: TrajectoryCollector, logger: Logger, collect_bkg):
    """
    Phase 2 - Optimize Pattern:
    切换到 Optimize Pattern → Position Beam ON → OFF → 切换到 Optimize Solver
    """
    screenshot = collector_.last_screenshot

    # 切换到 Optimize Pattern tab
    collector_.execute_action(
        action="click",
        x=488 / screenshot.width, y=101 / screenshot.height,
        step_instruction="click Optimize Pattern tab"
    )
    wait_ui_ready(collector_=collector_, description="wait Optimize Pattern panel ready",
                  use_region=False, seconds=3.0)

    # CENTER
    collector_.execute_action(
        action="click",
        x=356 / screenshot.width, y=177 / screenshot.height,
        step_instruction="CENTER"
    )
    wait = wait_ui_ready(collector_=collector_, description="wait CENTER OK",
                      use_region=False, use_pixel=True,
                      region_left=393/screenshot.width, region_top=180/screenshot.height,
                      compare_pixel=(77, 159, 127), wait_for_stable=True,
                      interval=1, seconds=10.0)
    logger.info(f"[EBSD] wait CENTER OK = {wait}")

    # Settings Auto Background
    if collect_bkg:
        screenshot = collector_.get_observation()
        left, top, right, bottom = (6 / screenshot.width, 50 / screenshot.height,
                                    1586 / screenshot.width, 986 / screenshot.height)
        coord_result = ocr_find_coord(screenshot, (left, top, right, bottom), 'settings')
        collector_.execute_action(
            action="click",
            x=(coord_result[0] or 1270) / screenshot.width, y=(coord_result[1] or 181) / screenshot.height,
            step_instruction="Open Setting"
        )
        wait_ui_ready(collector_=collector_, description="wait Open Setting",
                      use_region=False, seconds=1.0)
        screenshot = collector_.get_observation()
        left, top, right, bottom = (1234 / screenshot.width, 200 / screenshot.height,
                                    1490 / screenshot.width, 450 / screenshot.height)
        coord_result = ocr_find_coord(screenshot, (left, top, right, bottom), 'setup')
        collector_.execute_action(
            action="click",
            x=(coord_result[0] or 1426) / screenshot.width, y=(coord_result[1] or 305) / screenshot.height,
            step_instruction="Setting->Setup"
        )
        wait_ui_ready(collector_=collector_, description="wait Setting->Setup",
                      use_region=False, seconds=1.0)
        screenshot = collector_.get_observation()
        left, top, right, bottom = (466 / screenshot.width, 241 / screenshot.height,
                                    1224 / screenshot.width, 840 / screenshot.height)
        coord_result = ocr_find_coord(screenshot, (left, top, right, bottom), 'collect')
        logger.info(f"Find Collect button coordinate = {coord_result}")
        collector_.execute_action(
            action="click",
            x=(coord_result[0] or 935) / screenshot.width, y=(coord_result[1] or 403) / screenshot.height,
            step_instruction="Collect background"
        )
        wait = wait_ui_ready(collector_=collector_, description="wait Collect background OK",
                          use_region=False, use_pixel=True,
                          region_left=242/screenshot.width, region_top=674/screenshot.height,
                          compare_pixel=(54, 108, 154), wait_for_stable=True,
                          interval=1, seconds=20.0)
        logger.info(f"[EBSD] wait Collect background OK = {wait}")
        if wait and coord_result[0] and coord_result[1]:
            collector_.execute_action(
                action="hotkey",
                content='["alt","f4"]',
                step_instruction="Close collect window"
            )

    # 选取几个点判断当前衍射花样质量是否足够好
    fail_cnt = 0
    check_list = [(297, 266), (444, 264), (604, 264), (284, 360), (457, 365), (617, 376), (285, 489), (433, 502), (586, 497)]
    for check_coord in check_list:
        collector_.execute_action(
            action="click",
            x=check_coord[0] / screenshot.width, y=check_coord[1] / screenshot.height,
            step_instruction="Check pattern quality"
        )
        wait = wait_ui_ready(collector_=collector_, description="wait pattern quality acquire",
                          use_region=False, use_pixel=True,
                          region_left=291/screenshot.width, region_top=182/screenshot.height,
                          compare_pixel=(157, 61, 61), wait_for_stable=True,
                          interval=1, seconds=10.0)
        logger.info(f"[EBSD] wait pattern quality acquire OK = {wait}")
        try_cnt = 0
        while try_cnt < 5:
            screenshot = collector_.get_observation()
            left, top, right, bottom = (932 / screenshot.width, 887 / screenshot.height,
                                        975 / screenshot.width, 905 / screenshot.height)
            ocr_result = ocr_recognize(screenshot, (left, top, right, bottom)).lower().replace('o', '0')
            logger.info(f"pattern quality ocr result is {ocr_result}")
            try:
                ocr_result = float(ocr_result)
            except ValueError:
                ocr_result = 500
            finally:
                if ocr_result < 400:
                    try_cnt = try_cnt + 1
                else:
                    break
        if ocr_result < 400:
            fail_cnt = fail_cnt + 1
    if fail_cnt / len(check_list) > 0.2:
        screenshot = collector_.get_observation()
        left, top, right, bottom = (68 / screenshot.width, 160 / screenshot.height,
                                    500 / screenshot.width, 200 / screenshot.height)
        coord_result = ocr_find_coord(screenshot, (left, top, right, bottom), 'off')
        logger.info(f"Find OFF button coordinate = {coord_result}")
        collector_.execute_action(
            action="click",
            x=(coord_result[0] or 275) / screenshot.width, y=(coord_result[1] or 181) / screenshot.height,
            step_instruction="OFF"
        )
        raise Exception("Pattern quality is too low!")

    # Restore Default
    collector_.execute_action(
        action="click",
        x=328 / screenshot.width, y=694 / screenshot.height,
        step_instruction="Restore Default"
    )
    wait = wait_ui_ready(collector_=collector_, description="wait Restore Default OK",
                      use_region=False, use_pixel=True,
                      region_left=242/screenshot.width, region_top=674/screenshot.height,
                      compare_pixel=(54, 108, 154), wait_for_stable=True,
                      interval=1, seconds=10.0)
    logger.info(f"[EBSD] wait Restore Default OK = {wait}") 

    logger.info("[EBSD] optimize_pattern complete")


def optimize_solver(collector_: TrajectoryCollector, logger: Logger):
    """
    Phase 3 - Optimize Solver:
    选择标定结果 → Solution Refinement Accept → 切换到 Acquire Map Data
    """
    screenshot = collector_.last_screenshot

    # 切换到 Optimize Solver tab
    collector_.execute_action(
        action="click",
        x=578 / screenshot.width, y=100 / screenshot.height,
        step_instruction="click Optimize Solver tab"
    )
    wait_ui_ready(collector_=collector_, description="wait Optimize Solver ready",
                  use_region=False, seconds=3.0)

    # Solutions 列表中选择第一个标定结果
    collector_.execute_action(
        action="click",
        x=1560 / screenshot.width, y=643 / screenshot.height,
        step_instruction="select auto-indexed solution"
    )
    wait_ui_ready(collector_=collector_, description="wait solution selected",
                  use_region=False, seconds=2.0)

    # Solution Refinement 弹窗 → 点击 Accept
    screenshot = collector_.get_observation()
    left, top, right, bottom = (466 / screenshot.width, 241 / screenshot.height,
                                1224 / screenshot.width, 840 / screenshot.height)
    coord_result = ocr_find_coord(screenshot, (left, top, right, bottom), 'Accept')
    logger.info(f"Find Accept button coordinate = {coord_result}")
    collector_.execute_action(
        action="click",
        x=(coord_result[0] or 951) / screenshot.width, y=(coord_result[1] or 737) / screenshot.height,
        step_instruction="click Accept in Solution Refinement"
    )
    # collector_.execute_action(
    #     action="press",
    #     content='"ESC"',
    #     step_instruction="press ESC to Accept in Solution Refinement"
    # )
    wait_ui_ready(collector_=collector_, description="wait refinement accepted",
                  use_region=False, seconds=2.0)
    logger.info("[EBSD] Solution Refinement accepted")

    logger.info("[EBSD] optimize_solver complete")


def acquire_ebsd_map(collector_: TrajectoryCollector, logger: Logger, step_str):
    """
    Phase 4 - Acquire Map Data:
    打开 Settings 确认 Step Size → START → 等待采集完成
    """
    screenshot = collector_.last_screenshot

    # 切换到 Acquire Map Data tab
    collector_.execute_action(
        action="click",
        x=633 / screenshot.width, y=104 / screenshot.height,
        step_instruction="click Acquire Map Data tab"
    )
    wait_ui_ready(collector_=collector_, description="wait Acquire Map Data panel ready",
                  use_region=False, seconds=2.0)

    # 打开 EBSD Acquire Map Data Settings
    collector_.execute_action(
        action="click",
        x=923 / screenshot.width, y=193 / screenshot.height,
        step_instruction="open EBSD Acquire Map Data Settings"
    )
    wait_ui_ready(collector_=collector_, description="wait Settings dialog open",
                  use_region=False, seconds=1.0)

    # Input step size to 1
    if step_str:
        collector_.execute_action(
            action="click",
            x=1165 / screenshot.width, y=289 / screenshot.height,
            step_instruction=f"Input step size to {step_str}"
        )
        for c in step_str:
            collector_.execute_action(
                action="press",
                content=f'"{c}"',
                step_instruction=f"Input step size: {c}"
            )

    # 确认 Step Size 后关闭 Settings
    collector_.execute_action(
        action="click",
        x=1205 / screenshot.width, y=222 / screenshot.height,
        step_instruction="confirm step size and close Settings"
    )
    wait_ui_ready(collector_=collector_, description="wait Settings closed",
                  use_region=False, seconds=1.0)

    # 点击 START 开始 EBSD map 采集
    collector_.execute_action(
        action="click",
        x=678 / screenshot.width, y=188 / screenshot.height,
        step_instruction="[EBSD|Acquire Map Data] START"
    )
    wait = wait_ui_ready(collector_=collector_, description="wait [Acquire Map Data]->START",
                      use_region=False, use_pixel=True,
                      region_left=861/screenshot.width, region_top=188/screenshot.height,
                      compare_pixel=(157, 60, 60), wait_for_stable=True,
                      interval=2, seconds=10.0)
    logger.info(f"[EBSD] wait [Acquire Map Data]->START OK = {wait}")

    logger.info("[EBSD] acquire_ebsd_map complete")


def export_map_result(collector_: TrajectoryCollector, logger: Logger, step_float: float):
    """
    Phase 5 - Construct Maps:
    滚动浏览全部 Map 结果 → 右键 IPF Y Color → Export
    """
    screenshot = collector_.last_screenshot

    # 切换到 Construct Maps
    collector_.execute_action(
        action="click",
        x=740 / screenshot.width, y=120 / screenshot.height,
        step_instruction="click Construct Maps"
    )
    wait = wait_ui_ready(
        collector_=collector_,
        description="wait Construct Maps panel ready",
        use_region=True,
        use_sem_region=True,
        wait_for_stable=False,
        seconds=10.0,
        interval=1,
    )
    logger.info(f"[EBSD] wait change to Construct Maps panel OK = {wait}")

    # View Phase Statistic
    collector_.execute_action(
        action="click",
        x=436 / screenshot.width, y=637 / screenshot.height,
        step_instruction="click [Construct Maps] Phase Statistic"
    )

    # Wait EBSD done
    wait = wait_ui_ready(
        collector_=collector_,
        description="Wait EBSD acquire finish",
        use_region=True,
        use_sem_region=False,
        wait_for_stable=True,
        similarity_threshold=0.99,
        region_left=688 / screenshot.width,
        region_top=226 / screenshot.height,
        region_right=1123 / screenshot.width,
        region_bottom=554 / screenshot.height,
        seconds=1200.0,
        interval=20 / step_float,
    )
    if wait:
        logger.info(f"[EBSD] acquire_ebsd_map complete")
        return

    ebsd_prev = collector_.get_observation()
    cnt = 0
    while cnt < 600:
        time_sleep(5)
        # # 向下滚动浏览各 Map 面板
        # prev = collector_.get_observation()
        # for _ in range(10):
        #     collector_.execute_action(
        #         action="scroll",
        #         x=1457 / screenshot.width, y=806 / screenshot.height,
        #         content=str(int(2 * SCROLL_UNIT)),
        #         step_instruction="scroll down Construct Maps panel"
        #     )
        #     time_sleep(1)
        #     curr = collector_.get_observation()
        #     collector_.last_screenshot = curr
        #     result = detect_region_change(
        #         prev_img=prev, curr_img=curr,
        #         region=(1569 / screenshot.width, 742 / screenshot.height,
        #                 1604 / screenshot.width, 926 / screenshot.height)
        #     )
        #     if not result.changed:
        #         break
        #     prev = curr

        # # 向上滚动回顶部
        # prev = collector_.get_observation()
        # for _ in range(10):
        #     collector_.execute_action(
        #         action="scroll",
        #         x=881 / screenshot.width, y=625 / screenshot.height,
        #         content=str(int(-2 * SCROLL_UNIT)),
        #         step_instruction="scroll up Construct Maps panel"
        #     )
        #     time_sleep(1)
        #     curr = collector_.get_observation()
        #     collector_.last_screenshot = curr
        #     result = detect_region_change(
        #         prev_img=prev, curr_img=curr,
        #         region=(1569 / screenshot.width, 742 / screenshot.height,
        #                 1604 / screenshot.width, 926 / screenshot.height)
        #     )
        #     if not result.changed:
        #         break
        #     else:
        #         prev = curr
        ebsd_curr = collector_.get_observation()
        result = detect_region_change(
            prev_img=ebsd_prev, curr_img=ebsd_curr,
            region=(688 / screenshot.width, 226 / screenshot.height,
                    973 / screenshot.width, 439 / screenshot.height)
        )
        if not result.changed:
            break
        else:
            ebsd_prev = ebsd_curr
            cnt = cnt + 1

    # 滚动结束后更新截图
    screenshot = collector_.last_screenshot

    # # 右键点击 IPF Y Color 图弹出上下文菜单
    # collector_.execute_action(
    #     action="right_click",
    #     x=822 / screenshot.width, y=532 / screenshot.height,
    #     step_instruction="right-click IPF Y Color map"
    # )
    # wait_ui_ready(collector_=collector_, description="wait context menu open",
    #               use_region=False, seconds=1.0)
    #
    # # 点击 Export 导出结果
    # collector_.execute_action(
    #     action="click",
    #     x=879 / screenshot.width, y=543 / screenshot.height,
    #     step_instruction="click Export"
    # )
    # wait_ui_ready(collector_=collector_, description="wait export complete",
    #               use_region=False, seconds=3.0)

    logger.info("[EBSD] export_map_result complete")


def get_capture_num():
    while True:
        # 核心弹窗：输入框+OK/Cancel按钮（模拟三个功能按钮+输入框）
        user_input = pyautogui.prompt(
            text="请输入EBSD测试的次数",
            title="测试次数设置",
            default="1"
        )

        # 用户点击Cancel/关闭弹窗
        if user_input is None:
            pyautogui.alert(text="设置测试次数不可被取消", title="提示")
            continue
        else:
            try:
                return int(user_input)
            except ValueError:
                pyautogui.alert(
                    text=f"'{user_input}'不是合法数字！请输入整数",
                    title="输入错误"
                )
                continue


def get_magnification_config():
    """
    单个PyAutoGUI弹窗实现：自动/高倍镜/低倍镜选择 + 放大倍数输入
    :return: 字典（type:类型, value:倍数），取消则返回None
    """
    # 弹窗提示文本（清晰说明操作规则）
    prompt_text = "请选输入放大倍数"

    # 循环获取有效输入
    while True:
        # 核心弹窗：输入框+OK/Cancel按钮（模拟三个功能按钮+输入框）
        user_input = pyautogui.prompt(
            text=prompt_text,
            title="放大倍数设置",
            default="500"  # 默认自动模式
        )

        # 用户点击Cancel/关闭弹窗
        if user_input is None:
            pyautogui.alert(text="输入放大倍数不可被取消", title="提示")
            continue

        # 清理输入（去空格、转小写，兼容大小写输入）
        user_input = user_input.strip().lower()
        if not user_input:
            pyautogui.alert(text="输入不能为空！请按提示格式输入", title="输入错误")
            continue

        # ========== 解析输入内容 ==========
        if re.match(r"^[0-9]+(\.[0-9]+)?$", user_input):
            # 自动转换为int/float
            magnification = float(user_input) if "." in user_input else int(user_input)
            return int(magnification)
        else:
            error_mag = user_input
            pyautogui.alert(
                text=f"倍数'{error_mag}'不是合法数字！请输入整数/浮点数",
                title="输入错误"
            )
            continue


# ==================== Main ====================

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no_alert", action='store_true', default=False, help="通过命令行参数的形式开启自动化扫描,此时不弹出警示框")
    parser.add_argument("--detector_is_inserted", action='store_true', default=False, help="电子束是否已经打开并完成校准")
    parser.add_argument("--capture_num", type=int, default=1, help="配置本次共需拍摄的图像张数")
    parser.add_argument("--mag", type=int, default=500, help="配置扫描需要的放大倍数")
    args = parser.parse_args()

    collector_sigma560 = create_collector(
        root_dir="./save_human_data_EBSD",
        server_path=DESKTOPS["All_Screen"],
        application="Sigma560",
        query="Sigma560 EBSD acquisition",
        username="auto_user_EBSD",
    )
    collector_aztec = create_collector(
        root_dir="./save_human_data_EBSD",
        server_path=DESKTOPS['AZtec_All_Screen'],
        application="AZtec",
        query="AZtec EBSD acquisition",
        username="auto_user_EBSD",
    )

    logger.info("=" * 50)
    logger.info("Start Acquisition: Sigma560 EBSD on sample")
    logger.info("=" * 50)

    try:
        screenshot_tmp = collector_sigma560.get_observation()
        collector_sigma560.last_screenshot = screenshot_tmp
        screenshot_tmp = collector_aztec.get_observation()
        collector_aztec.last_screenshot = screenshot_tmp

        if args.no_alert:
            capture_num = args.capture_num
            mag = args.mag
        else:
            pyautogui.alert(
                text="1. Sigma560 SmartSEM和Oxford AZtec 已打开并处于 EBSD 模式\n"
                     "2. 样品台已倾斜至 70°\n"
                     "3. 样品需要做EBSD的测试面已经找到\n"
                     "4. 现有 Project 已打开（Specimen 已创建）\n"
                     "5. 运行过程中按 ESC 可触发停止信号",
                title="运行前请确认如下条件已经满足",
                button="已满足可继续运行"
            )

            # TODO: 操作Sigma560主机完成电子束打开，以及加速电压、束流粗细、光阑选择、消像散参数配置
            # TODO: 工作距离、增益与亮度、对比度、聚焦、找样品
            capture_num = get_capture_num()
            mag = get_magnification_config()
            resp = pyautogui.confirm(
                text='请确认当前EBSD探头状态',
                title='探头状态',
                buttons=['EBSD探头已进入', 'EBSD探头未进入(当前不支持此选项)']
            )
            time.sleep(2)
            if resp == 'EBSD探头未进入':
                raise Exception('Unsupported SEM brightness magnification stigmator focus adjust now!')
            else:
                args.detector_is_inserted = True
        if not args.detector_is_inserted:
            ebsd_detector_ctl(collector_=collector_aztec,logger=logger,opt='insert')
            # TODO: SEM切到TV，调整亮度对比度、放大倍数（具体倍数和样品的晶粒大小有关系）、像散和聚焦
            # TODO: SEM动态聚焦让除了中间对焦清晰外也照顾到上下两个面的聚焦
        sem_scan(collector_=collector_sigma560)
        sem_set_mag(collector_=collector_sigma560,logger=logger,magnification=mag)
        ebsd_map_confirm(collector_=collector_aztec)
        move_location = ()
        for i in range(capture_num):
            move_location = sem_move_sample(collector_=collector_sigma560,last_location=move_location)
            scan_new_site(collector_=collector_aztec, logger=logger,need_set_scan=i==0)
            optimize_pattern(collector_=collector_aztec, logger=logger, collect_bkg=i==0)
            optimize_solver(collector_=collector_aztec, logger=logger)
            if i == 0:
                step_str = "0.8"
                step_float = float(step_str)
            else:
                step_str = ""
            acquire_ebsd_map(collector_=collector_aztec, logger=logger, step_str=step_str)
            export_map_result(collector_=collector_aztec, logger=logger, step_float=step_float)
        sem_freeze(collector_=collector_sigma560)

    except KeyboardInterrupt as e:
        logger.info(f"\nScript terminated by ESC key: {e}")
    except Exception as e:
        sem_freeze(collector_=collector_sigma560)
        logger.info(f"❌ 运行过程中出错: {e}")
        traceback.print_exc()
        pyautogui.alert(text=f"出错原因: {e}\n详情请查看日志", title="Fail", button="Confirm")
    finally:
        collector_sigma560.end_collect()
        collector_aztec.end_collect()
        logger.info("\n" + "=" * 50)
        logger.info("轨迹采集完成！")
        logger.info(f"Sigma560数据保存路径: {collector_sigma560.trajectory_dir}")
        logger.info(f"AZtec(EBSD)数据保存路径: {collector_aztec.trajectory_dir}")
        logger.info("=" * 50)
