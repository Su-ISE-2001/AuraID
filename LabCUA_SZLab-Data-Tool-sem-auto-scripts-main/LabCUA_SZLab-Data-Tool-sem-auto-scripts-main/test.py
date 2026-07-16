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


# ==================== Main ====================

def hotkey_test(collector_: TrajectoryCollector):
    screenshot = collector_.last_screenshot
    # 切换到 图片app
    collector_.execute_action(
        action="click",
        x=500 / screenshot.width, y=500 / screenshot.height,
        step_instruction="click PICTURE"
    )
    collector_.execute_action(
        action="hotkey",
        content='["alt","f4"]',
        step_instruction="Close PICTURE"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no_alert", action='store_true', default=False, help="通过命令行参数的形式开启自动化扫描,此时不弹出警示框")
    parser.add_argument("--detector_is_inserted", action='store_true', default=False, help="电子束是否已经打开并完成校准")
    parser.add_argument("--capture_num", type=int, default=1, help="配置本次共需拍摄的图像张数")
    parser.add_argument("--mag", type=int, default=500, help="配置扫描需要的放大倍数")
    args = parser.parse_args()

    collector_sigma560 = create_collector(
        root_dir="./save_human_data_TEST",
        server_path=DESKTOPS["All_Screen"],
        application="TEST",
        query="TEST acquisition",
        username="auto_user_TEST",
    )

    logger.info("=" * 50)
    logger.info("Start Acquisition: TEST sample")
    logger.info("=" * 50)

    try:
        screenshot_tmp = collector_sigma560.get_observation()
        collector_sigma560.last_screenshot = screenshot_tmp

        if args.no_alert:
            capture_num = args.capture_num
            mag = args.mag
        else:
            pass
        hotkey_test(collector_=collector_sigma560)

    except KeyboardInterrupt as e:
        logger.info(f"\nScript terminated by ESC key: {e}")
    except Exception as e:
        logger.info(f"❌ 运行过程中出错: {e}")
        traceback.print_exc()
        pyautogui.alert(text=f"出错原因: {e}\n详情请查看日志", title="Fail", button="Confirm")
    finally:
        collector_sigma560.end_collect()
        logger.info("\n" + "=" * 50)
        logger.info("轨迹采集完成！")
        logger.info(f"Sigma560数据保存路径: {collector_sigma560.trajectory_dir}")
        logger.info("=" * 50)
