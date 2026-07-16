"""
SU8600 automated trajectory acquisition script for powder sample
"""
import argparse
import os
import time
import traceback
from pathlib import Path

import pyautogui
import re
import su8600.function_modules
from trajectory_collector import create_collector

import logging
from logging.handlers import RotatingFileHandler
# Create logs directory if it doesn't exist
os.makedirs('logs', exist_ok=True)
# Configure logging
log_format_8600power = logging.Formatter('%(asctime)s - %(levelname)s - [%(filename)s:%(lineno)d]: %(message)s')
# File handler with rotation
file_handler = RotatingFileHandler(
    f'logs/{Path(__file__).stem}.log',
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


def get_capture_num():
    while True:
        # 核心弹窗：输入框+OK/Cancel按钮（模拟三个功能按钮+输入框）
        user_input = pyautogui.prompt(
            text="请输入需要拍摄几张图像",
            title="拍摄张数设置",
            default="1"
        )

        # 用户点击Cancel/关闭弹窗
        if user_input is None:
            pyautogui.alert(text="设置拍摄张数不可被取消", title="提示")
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
    输入规则：
    1. 仅选类型：输入 auto / 高倍镜 / 低倍镜
    2. 选类型+输倍数：输入 高倍镜,10 或 低倍镜,20,40（多倍数用逗号分隔）
    3. 自动模式无需输入倍数（输入auto即代表自动放大）
    :return: 字典（type:类型, value:倍数），取消则返回None
    """
    # 弹窗提示文本（清晰说明操作规则）
    prompt_text = """请选输入放大倍数，支持如下：
- 自动找颗粒进行放大：auto
- 单个放大倍数拍摄：1000
- 多个放大倍数拍摄（逗号隔开）：500,1500"""

    # 循环获取有效输入
    while True:
        # 核心弹窗：输入框+OK/Cancel按钮（模拟三个功能按钮+输入框）
        user_input = pyautogui.prompt(
            text=prompt_text,
            title="放大倍数设置",
            default="auto"  # 默认自动模式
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
        # 拆分输入（按逗号分隔，兼容「仅类型」和「类型+倍数」）
        input_parts = [part.strip() for part in user_input.split(",") if part.strip()]
        if input_parts[0] == "auto":
            return [0]
        else:
            magnification_list = []
            invalid_flag = False
            for mag in input_parts:
                if re.match(r"^[0-9]+(\.[0-9]+)?$", mag):
                    # 自动转换为int/float
                    magnification_list.append(float(mag) if "." in mag else int(mag))
                else:
                    invalid_flag = True
                    error_mag = mag
                    break

            if invalid_flag:
                pyautogui.alert(
                    text=f"倍数'{error_mag}'不是合法数字！请输入整数/浮点数",
                    title="输入错误"
                )
                continue

            # 整理倍数结果列表
            return magnification_list


# ==================== Main ====================
if __name__ == "__main__":
    # Initialize configuration (use all desktops as initial connection objects)
    initial_desktop = "All_Screen"

    ROOT_DIR = "./save_human_data_mixed"
    APPLICATION = "chrome"
    QUERY = "Cross-desktop collaboration testing"
    USERNAME = "auto_user_mixed"

    need_open_software = False

    parser = argparse.ArgumentParser()
    parser.add_argument("--no_alert", action='store_true', default=False, help="通过命令行参数的形式开启自动化扫描,此时不弹出警示框")
    parser.add_argument("--beam_is_on", action='store_true', default=False, help="电子束是否已经打开并完成校准")
    parser.add_argument("--need_stig_fcs", action='store_true', default=False, help="是否每次都需要重新消像散和聚焦")
    parser.add_argument("--capture_num", type=int, default=3, help="配置本次共需拍摄的图像张数")
    parser.add_argument("--mag_times", type=str, default='auto',
                        help="配置本次拍摄所需的放大倍数(auto表示自动放大，其他数值表示放大到此倍数下拍摄，例如500或者1000)")
    args = parser.parse_args()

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
        su8600.function_modules.SEM_IMAGE_REGION = (5/screenshot.width, 134/screenshot.height, 1280/screenshot.width, 980/screenshot.height)
        diameters = []

        if need_open_software:
            su8600.function_modules.open_su8600(collector_=collector, wait_open=True)
            su8600.function_modules.stage(collector_=collector)
        if args.no_alert:
            capture_num = args.capture_num
            mag_list = [0 if i == 'auto' else int(i) for i in args.mag_times.split(",")]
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
            capture_num = get_capture_num()
            mag_list = get_magnification_config()
            resp = pyautogui.confirm(
                text='请确认当前电子束状态',
                title='电子束状态',
                buttons=['电子束已打开并完成校准', '电子束未打开需要打开并校准']
            )
            if resp == '电子束未打开需要打开并校准':
                args.beam_is_on = False
            else:
                args.beam_is_on = True
            resp = pyautogui.confirm(
                text='请确认消像散和聚焦',
                title='消像散和聚焦',
                buttons=['消像散和聚焦已经完成无需再做', '每次都需要重新消像散和聚焦']
            )
            time.sleep(2)
            if resp == '消像散和聚焦已经完成无需再做':
                args.need_stig_fcs = False
            else:
                args.need_stig_fcs = True
        if not args.beam_is_on:
            su8600.function_modules.optics_on(collector_=collector)
            su8600.function_modules.alignment(collector_=collector, beam_align=True, aperture_align=False, stig_corr_x='74', stig_corr_y='-42')
        su8600.function_modules.change_detector(collector_=collector, logger=logger, detect="LD")
        su8600.function_modules.set_scan_speed(collector_=collector, logger=logger, speed="Fast2")
        move_location = ()
        for i in range(capture_num):
            #su8600.function_modules.find_cluster(collector_=collector, dedicate_mode='auto', dither=True, use_abcc=False, need_expand=True, top_n=1)
            move_location = su8600.function_modules.random_move(collector_=collector, last_location=move_location, need_expand=True)
            curr_mouse = 'XYR'
            for mag_times in mag_list:
                if mag_times > 0:
                    su8600.function_modules.fixed_magnification(collector_=collector, logger=logger, mag_times=mag_times)
                    threshold_value = None
                else:
                    threshold_value = su8600.function_modules.find_particle_dynamic_magnification(collector_=collector, logger=logger, use_abcc=False)
                if (i == 0 and len(mag_list) == 1) or len(mag_list) > 1 or threshold_value is not None:
                    if args.need_stig_fcs:
                        su8600.function_modules.alignment(collector_=collector, beam_align=False, aperture_align=True, stig_corr_x='', stig_corr_y='')
                        scroll_cnt = su8600.function_modules.focus_particle(collector_=collector, logger=logger, threshold_value_=threshold_value, use_abcc=False, required_consecutive=1)
                        curr_mouse = 'FOCUS'
                    else:
                        scroll_cnt=0
                else:
                    pass
                pixel_scale = su8600.function_modules.capture_particle(collector_=collector, scroll_cnt_=scroll_cnt, logger=logger, need_set_dir=False)
                diameters.extend(su8600.function_modules.get_particles_diameter(collector_=collector,
                                                                                crop_region=(5/screenshot.width, 134/screenshot.height, 1222/screenshot.width, 980/screenshot.height),
                                                                                suggest_range=[2, 70], pixel_scale=pixel_scale,
                                                                                output_dir=None,logger=logger,use_close=False,mag_times=mag_times))
                su8600.function_modules.run_or_freeze(collector_=collector, curr_mouse=curr_mouse, status_to='running', need_unexpand=mag_times==mag_list[-1])
                curr_mouse = 'MOUSE'
        su8600.function_modules.save_diameters(diameters)
                

    except KeyboardInterrupt as e:
        logger.info(f"\nScript terminated by ESC key: {e}")
    except Exception as e:
        logger.info(f"❌ 运行过程中出错: {e}")
        traceback.print_exc()
        if not args.no_alert:
            pyautogui.alert(text=f"出错原因: {e}\n详情请查看日志", title="Fail", button="Confirm")
    finally:
        # 结束采集，生成一份包含以上所有步骤的日志文件
        collector.end_collect()

        logger.info("\n" + "=" * 50)
        logger.info("轨迹采集完成！")
        logger.info("说明：该轨迹包含了跨越不同桌面的连续操作序列")
        logger.info(f"数据保存路径: {collector.trajectory_dir}")
        logger.info("=" * 50)
