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
import sys
import time
import datetime
import traceback
import re
import math
from typing import Any, NamedTuple
from pathlib import Path

# ==================== TrOCR 模型检查 ====================
TROCR_REQUIRED_FILES = [
    "config.json",
    "preprocessor_config.json",
    "sentencepiece.bpe.model",
    "tokenizer_config.json",
]
TROCR_WEIGHT_FILES = ["model.safetensors", "pytorch_model.bin"]


def _is_valid_trocr_model_dir(path: Path) -> bool:
    return (
        path.is_dir()
        and all((path / name).exists() for name in TROCR_REQUIRED_FILES)
        and any((path / name).exists() for name in TROCR_WEIGHT_FILES)
    )


def _resolve_trocr_model_dir(path: Path) -> Path | None:
    path = path.expanduser()
    candidates = [
        path,
        path / "trocr-small-printed",
    ]
    for candidate in candidates:
        if _is_valid_trocr_model_dir(candidate):
            return candidate.resolve()
    return None


def check_and_setup_trocr_model():
    """检查 TrOCR 模型，如果没下载则给出指导"""
    model_env = os.getenv("OCR_TROCR_MODEL", "").strip()

    # 检查本地模型路径
    local_model_path = None
    checked_paths: list[Path] = []
    if model_env:
        env_path = Path(model_env.strip('"'))
        checked_paths.append(env_path)
        local_model_path = _resolve_trocr_model_dir(env_path)

    # 尝试常见的本地模型路径
    if local_model_path is None:
        for candidate in [
            Path(r"D:\trocr-small-printed"),
            Path.home() / "trocr-small-printed",
            Path.cwd() / "trocr-small-printed",
        ]:
            checked_paths.append(candidate)
            local_model_path = _resolve_trocr_model_dir(candidate)
            if local_model_path is not None:
                break

    if local_model_path is None:
        # 模型未下载
        print("\n❌ TrOCR 模型未找到！")
        if checked_paths:
            print("\n已检查以下路径：")
            for path in checked_paths:
                print(f"   {path}")
        print("\n请按以下步骤操作：")
        print("\n1. 运行模型下载脚本：")
        print("   python download_trocr.py")
        print("\n2. 下载完成后，设置环境变量（PowerShell）：")
        print("   $env:OCR_TROCR_MODEL = 'D:\\trocr-small-printed'")
        print("   $env:TRANSFORMERS_OFFLINE = '1'")
        print("\n3. 或者，编辑 Windows 系统环境变量，添加：")
        print("   OCR_TROCR_MODEL = D:\\trocr-small-printed")
        print("   TRANSFORMERS_OFFLINE = 1")
        print("\n然后重新启动 PowerShell 或 IDE")
        raise RuntimeError("TrOCR 模型未找到，请先下载模型")

    # 设置环境变量
    os.environ["OCR_TROCR_MODEL"] = str(local_model_path)
    os.environ["OCR_ENGINE"] = "trocr"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["OCR_ENABLE_TESSERACT_FALLBACK"] = "0"

    print(f"✓ 检测到本地 TrOCR 模型: {local_model_path}")

# 默认不再启用本地 OCR/TrOCR；读数交给 Qwen 视觉模型完成。
USE_LOCAL_OCR = os.getenv("AURAID2_USE_LOCAL_OCR", "0").strip().lower() in {
    "1",
    "true",
    "yes",
    "on",
}
if USE_LOCAL_OCR:
    check_and_setup_trocr_model()
else:
    os.environ.setdefault("OCR_ENGINE", "agent")
    print("✓ 已禁用本地 OCR/TrOCR，屏幕数值读取将由 Qwen 视觉模型判断")

import pyautogui

from trajectory_collector import create_collector, TrajectoryCollector
from trajectory_collector_local import create_local_collector
from cv_utils.img_utils import wait_until_ui_ready, wait_until_region_changed, select_sample_from_sem
from cv_utils.region_change_utils import detect_region_change
from cv_utils.alignment_utils import (
    check_sample_vs_red_line,
    check_sample_vs_red_line_vertical,
    detect_projection_sphere_top,
    detect_zeiss_projection_sample,
    draw_projection_sample_detection,
    get_red_crosshair_position,
    locate_zeiss_visual_sample,
    process_alignment_image,
    _detect_probe_sphere_center,
    _detect_red_cols_rows,
    _pick_crosshair_red_row,
    _to_bgr,
)
from zeiss_regions import ZEISS_STEP6_TARGET_REGION, ZEISS_VLC_IMAGE_REGION

from workflow_lib.agent_adjustment import (
    apply_alignment_move,
    apply_detector_move,
    apply_source_move,
    run_agent_adjustment_loop,
)
from workflow_lib.qwen_vision_agent import agent_enabled, get_collector_agent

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
    encoding="utf-8",
)
_file_handler.setFormatter(_log_formatter)
# Windows CMD 默认 cp1252，无法输出中文日志；强制 stdout/stderr 使用 UTF-8
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
_console_handler = logging.StreamHandler()
_console_handler.setFormatter(_log_formatter)

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
if not logger.handlers:
    logger.addHandler(_file_handler)
    logger.addHandler(_console_handler)


# ==================== Qwen GUI control ====================
QWEN_GUI_ACTION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["status", "x", "y", "reason", "confidence"],
    "properties": {
        "status": {"enum": ["use", "fallback", "abort", "wait"]},
        "x": {"type": "number", "minimum": 0, "maximum": 1},
        "y": {"type": "number", "minimum": 0, "maximum": 1},
        "reason": {"type": "string"},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
    },
}


QWEN_SCREEN_VALUE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["status", "raw_text", "value", "unit", "reason", "confidence"],
    "properties": {
        "status": {"enum": ["read", "unreadable", "not_visible", "ambiguous"]},
        "raw_text": {"type": "string"},
        "value": {"type": ["string", "number", "null"]},
        "unit": {"type": ["string", "null"]},
        "reason": {"type": "string"},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
    },
}


CRITICAL_GUI_ACTION_KEYWORDS = (
    "开始扫描",
    "Start scan",
    "Start Scan",
    "start scan",
    "关闭当前视频",
    "停止当前视频",
    "点击拍摄",
    "单张采集",
    "相机图标",
    "曝光时间输入框",
    "Apply Current Reference",
    "点击 Apply",
    "输入2001",
    "修改2001",
    "投影数",
    "Projections",
)


def qwen_gui_control_enabled() -> bool:
    """是否让 Qwen 接管普通 GUI 点击/双击坐标确认。"""
    flag = os.getenv("AURAID2_QWEN_GUI_CONTROL_ENABLED", "1").strip().lower()
    if flag in {"0", "false", "no", "off"}:
        return False
    return agent_enabled()


def _sanitize_agent_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_") or "screen_read"


def _is_critical_gui_action(step_instruction: str) -> bool:
    return any(keyword in step_instruction for keyword in CRITICAL_GUI_ACTION_KEYWORDS)


def _qwen_gui_should_skip_correction(step_instruction: str) -> bool:
    """Use exact calibrated coordinates for tightly packed or legacy fixed clicks."""
    text = step_instruction.lower()
    detector_arrow = "detector" in text and ("左移" in step_instruction or "右移" in step_instruction)
    step8_fixed_sequence = "第八步固定标定点击序列" in step_instruction
    step4_alignment_motor = "第四步：Agent 对中" in step_instruction
    single_capture = any(
        keyword in step_instruction
        for keyword in ("点击拍摄", "单张采集", "相机图标")
    )
    exposure_input = "曝光时间输入框" in step_instruction or "Exposure/曝光时间输入框" in step_instruction
    cv_sample_double_click = any(
        keyword in step_instruction
        for keyword in ("双击投影样品", "双击CV质心", "按人工点击位置双击")
    )
    if (
        detector_arrow
        or step8_fixed_sequence
        or step4_alignment_motor
        or single_capture
        or exposure_input
        or cv_sample_double_click
    ):
        return True
    return False


def _crop_normalized_region(image: Any, region: tuple[float, float, float, float]) -> Any | None:
    """按归一化区域裁剪截图；失败时返回 None，仍让模型看整图。"""
    try:
        width, height = image.size
        left, top, right, bottom = region
        box = (
            max(0, min(width, int(round(left * width)))),
            max(0, min(height, int(round(top * height)))),
            max(0, min(width, int(round(right * width)))),
            max(0, min(height, int(round(bottom * height)))),
        )
        if box[2] <= box[0] or box[3] <= box[1]:
            return None
        return image.crop(box)
    except Exception:
        return None


def qwen_read_screen_region(
    collector_: TrajectoryCollector,
    *,
    name: str,
    label: str,
    region: tuple[float, float, float, float],
    expected: str,
    unit_hint: str = "",
    instruction: str = "",
) -> tuple[str, Any | None]:
    """
    让 Qwen 直接观察屏幕区域读数，替代本地 OCR。

    返回 (combined_text, decision)。combined_text 会拼接模型读到的 raw_text/value/unit，
    便于继续复用原有数值解析和安全判断逻辑。
    """
    if not agent_enabled():
        logger.warning(f"[Qwen读屏] {label}: Agent 未启用，无法读取屏幕区域")
        return "", None

    screenshot = collector_.get_observation()
    collector_.last_screenshot = screenshot
    crop = _crop_normalized_region(screenshot, region)
    images = [screenshot]
    if crop is not None:
        images.append(crop)

    counter = int(getattr(collector_, "_qwen_screen_read_counter", 0)) + 1
    setattr(collector_, "_qwen_screen_read_counter", counter)
    call_name = f"{_sanitize_agent_name(name)}_{counter:04d}"

    try:
        decision = get_collector_agent(collector_).perceive(
            name=call_name,
            prompt="prompts/read_screen_value.md",
            images=images,
            inputs={
                "label": label,
                "region_normalized": region,
                "expected": expected,
                "unit_hint": unit_hint,
                "instruction": instruction,
                "image_order": [
                    "image_1_full_screenshot",
                    "image_2_target_region_crop" if crop is not None else "no_crop_available",
                ],
            },
            schema=QWEN_SCREEN_VALUE_SCHEMA,
        )
    except Exception as exc:
        logger.warning(f"[Qwen读屏] {label}: 模型读取失败: {exc}")
        save_debug_screenshot(
            collector_,
            f"{_sanitize_agent_name(name)}_model_read_failed",
            label,
            extra_info=f"error={exc}\nregion={region}\nexpected={expected}\n",
        )
        return "", None

    raw_text = str(getattr(decision, "raw_text", "") or "")
    value = getattr(decision, "value", None)
    unit = getattr(decision, "unit", None)
    status = str(getattr(decision, "status", ""))
    confidence = getattr(decision, "confidence", None)
    pieces = [raw_text]
    if value not in (None, ""):
        pieces.append(str(value))
    if unit not in (None, ""):
        pieces.append(str(unit))
    combined = " ".join(part for part in pieces if part).strip()
    logger.info(
        f"[Qwen读屏] {label}: status={status}, text='{combined}', "
        f"confidence={confidence}, reason={getattr(decision, 'reason', '')}"
    )
    save_debug_screenshot(
        collector_,
        f"{_sanitize_agent_name(name)}_model_read",
        label,
        extra_info=(
            f"status={status}\n"
            f"raw_text={raw_text}\n"
            f"value={value}\n"
            f"unit={unit}\n"
            f"confidence={confidence}\n"
            f"region={region}\n"
            f"expected={expected}\n"
            f"reason={getattr(decision, 'reason', '')}\n"
        ),
    )
    if status != "read":
        return "", decision
    return combined, decision


def install_qwen_gui_control_on_collector(collector_: TrajectoryCollector) -> None:
    """
    在 collector 层拦截 click/doubleClick：
    截图 -> Qwen 判断/修正坐标 -> 执行动作。模型不确定时回退到原坐标。
    """
    if getattr(collector_, "_qwen_gui_control_installed", False):
        return
    if not qwen_gui_control_enabled():
        logger.info("[Qwen GUI] 未启用普通点击接管，仅保留已有 Agent 闭环")
        return

    original_execute_action = collector_.execute_action
    setattr(collector_, "_qwen_gui_control_installed", True)
    setattr(collector_, "_qwen_gui_control_original_execute_action", original_execute_action)
    setattr(collector_, "_qwen_gui_control_call_index", 0)

    def _qwen_execute_action(*args, **kwargs):
        action = kwargs.get("action")
        if action is None and args:
            action = args[0]
        if action not in {"click", "doubleClick"}:
            return original_execute_action(*args, **kwargs)
        if "x" not in kwargs or "y" not in kwargs:
            return original_execute_action(*args, **kwargs)
        if getattr(collector_, "_qwen_gui_control_busy", False):
            return original_execute_action(*args, **kwargs)

        original_x = float(kwargs["x"])
        original_y = float(kwargs["y"])
        if not (0.0 <= original_x <= 1.0 and 0.0 <= original_y <= 1.0):
            return original_execute_action(*args, **kwargs)

        step_instruction = str(kwargs.get("step_instruction", ""))
        if _qwen_gui_should_skip_correction(step_instruction):
            logger.info(
                f"[Qwen GUI] 跳过坐标接管，使用标定坐标 action={action}, "
                f"x={original_x:.4f}, y={original_y:.4f}, step={step_instruction}"
            )
            return original_execute_action(*args, **kwargs)

        is_critical_action = _is_critical_gui_action(step_instruction)
        max_correction = float(os.getenv("AURAID2_QWEN_GUI_MAX_CORRECTION_NORM", "0.15"))
        min_confidence = float(os.getenv("AURAID2_QWEN_GUI_MIN_CONFIDENCE", "0.55"))
        allow_large = os.getenv("AURAID2_QWEN_GUI_ALLOW_LARGE_CORRECTION", "0").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }
        abort_on_unsafe = os.getenv("AURAID2_QWEN_GUI_ABORT_ON_UNSAFE", "1").strip().lower() not in {
            "0",
            "false",
            "no",
            "off",
        }

        try:
            setattr(collector_, "_qwen_gui_control_busy", True)
            screenshot = collector_.get_observation()
            collector_.last_screenshot = screenshot
            call_index = int(getattr(collector_, "_qwen_gui_control_call_index", 0)) + 1
            setattr(collector_, "_qwen_gui_control_call_index", call_index)
            agent = get_collector_agent(collector_)
            decision = agent.perceive(
                name=f"qwen_gui_action_{call_index:04d}",
                prompt="prompts/gui_action.md",
                images=[screenshot],
                inputs={
                    "action": action,
                    "step_instruction": step_instruction,
                    "original_x": original_x,
                    "original_y": original_y,
                    "coordinate_system": "normalized_screen_xy_0_to_1",
                    "max_correction_norm": max_correction,
                    "min_confidence": min_confidence,
                    "screen_size": {
                        "width": getattr(screenshot, "width", None),
                        "height": getattr(screenshot, "height", None),
                    },
                },
                schema=QWEN_GUI_ACTION_SCHEMA,
            )
            status = str(getattr(decision, "status", "fallback")).lower()
            confidence = float(getattr(decision, "confidence", 0.0) or 0.0)
            if status == "abort" and abort_on_unsafe:
                raise RuntimeError(f"[Qwen GUI] 模型判定当前动作不安全: {decision.reason}")
            if status != "use" or confidence < min_confidence:
                if is_critical_action:
                    raise RuntimeError(
                        f"[Qwen GUI] 关键动作未确认，已停止而不是回退原坐标: "
                        f"action={action}, step={step_instruction}, status={status}, "
                        f"confidence={confidence:.2f}, reason={getattr(decision, 'reason', '')}"
                    )
                logger.info(
                    f"[Qwen GUI] 回退原坐标 action={action}, x={original_x:.4f}, y={original_y:.4f}, "
                    f"confidence={confidence:.2f}, reason={getattr(decision, 'reason', '')}"
                )
                return original_execute_action(*args, **kwargs)

            qwen_x = min(1.0, max(0.0, float(getattr(decision, "x"))))
            qwen_y = min(1.0, max(0.0, float(getattr(decision, "y"))))
            correction = ((qwen_x - original_x) ** 2 + (qwen_y - original_y) ** 2) ** 0.5
            if correction > max_correction and not allow_large:
                if is_critical_action:
                    raise RuntimeError(
                        f"[Qwen GUI] 关键动作需要过大坐标修正，已停止: "
                        f"({original_x:.4f},{original_y:.4f}) -> ({qwen_x:.4f},{qwen_y:.4f}), "
                        f"delta={correction:.4f}, reason={getattr(decision, 'reason', '')}"
                    )
                logger.warning(
                    f"[Qwen GUI] 修正幅度过大，回退原坐标: "
                    f"({original_x:.4f},{original_y:.4f}) -> ({qwen_x:.4f},{qwen_y:.4f}), "
                    f"delta={correction:.4f}, reason={getattr(decision, 'reason', '')}"
                )
                return original_execute_action(*args, **kwargs)

            kwargs = dict(kwargs)
            kwargs["x"] = qwen_x
            kwargs["y"] = qwen_y
            kwargs["step_instruction"] = (
                f"{step_instruction} [Qwen坐标: {original_x:.4f},{original_y:.4f}"
                f" -> {qwen_x:.4f},{qwen_y:.4f}]"
            )
            logger.info(
                f"[Qwen GUI] 接管 {action}: ({original_x:.4f},{original_y:.4f}) "
                f"-> ({qwen_x:.4f},{qwen_y:.4f}), confidence={confidence:.2f}, "
                f"reason={getattr(decision, 'reason', '')}"
            )
            return original_execute_action(*args, **kwargs)
        except Exception as exc:
            if abort_on_unsafe and str(exc).startswith("[Qwen GUI]"):
                raise
            logger.warning(f"[Qwen GUI] 坐标接管失败，回退原动作: {exc}")
            return original_execute_action(*args, **kwargs)
        finally:
            setattr(collector_, "_qwen_gui_control_busy", False)

    collector_.execute_action = _qwen_execute_action
    logger.info("[Qwen GUI] 已启用：普通 click/doubleClick 将先由 Qwen 看图确认坐标")

# ==================== Desktop configuration ====================
# 是否在本机直接操作（True=无需 desktop_backend，False=需先启动 desktop_backend 服务）
USE_LOCAL_MODE = True

# 单显示屏配置：仅当 USE_LOCAL_MODE=False 时使用
# Format: "alias": "http://IP:PORT"
DESKTOPS = {
    "Main_Screen": "http://127.0.0.1:8001",
}

CURR_DIR = os.path.dirname(os.path.abspath(__file__))

# 在 ZEISS Scout-and-Scan 中的主成像/预览区域（占位，运行时会根据首帧截图更新）
SEM_IMAGE_REGION = ZEISS_VLC_IMAGE_REGION

# 你“选定的矩形 ROI 区域”（用于判断画面是否稳定不再变化、第五步样品对齐检测）
# 格式：(left, top, right, bottom) 归一化坐标，范围 0~1
# TODO: 用你的选区坐标替换
SELECTED_ROI_REGION: tuple[float, float, float, float] = SEM_IMAGE_REGION

# ==================== 步骤用途总览（与主流程 step1~step22 对应） ====================
#
# 粉末 CT 自动流程：在 Scout-and-Scan 中完成双视角对中 → 运动/光学参数 → 物镜与滤片
# → 参考与单张采集 → 扫描参数界面，最后调用 run_single_powder_scan 启动 3D 扫描。
#
# ── 软件与路径（step 1–3）────────────────────────────────────────────────────
# 第1步  step1_first_operation
#   可选：从桌面打开 ZEISS Xradia Versa / Scout-and-Scan 主窗口。
#
# 第2步  step2_set_output_directory
#   填写输出目录 OUTPUT_DIR；命名输入框写入「YYYYMMDD-扫描序号」。
#
# 第3步  step3_plus_and_next
#   点击「+」新建/加载流程，再点「前进/Next」进入样品准备界面。
#
# ── 视觉对中（step 4–7b，0° 与 -90°）──────────────────────────────────────────
# 第4步  step4_zoom_in_four_times
#   VLC 预览连点 4 次放大 → 微调 Z 距离 → CV 检测样品与红色横线，Y 轴按钮上下对中。
#
# 第5步  step5_align_sample_to_red_line
#   0° 视角：点击 0° 旋钮 → 等画面稳定 → CV 检测样品与红色竖线，Sample Z 左右按钮迭代对齐。
#
# 第6步  step6_rotate_view_90
#   点击 -90° 旋钮；可选在右侧预览窗 CV 定位并点击样品（胶水上方最上颗粒）。
#
# 第7步  step7_align_sample_after_rotate
#   -90° 视角：CV 检测样品与竖线，Sample X 左右按钮迭代对齐（含探针验证防 overshoot）。
#
# 第7b步 step7b_verify_center_at_0_and_90
#   依次回到 0°、-90° 复验对中；若偏移则各再调一轮，保证双视角一致。
#
# ── 经验参数与视场（step 8–14）────────────────────────────────────────────────
# 第8步  step8_set_experience_params
#   点击 4 个经验参数位 → 输入 80 / 10 → 应用；轮询 STEP8 四个指示区全变绿后进入下一页。
#
# 第9步  step9_click_then_double_click_sample_center
#   点击 Side View、Single Image 和预览图标，等待 STEP9 裁剪区画面稳定。
#
# 第10步 step10_input_90_and_center_sample
#   Motion Controller：Sample theta 0°/-90° 双视角闭环对中；
#   对中完成后 Source 输入 -30 → OCR 末两位 30 → step size=1 → 右移 10 次到 -20mm。
#   第十五步不再输入 Source -20。
#
# 第11步 step11_confirm_and_set_1
#   旧流程：指定输入框回车确认，另一输入框改为 1。当前主流程已跳过。
#
# 第12步 step12_adjust_until_sample_25pct
#   旧流程：反复点击调节钮使样品占比 ≥25%。当前主流程已跳过；
#   第10步 Source 到 -20 后进入第13-15步倍镜循环。
#
# 第13步 step13_click_sequence
#   固定 5 次点击序列（含物镜/界面切换，中间需等待镜头切换稳定）。
#
# 第14步 step14_input_100_and_adjust_until_clear（保留旧函数名，实际不再输入 100）
#   仅在切换倍镜后执行。由模型观察 Side View 是否清晰、样品边界是否完整可辨。
#   未达标则调节 detector（step size 由模型根据画面决定）；
#   达标后直接完成第十四步，不再读取或调节 Pixel size；
#   对中由第13-15步循环在 step14 完成后执行（目标倍镜最后一次对中可暂时跳过，见 STEP14_SKIP_FINAL_RECENTER）。
#
# ── 扫描前准备（step 15–17）────────────────────────────────────────────────────
# 第15步 step15_prepare_before_scan
#   保持第十四步调好的 Source/detector 位置，只做 detector 安全距离复查；
#   检查黑色样品主体宽度在 30%~80% 且左右边界可见；不达标则 Acquisition 切物镜。
#   返回：本次扫描应使用的物镜名 scan_objective_name。
#
# 第15b步 step15b_double_click_sample_center_by_cv
#   两次 CV 质心双击（触发软件「样品两侧对齐」）；人工确认，失败时可手动点选质心。
#
# 第16步 step16_select_objective_filter_and_ref
#   确认物镜 → Stop → Ref → 悬停样品由 Qwen 读取 Transmittance 查表换滤片 → Ref 循环校准曝光。
#   换滤片必须在 Acquisition 页操作（由 select_filter_in_scan_setup 自动切换）。
#   返回：校准后的曝光时间 EXPOSURE_S。
#
# 第17步 step17_single_capture_by_camera_icon（主流程）
#   第十六步完成后点击相机图标做单张 Scout 采集（不再重复换滤片/对中）。
#   扩展函数 step17_multi_objective_center_and_capture 保留供独立调试，主流程不调用。
#
# ── 扫描参数界面（step 18–22）──────────────────────────────────────────────────
# 第18步 step18_click_bottom_right_small_arrow
#   点击右下角小箭头，展开/进入扫描参数配置区域。
#
# 第19步 step19_click_and_select_custom
#   点击投影/扫描模式控件，下拉中选择 custom。
#
# 第20步 step20_input_projections_2001
#   在投影数输入框填入 STEP20_PROJECTIONS_VALUE；启动时会按目标分辨率比例计算并覆盖。
#
# 第21步 step21_click_specified_coord
#   点击界面指定坐标（通常为确认/下一步类控件，占位需标定）。
#
# 第22步 step22_click_specified_coord
#   再点击一处指定坐标，进入可启动扫描的最终界面状态。（start）
#
# ── 扫描执行 ────────────────────────────────────────────────────────────────────
# run_single_powder_scan → set_powder_scan_parameters + start_scan_and_wait
#   写入体素、kV、功率、曝光、投影数、Binning 等，点击 Start 并等待扫描结束。

# ==================== UI 坐标与步骤常量（step 4 → step 22） ====================

# 第四步：Y 轴调节，使样品居中于十字线（上下）
# Sample Y 行上下按钮（Motion Controller）；side=up（样品在横线下方）点 UP，side=down 点 DOWN。
STEP4_BTN_Y_UP: tuple[float, float] = (0.379427, 0.717130)
STEP4_BTN_Y_DOWN: tuple[float, float] = (0.408073, 0.717593)
# Agent 模式：Sample Y 行旁的 step size 输入框中心坐标（归一化 0~1）
# 标定：Motion Controller 页 → Sample Y 行 → 点击 step size 数字框中心 → get_click_coord
STEP4_SAMPLE_Y_STEP_SIZE: tuple[float, float] = (0.403646, 0.698611)  # TODO: 用 get_click_coord 标定后替换
STEP4_MAX_SAME_DIRECTION_CLICKS: int = 20  # 防止识别异常时一直往同一方向跑；放宽以允许大幅上下调节
STEP4_AGENT_MAX_SAME_DIRECTION_CLICKS: int | None = None  # None=不限制，是否继续由模型根据截图判断
# 第四步可选：模板匹配“基准物”后，目标点取其正上方固定距离（像素）
STEP4_USE_TEMPLATE: bool = False  # 默认不使用模板，采用几何检测（更稳健）
STEP4_ANCHOR_TEMPLATE_PATH = os.path.join(CURR_DIR, "assets", "step4_anchor_template.png")
STEP4_SAMPLE_OFFSET_UP_PX: float = 85.0
STEP4_TEMPLATE_MATCH_THRESHOLD: float = 0.55

# 第五步（0°）：调节 Sample Z 轴，将样品对齐到红色竖线
STEP5_BTN_MOVE_LEFT: tuple[float, float] = (0.425521, 0.720833)   # 左移按钮 → Sample Z
STEP5_BTN_MOVE_RIGHT: tuple[float, float] = (0.456771, 0.715741)  # 右移按钮 → Sample Z
# Agent 模式：Sample Z 行 step size 输入框（0° 对中使用）
STEP5_SAMPLE_Z_STEP_SIZE: tuple[float, float] = (0.452344, 0.699537)  # TODO: 用 get_click_coord 标定后替换

# 第六步：0° 和 -90° 为旋钮按键，统一放在最上方。用 get_norm_coord 标定后替换
STEP6_BTN_0: tuple[float, float] = (0.197656, 0.723148)      # 0° 旋钮
STEP6_BTN_NEG90: tuple[float, float] = (0.232292, 0.730556)   # -90° 旋钮（第五步后点击此键切换到 -90°）
# 第六步：在右侧预览窗中定位“胶水上方最上面的样品”并点击
STEP6_TARGET_REGION: tuple[float, float, float, float] = ZEISS_STEP6_TARGET_REGION  # 右侧相机预览区域（占位）
STEP6_TARGET_DEBUG_DIR = os.path.join(CURR_DIR, "output", "step6_target_debug")
ALIGN_PROBE_DEBUG_DIR = os.path.join(CURR_DIR, "output", "align_probe_debug")
SAMPLE_LOCATOR_LIVE_DEBUG_DIR = os.path.join(CURR_DIR, "output", "sample_locator_live_debug")
ALIGN_SIDE_FLIP_SUPPRESS_PX: float = 12.0  # 小幅左右反复时抑制继续调节
STEP6_TARGET_MIN_AREA = 20
STEP6_TARGET_MAX_AREA = 5000
STEP6_TARGET_MAX_CENTER_X_OFFSET_RATIO = 0.26  # 候选点距区域中心线最大偏移比例
STEP6_TARGET_MAX_CENTER_Y_RATIO = 0.62          # 只在区域上部寻找“最上方样品”
STEP6_TEMPLATE_MATCH_THRESHOLD: float = 0.55
STEP6_CONNECTED_UP_PX: int = 40     # 在模板框上方取 40 像素带
STEP6_TOP_DOWN_PX: int = 20         # 从上顶点向下取 20 像素作为点击点
STEP6_BINARY_THRESHOLD: int = 110   # 二值化阈值（暗色=黑色样品）
STEP6_CENTER_UP_PX: int = 90        # 模板框中心点向上偏移像素
# 向上偏移后：在「样品二值 mask」上吸附到离锚点最近的白像素（与 rule_step2_binary_mask 一致：白=样品）
STEP6_MASK_SNAP_RADIUS_PX: int = 35    # 搜索半径（像素，在 ROI 内；略大可跨过黑缝找到毛细管尖）
STEP6_MASK_SNAP_X_MARGIN_PX: int = 12  # 水平带：模板半宽 + 本边距，避免吸到左侧大块/右缘竖线

# 第七步（-90°）：调节 Sample X 轴，旋转后再次对齐
STEP7_BTN_MOVE_LEFT: tuple[float, float] = (0.328646, 0.719444)   # 左移按钮 → Sample X（-90°，重标定）
STEP7_BTN_MOVE_RIGHT: tuple[float, float] = (0.359896, 0.720833)  # 右移按钮 → Sample X（-90°，重标定）
# Agent 模式：Sample X 行 step size 输入框（-90° 对中使用）
STEP7_SAMPLE_X_STEP_SIZE: tuple[float, float] = (0.353125, 0.701389)  # TODO: 用 get_click_coord 标定后替换

# Step 4/5/7 Agent 对中最大迭代次数；None 表示直到模型 proceed/abort，不按轮数截断
STEP457_ALIGN_MAX_AGENT_ITERATIONS: int | None = None
# 粗对中（第4/5/7步）对齐容差像素；放宽后模型/CV 在接近红十字中心时即可 proceed
STEP457_ALIGN_TOLERANCE_PX: float = 16.0
STEP4_BALL_TOP_ALIGN_TOLERANCE_PX: float = 5.0
# Agent 请求 proceed 且 CV 未确认时的最低置信度（放宽以减少反复微调）
STEP457_AGENT_PROCEED_MIN_CONFIDENCE: float = 0.65

# 第八步：右侧状态文字区域（归一化 left,top,right,bottom），完成后应变为绿色 0.4X / Air / 80 / 10
# 注意：这些文字会闪烁，不能用区域平均颜色判断；_check_step8_params_all_green 会看绿色像素占比。
STEP8_PARAM_CHECK_REGIONS: list[tuple[float, float, float, float]] = [
    (0.616, 0.648, 0.655, 0.668),   # Objective 右侧绿色 0.4X
    (0.616, 0.673, 0.655, 0.693),   # Source Filter 右侧绿色 Air
    (0.616, 0.697, 0.655, 0.717),   # Voltage 右侧绿色 80
    (0.616, 0.724, 0.655, 0.744),   # Power 右侧绿色 10
]
STEP8_PARAM_GREEN_MIN_RATIO: float = 0.006
STEP8_AFTER_NEXT_OBJECTIVE_DROPDOWN: tuple[float, float] = (0.308594, 0.712037) # 与 STEP13_OBJECTIVE_DROPDOWN 一致
STEP8_SIDEVIEW_BUTTON: tuple[float, float] = (0.603646, 0.619444)       # Side View 按钮
STEP8_SINGLE_IMAGE_BUTTON: tuple[float, float] = (0.398958, 0.268056)   # Acq / Single Image 按钮
# 第八步参数未变绿时是否停止。False 表示只截图报警，然后继续后续流程。
STEP8_STOP_ON_PARAM_TIMEOUT: bool = False

# 第九步及后续样品检测区域：右侧第二个幕布（Side View）中的投影图。
# 注意：左侧 Front View 经常是黑屏/无样品，不能用于 step10/12/14/15b 的样品识别。
SIDE_VIEW_SAMPLE_CROP_REGION: tuple[float, float, float, float] = (0.427594, 0.100463, 0.708594, 0.604630)
STEP9_SAMPLE_CROP_REGION: tuple[float, float, float, float] = SIDE_VIEW_SAMPLE_CROP_REGION

# 第十步：Sample theta 栏（go 左边输入框、go 按钮）、Source 栏、step size、右移按钮
# TODO: 用 get_norm_coord 标定后替换
STEP10_SAMPLE_THETA_INPUT: tuple[float, float] = (0.536458, 0.773611)   # sample theta 输入角度框（已标定，需双击）
STEP10_GO_BTN: tuple[float, float] = (0.550781, 0.772222)                # go 按钮（
STEP10_SOURCE_INPUT: tuple[float, float] = (0.583854, 0.770833)                  # Source 栏 go 左边输入框
STEP10_SOURCE_GO_BTN: tuple[float, float] = (0.599479, 0.772222)                # Source 栏 go 按钮
STEP10_STEP_SIZE_INPUT: tuple[float, float] = (0.594271, 0.728241)              # step size 输入框
STEP10_SOURCE_BTN_RIGHT: tuple[float, float] = (0.599219, 0.746759)              # Source 右移按钮
# 第十步：Source 当前数值 OCR 区域；用于确认 Source 输入 -30 后确实到达 30，再继续后续动作。
# 只检查数值整数部分的个位和十位是否为 30，所以 OCR 到 -30.004 / 30.0 / 130.0 都会按末两位判断。
STEP10_SOURCE_VALUE_OCR_REGION: tuple[float, float, float, float] = (0.563281, 0.790278, 0.591406, 0.798611)
STEP10_SOURCE_TARGET_LAST_TWO_DIGITS: int = 30
STEP10_SOURCE_RIGHT_CLICKS_TO_MINUS20: int = 10  # -30 到 -20mm，step size=1，右移 10 次
STEP10_CENTER_TOLERANCE: float = 0.015
STEP10_CENTER_TOLERANCE_AFTER_STEP14: float = 0.03
# 暂时跳过目标倍镜 step14 完成后的最后一次双视角对中（中间倍镜仍对中）
STEP14_SKIP_FINAL_RECENTER: bool = True
# 第十步投影对中：样品主体可占 ROI 宽度的比例上限（与 STEP_SAMPLE_WIDTH_MAX 保持一致）
# 第十步投影对中：识别右侧 Side View 里的“窄竖向样品影子”。
# 这里不能放得太宽，否则大面积灰度渐变/背景阴影会被误当成样品质心。
STEP10_PROJECTION_SAMPLE_MIN_WIDTH_RATIO: float = 0.006
STEP10_PROJECTION_SAMPLE_MAX_WIDTH_RATIO: float = 0.075
STEP10_PROJECTION_SAMPLE_EXPECTED_WIDTH_RATIO: float = 0.025
STEP10_PROJECTION_SAMPLE_EDGE_MARGIN_RATIO: float = 0.10
STEP10_PROJECTION_HOLDER_Y_RATIO: float = 0.78  # 低于此高度的竖向结构视为底部黑色底座
STEP10_PROJECTION_MIN_LOCAL_CONTRAST: float = 1.0
STEP10_PROJECTION_MIN_DARKNESS: float = 1.0
STEP10_PROJECTION_MIN_SUPPORT: float = 0.15

# 第十步 / 第十四步：motion controller 标签页（与 motion control 菜单栏为同一控件）
# TODO: 用 get_norm_coord 标定后替换
STEP10_MOTION_CONTROLLER_TAB: tuple[float, float] = (0.305208, 0.691204)          # motion controller（占位）

# 第十三步：从 0.4X 开始按目标体素逐级切换物镜，每次 Apply 后等待绿色文字稳定
# 切倍镜三步：① 点 Objective 下拉框展开 → ② 点对应倍镜选项 → ③ 点 Apply。
# 标定截图：Acquisition 页底部 Edit Recipe Points 区域（与 Source Filter 同一行）。
#   - 下拉框（未展开）：Objective 显示 4X 的 combobox 中心 → STEP13_OBJECTIVE_DROPDOWN
#   - 各选项（下拉已展开）：逐一点 0.4X/4X/20X/40X/FPX → STEP13_OBJECTIVE_OPTION_POSITIONS
#   - Apply：下拉收起后点击 Apply → STEP13_APPLY_BUTTON
STEP13_OBJECTIVE_START_NAME: str = "0.4X"
# Acquisition 页面 Objective 下拉框；第13/16/17步所有切倍镜流程共用这一坐标。
STEP13_OBJECTIVE_DROPDOWN: tuple[float, float] = (0.308594, 0.712037)
STEP13_OBJECTIVE_OPTION_POSITIONS: dict[str, tuple[float, float]] = {
    "0.4X": (0.310156, 0.732870),
    "4X":   (0.307031, 0.744444),
    "20X":  (0.307031, 0.771759),
    "40X":  (0.308073, 0.786574),
    "FPX":  (0.312500, 0.802315),
}
STEP8_AFTER_NEXT_OBJECTIVE_04X_OPTION: tuple[float, float] = STEP13_OBJECTIVE_OPTION_POSITIONS["0.4X"]
STEP13_APPLY_BUTTON: tuple[float, float] = (0.465885, 0.808796)

# 第十四步：detector 栏 step size 输入框、向左/向右按钮
STEP14_DETECTOR_STEP_SIZE: tuple[float, float] = (0.642969, 0.729630)   # detector step size 输入框
STEP14_DETECTOR_BTN_LEFT: tuple[float, float] = (0.615625, 0.749537)    # detector 向左按钮
STEP14_DETECTOR_BTN_RIGHT: tuple[float, float] = (0.639062, 0.749537)   # detector 向右按钮（TODO: get_click_coord 标定）
# 边界达标后 OCR 读取当前 Pixel size（如 "Pixel size: 3.8422" → 3.8422 um）
STEP14_PIXEL_SIZE_OCR_REGION: tuple[float, float, float, float] = (0.428646, 0.132407, 0.524740, 0.143056)  # TODO: 标定 Pixel size 显示区域
STEP14_RESOLUTION_TOLERANCE_UM: float = 0.1
STEP14_MAX_RESOLUTION_ADJUST_CLICKS: int = 20
# Pixel size OCR 失败时是否停止。False 表示保存截图和日志后跳过分辨率微调，继续后续流程。
STEP14_STOP_ON_PIXEL_SIZE_OCR_FAIL: bool = False
DETECTOR_DISTANCE_MIN_MM: float = 20.0
DETECTOR_STEP_SIZE_FINE_UNDER_MM: float = 50.0   # detector 距离 <=50mm 用 step size=1
DETECTOR_STEP_SIZE_MID_UNDER_MM: float = 100.0   # 50mm < detector 距离 <=100mm 用 step size=10；>100mm 用 20
# Detector 当前距离数字 OCR 区域（归一化 left,top,right,bottom），请用截图标定到 detector 距离显示/输入框。
DETECTOR_DISTANCE_OCR_REGION: tuple[float, float, float, float] = (0.611979, 0.788889, 0.652344, 0.797685)
# 第十三/十四步衔接：切换倍镜点击 Apply 后，固定检测此处文字是否变绿（需按实际界面微调）
STEP14_OBJECTIVE_APPLY_GREEN_TEXT_REGION: tuple[float, float, float, float] = (0.335938, 0.706481, 0.346094, 0.717130)
STEP14_OBJECTIVE_APPLY_GREEN_MIN_RATIO: float = 0.015

# 第十五步：右侧 Side View 投影图中，黑色样品主体宽度占 ROI 宽度的比例下限（0~1）
# 同时要求黑色主体左右两侧留有一定边距，避免样品贴边。
# STEP15_SAMPLE_CROP_REGION 应覆盖完整 Side View 图像红框区域（left, top, right, bottom）。
STEP15_SAMPLE_CROP_REGION: tuple[float, float, float, float] = SIDE_VIEW_SAMPLE_CROP_REGION
# 样品黑色主体宽度占 ROI 的合理区间（0~1）。
# 第十四步只判断边界是否已经明显进入视野，允许略窄，避免 27% 左右时反复调 detector。
# 第十五步是扫描前最终检查，仍使用更严格的 30% 下限。
STEP_SAMPLE_WIDTH_MIN: float = 0.30
STEP_SAMPLE_WIDTH_MAX: float = 0.85
STEP14_SAMPLE_WIDTH_MIN: float = 0.25
STEP14_SAMPLE_WIDTH_MAX: float = STEP_SAMPLE_WIDTH_MAX
STEP15_SAMPLE_WIDTH_MIN: float = STEP_SAMPLE_WIDTH_MIN
STEP15_SAMPLE_WIDTH_MAX: float = STEP_SAMPLE_WIDTH_MAX
STEP15_SAMPLE_SIDE_MARGIN_MIN: float = 0.03
STEP15_SAMPLE_COLUMN_DARK_RATIO_MIN: float = 0.35
# 样品主体需明显暗于背景（灰度差），避免均匀噪声场误判为样品
STEP14_SAMPLE_BODY_CONTRAST_MIN: float = 18.0
# 第十四步 detector 调节必须看到左右轮廓。边缘过渡太宽会被视为模糊，不允许 proceed。
STEP14_EDGE_CONTRAST_MIN: float = 18.0
STEP14_EDGE_SHARPNESS_MIN: float = 3.0
STEP14_EDGE_TRANSITION_MAX_RATIO: float = 0.08
# 黑色主体不达标时：点击 Acquisition 标签/按钮（归一化坐标，请按界面标定）
STEP15_ACQUISITION_TAB: tuple[float, float] = (0.260417, 0.687963)
# 依次尝试的物镜名称（与软件下拉中一致）；为空则仅弹窗询问，不自动切换
STEP15_FALLBACK_OBJECTIVES: list[str] = ["1X", "2X"]

def switch_to_acquisition_tab(collector_: TrajectoryCollector, description: str = "切换到 Acquisition 页面") -> None:
    """切到 Acquisition 页面；切倍镜前必须调用。"""
    collector_.execute_action(
        action="click",
        x=STEP15_ACQUISITION_TAB[0],
        y=STEP15_ACQUISITION_TAB[1],
        step_instruction=description,
    )
    wait_ui_ready(
        collector_=collector_,
        description=f"{description}：等待生效",
        use_region=False,
        use_sem_region=False,
        seconds=0.5,
    )

def switch_to_motion_controller_tab(
    collector_: TrajectoryCollector,
    description: str = "切换到 Motion Controller 页面",
) -> None:
    """切到 Motion Controller 页面；调 Source/Detector 前必须调用。"""
    collector_.execute_action(
        action="click",
        x=STEP10_MOTION_CONTROLLER_TAB[0],
        y=STEP10_MOTION_CONTROLLER_TAB[1],
        step_instruction=description,
    )
    wait_ui_ready(
        collector_=collector_,
        description=f"{description}：等待生效",
        use_region=False,
        use_sem_region=False,
        seconds=0.5,
    )

# 第十六步：选滤片前先点 Stop，再点 Ref（get_click_coord 标定）
STEP16_STOP_RED_BUTTON: tuple[float, float] = (0.401042, 0.265278)
STEP16_REF_BUTTON: tuple[float, float] = (0.400781, 0.342593)
# 鼠标悬停样品后，右侧 Transmittance% 显示区域（left, top, right, bottom）
STEP16_TRANSMISSION_OCR_REGION: tuple[float, float, float, float] = (0.509375, 0.575000, 0.568229, 0.588889)
STEP16_INTENSITY_OCR_REGION: tuple[float, float, float, float] = (0.175781, 0.561729, 0.228646, 0.572530)   # 灰度值（Intensity）显示区域（占位）
STEP16_EXPOSURE_INPUT_POS: tuple[float, float] = (0.307812, 0.758333)                            # 曝光时间输入框（get_click_coord 标定）
STEP16_INTENSITY_THRESHOLD: int = 5000                                                        # 灰度值阈值：需 > 5000
STEP16_MIN_EXPOSURE_S: int = 1                                                               # 曝光时间必须是整数秒，且最小为 1
# 物镜 → 滤片表 ID（1=Table1: FPX/0.4X/4X，2=Table2: 20X/40X）
STEP16_OBJECTIVE_FILTER_TABLE: dict[str, int] = {
    "FPX": 1, "0.4X": 1, "0.4x": 1,
    "4X": 1, "4x": 1,
    "20X": 2, "20x": 2,
    "40X": 2, "40x": 2,
}
# 物镜（倍镜）下拉框及各选项的归一化点击坐标。
# 注意：所有切物镜流程统一使用 STEP13_OBJECTIVE_DROPDOWN / STEP13_OBJECTIVE_OPTION_POSITIONS 这一套实测坐标。
OBJECTIVE_DROPDOWN_POS: tuple[float, float] = STEP13_OBJECTIVE_DROPDOWN
OBJECTIVE_OPTION_POSITIONS: dict[str, tuple[float, float]] = STEP13_OBJECTIVE_OPTION_POSITIONS

# 第十七步：两个方框中间相机图标（单张采集）
STEP17_CAMERA_SINGLE_CAPTURE_BUTTON: tuple[float, float] = (0.400781, 0.307407)
# 第十七步（扩展）：多物镜逐级对中链（低→高，最终测试物镜会追加到末尾）。
# 每个物镜都要 1) 切物镜 2) CV 质心双击对中 3) 移到样品读 Transmission→查表选滤片→换片。
STEP17_OBJECTIVE_CHAIN_BASE: list[str] = ["0.4X", "4X", "20X"]
# 物镜按倍率/分辨率排序（FPX 最粗 → 40X 最细），用于把多物镜对中链截断到“最终物镜”为止（不过冲）。
STEP17_OBJECTIVE_MAG_RANK: dict[str, int] = {"FPX": 0, "0.4X": 1, "4X": 2, "20X": 3, "40X": 4}
# 3D 扫描 Start 按钮。必须用 get_click_coord 在最终 Scan/Run 页面标定后填写。
# 也可临时设置环境变量：AURAID2_SCAN_START_BUTTON_POS="0.1234,0.5678"
SCAN_START_BUTTON_POS: tuple[float, float] = (0.0, 0.0)
# Table 3（ZEISS Xradia Versa QuickRef 指南）：物镜 → (样品尺寸max mm 范围, Bin2 体素 um 范围)。
# 用途：按“分辨率 = Bin2 体素(um)”反查最终测试物镜。按倍率从高到低排列，查表取第一个
# Bin2 范围覆盖目标分辨率的物镜（= 能达到该体素里倍率最高/分辨率最优者）。
OBJECTIVE_TABLE3: list[tuple[str, tuple[float, float], tuple[float, float]]] = [
    ("40X",  (0.3, 2.0),    (0.0, 0.1)),
    ("20X",  (0.5, 4.0),    (0.5, 0.8)),
    ("4X",   (2.0, 20.0),   (0.8, 4.0)),
    ("0.4X", (6.0, 50.0),   (4.0, 50.0)),
    ("FPX",  (15.0, 140.0), (12.0, 115.0)),
]

# 第十八步：右下角小箭头（占位坐标，建议用 get_norm_coord 复标）
STEP18_BOTTOM_RIGHT_SMALL_ARROW: tuple[float, float] = (0.934115, 0.891667)
# 第十九步：点击指定控件并选择 custom
STEP19_CLICK_TARGET: tuple[float, float] = (0.458594, 0.37870)
STEP19_CUSTOM_OPTION_POS: tuple[float, float] = (0.456510, 0.510185)  # custom 选项坐标（已标定）
# 第二十步：在指定输入框输入投影数；启动时按目标分辨率动态覆盖。
STEP20_PROJECTIONS_INPUT_POS: tuple[float, float] = (0.494531, 0.377778)
STEP20_PROJECTIONS_VALUE = "2001"  # 仅作回退默认值；主流程会按 VOXEL_SIZE_UM 覆盖。
STEP20_PROJECTION_RESOLUTION_TABLE: list[tuple[float, float, int, int]] = [
    (60.0, 25.0, 601, 1201),
    (25.0, 10.0, 1201, 1601),
    (10.0, 5.0, 1601, 2001),
    (5.0, 2.5, 2001, 2401),
    (2.5, 1.0, 2401, 2801),
    (1.0, 0.5, 2801, 3401),
    (0.5, 0.3, 3401, 3601),
]
# 第二十一步：点击指定坐标
STEP21_CLICK_POS: tuple[float, float] = (0.932031, 0.893981)
# 第二十二步：点击指定坐标
STEP22_CLICK_POS: tuple[float, float] = (0.143490, 0.350000)

# ==================== 滤片规则与透过率表 ====================
# 重要：Source Filter 只能在 Acquisition 页调节；所有换滤片必须经 select_filter_in_scan_setup
# （内部会先 switch_to_acquisition_tab，再点 FILTER_DROPDOWN_POS / FILTER_OPTION_POSITIONS）。

# 滤光片自动选择：基于样品框 OCR 波长 + xlsx 规则
FILTER_RULES_XLSX = os.path.join(CURR_DIR, "Projections reference.xlsx")
SAMPLE_WAVELENGTH_OCR_REGION: tuple[float, float, float, float] = (0.02, 0.64, 0.25, 0.84)  # 样品框文本区域（占位）
# Source Filter 下拉框（Acquisition 页；get_click_coord 实测）
FILTER_DROPDOWN_POS: tuple[float, float] = (0.473958, 0.712963)
# 展开 Source Filter 下拉后各滤片选项（get_click_coord 实测，x 与下拉框对齐）
_FILTER_OPTION_X: float = 0.473958
FILTER_OPTION_POSITIONS: dict[str, tuple[float, float]] = {
    "Air":    (_FILTER_OPTION_X, 0.729630),
    "LE #1":  (_FILTER_OPTION_X, 0.744444),
    "LE #2":  (_FILTER_OPTION_X, 0.757870),
    "LE #3":  (_FILTER_OPTION_X, 0.771759),
    "LE #4":  (_FILTER_OPTION_X, 0.787500),
    "LE #5":  (_FILTER_OPTION_X, 0.801389),
    "LE #6":  (_FILTER_OPTION_X, 0.814815),
    # HE 系列在 Tungsten + 8 个 DX Aperture 之后（共 9 行）
    "HE #1":  (_FILTER_OPTION_X, 0.964815),
    "HE #2":  (_FILTER_OPTION_X, 0.951852),
    "HE #3":  (_FILTER_OPTION_X, 0.938426),
    "HE #4":  (_FILTER_OPTION_X, 0.924537),
}
DEFAULT_FILTER_NAME = "Air"

# 滤片透过率表（@80kV Transmission% → 推荐滤片名，参见指南 PDF Table 1 / Table 2）
# Table1：FPX³ / 0.4X / 4X
FILTER_TABLE1_TRANSMISSION: list[tuple[float, float, str]] = [
    (74.0, 100.0, "Air"),
    (58.0,  74.0, "LE #1"),
    (46.0,  58.0, "LE #2"),
    (36.0,  46.0, "LE #3"),
    (28.0,  36.0, "LE #4"),
    (20.0,  28.0, "LE #5"),
    (12.0,  20.0, "LE #6"),
    ( 8.0,  12.0, "HE #1"),
    ( 5.0,   8.0, "HE #2"),
    ( 3.0,   5.0, "HE #3"),
    ( 0.0,   3.0, "HE #4"),
]
# Table2：20X / 40X
FILTER_TABLE2_TRANSMISSION: list[tuple[float, float, str]] = [
    (63.0, 100.0, "Air"),
    (44.0,  63.0, "LE #1"),
    (34.0,  44.0, "LE #2"),
    (28.0,  34.0, "LE #3"),
    (21.0,  28.0, "LE #4"),
    (14.0,  21.0, "LE #5"),
    ( 8.0,  14.0, "LE #6"),
    ( 6.0,   8.0, "HE #1"),
    ( 4.0,   6.0, "HE #2"),
    ( 3.0,   4.0, "HE #3"),
    ( 0.0,   3.0, "HE #4"),
]

# ==================== 调试输出 ====================

# 调试模式：保存运行过程中的截图，便于排查问题（在 main 中设置）
DEBUG_SAVE_IMAGES = True
DEBUG_OUTPUT_DIR = "./debug_zeiss_run"
DEBUG_PROCESS_LOG = os.path.join(DEBUG_OUTPUT_DIR, "process_log.txt")

_debug_readme_written = False


# ==================== ZEISS workflow implementation ====================

# ==================== Debug & wait utilities ====================

def _write_debug_readme_once() -> None:
    """首次保存时写入说明文件"""
    global _debug_readme_written
    if _debug_readme_written:
        return
    try:
        readme = os.path.join(DEBUG_OUTPUT_DIR, "README_调试说明.txt")
        with open(readme, "w", encoding="utf-8") as f:
            f.write("ZEISS 脚本调试输出说明\n")
            f.write("=" * 40 + "\n")
            f.write("各子目录含义：\n")
            f.write("  init/                  - 启动后首帧\n")
            f.write("  interrupt/             - 中断/异常时抢救的最后一帧\n")
            f.write("  step2_before/          - 第二步（设置输出路径）前/后\n")
            f.write("  step3_before/          - 第三步（点击+前进）前/后\n")
            f.write("  step4_before/          - 第四步（放大+Y轴对中）前/后\n")
            f.write("  step4_align_live/      - 第四步 Y 轴对齐迭代过程\n")
            f.write("  step5_before/          - 第五步（左右对齐）前/后\n")
            f.write("  step5_align*/          - 第五步对齐迭代（含 _align_live）\n")
            f.write("  step6_before/          - 第六步（旋转+点击样品）前/后\n")
            f.write("  step7_before/          - 第七步（旋转后对齐）前/后\n")
            f.write("  step7_align*/          - 第七步对齐迭代（含 _align_live）\n")
            f.write("  step7b_before/         - 第七步后验证（0°/-90° 对中确认）前/后\n")
            f.write("  step8_before/          - 第八步（经验参数）前/后\n")
            f.write("  step9_before/          - 第九步（Side View + Single Image + 视场稳定）前/后\n")
            f.write("  step10_before/         - 第十步（Sample theta、Source -20mm）前/后\n")
            f.write("  step11_before/         - 第十一步前/后\n")
            f.write("  step12_before/         - 第十二步前/后\n")
            f.write("  step12_ratio/          - 第十二步每次迭代（含样品占比）\n")
            f.write("  step13_before/         - 第十三步前/后\n")
            f.write("  step14_before/         - 第十四步前/后\n")
            f.write("  step14_clarity/        - 第十四步每次迭代（含清晰度）\n")
            f.write("  step15_before/         - 第十五步（detector安全复查、黑色主体占比/切物镜）前/后\n")
            f.write("  step15_fill/           - 第十五步黑色主体占比与左右边界检测\n")
            f.write("  step15b_before/        - 第十五步后 CV 质心双击前/后\n")
            f.write("  step16_before/         - 第十六步（物镜/滤片/Stop/Ref/曝光校准）前/后\n")
            f.write("  step17_before/         - 第十七步（多物镜对中+单张采集）前/后\n")
            f.write("  step17_{物镜}_switched/  - 第十七步切换物镜后（如 0.4X、4X）\n")
            f.write("  step17_{物镜}_centered/  - 第十七步 CV 质心对中后\n")
            f.write("  step17_{物镜}_filter/    - 第十七步读 Transmission 并换滤片后\n")
            f.write("  step18_before/         - 第十八步（右下角小箭头）前/后\n")
            f.write("  step19_before/         - 第十九步（选择 custom）前/后\n")
            f.write("  step20_before/         - 第二十步（输入投影数 2001）前/后\n")
            f.write("  step21_before/         - 第二十一步前/后\n")
            f.write("  step22_before/         - 第二十二步前/后\n")
            f.write("  scan_before/           - 开始扫描前\n")
            f.write("\n文件名格式：时分秒_描述.png，配套 _info.txt 为检测结果。\n")
            f.write("过程日志见同目录 process_log.txt。\n")
        _debug_readme_written = True
    except Exception:
        pass

def save_debug_screenshot(
    collector_: TrajectoryCollector,
    step_name: str,
    action_desc: str = "",
    extra_info: str | None = None,
) -> None:
    """保存当前截图到调试目录，便于排查问题。仅当 DEBUG_SAVE_IMAGES=True 时执行。"""
    if not DEBUG_SAVE_IMAGES:
        return
    try:
        img = collector_.last_screenshot or collector_.get_observation()
        if img is None:
            return
        os.makedirs(DEBUG_OUTPUT_DIR, exist_ok=True)
        _write_debug_readme_once()
        out_dir = os.path.join(DEBUG_OUTPUT_DIR, step_name)
        os.makedirs(out_dir, exist_ok=True)
        # 使用毫秒级时间戳，避免同一秒内多次保存互相覆盖
        ts = datetime.datetime.now().strftime("%H%M%S_%f")[:-3]
        safe_desc = "".join(c if c.isalnum() or c in "_-" else "_" for c in action_desc[:30])
        fname = f"{ts}_{safe_desc}.png" if safe_desc else f"{ts}.png"
        path = os.path.join(out_dir, fname)
        img.save(path)
        # 立即刷盘，降低 Ctrl+C 时未落盘的概率
        try:
            with open(path, "rb") as _f:
                os.fsync(_f.fileno())
        except Exception:
            pass
        if extra_info:
            info_path = path.replace(".png", "_info.txt")
            with open(info_path, "w", encoding="utf-8") as f:
                f.write(extra_info)
                f.flush()
                os.fsync(f.fileno())
        # 追加处理过程日志，便于回放每一步做了什么
        try:
            with open(DEBUG_PROCESS_LOG, "a", encoding="utf-8") as lf:
                lf.write(
                    f"{datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]}\t"
                    f"step={step_name}\t"
                    f"action={action_desc or 'n/a'}\t"
                    f"image={path}\n"
                )
                if extra_info:
                    one_line = extra_info.replace("\r\n", " | ").replace("\n", " | ")
                    lf.write(f"  info={one_line}\n")
                lf.flush()
                os.fsync(lf.fileno())
        except Exception:
            pass
        logger.debug(f"[DEBUG] 已保存: {path}")
    except Exception as e:
        logger.warning(f"[DEBUG] 保存截图失败: {e}")

def save_interrupt_snapshot(collector_: TrajectoryCollector, reason: str) -> None:
    """在中断/异常时尽量抢救保存最后一帧。"""
    try:
        save_debug_screenshot(
            collector_=collector_,
            step_name="interrupt",
            action_desc="interrupted",
            extra_info=f"reason={reason}",
        )
    except Exception:
        pass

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

# ==================== Parsing & startup input ====================

def _parse_float_from_text(text: str) -> float | None:
    """从 OCR 文本中提取第一个浮点数。"""
    m = re.search(r"[-+]?\d*\.?\d+", text.replace(",", "."))
    return float(m.group()) if m else None

def _pixel_size_um_sane(val: float) -> bool:
    """Pixel size 合理范围（µm），用于过滤 FOV 等大数值误读。"""
    return 0.001 <= val <= 80.0

def _parse_pixel_size_um_from_text(text: str) -> float | None:
    """从 OCR 文本解析 Pixel size，如 'Pixel size: 3.8422' / 'PBEL SIZE: 0.6113' → 对应值。"""
    if not text:
        return None
    normalized = text.replace(",", ".").replace("&", ".")

    # 兼容 OCR 误识：Pix/Pixel/PBEL/PKEL/PEEL SIZE
    m = re.search(
        r"(?:p(?:ix(?:el)?)?|pkel|pbel|peel)\s*size\s*[:=]?\s*([-+]?\d+\.?\d*)",
        normalized,
        flags=re.IGNORECASE,
    )
    if m:
        try:
            val = float(m.group(1))
            if _pixel_size_um_sane(val):
                return val
        except ValueError:
            pass

    # 收集 FOV 数值，避免 fallback 误取
    fov_values: set[float] = set()
    for fm in re.finditer(
        r"fov\s*[:=]?\s*([-+]?\d+\.?\d*)",
        normalized,
        flags=re.IGNORECASE,
    ):
        try:
            fov_values.add(float(fm.group(1)))
        except ValueError:
            pass

    candidates: list[float] = []
    for nm in re.finditer(r"[-+]?\d+\.?\d+", normalized):
        try:
            val = float(nm.group())
        except ValueError:
            continue
        if not _pixel_size_um_sane(val):
            continue
        if any(abs(val - fov) < 1.0 for fov in fov_values if fov >= 50.0):
            continue
        candidates.append(val)

    if candidates:
        return min(candidates)
    return None

def _parse_int_from_text(text: str) -> int | None:
    """从 OCR 文本中提取第一个整数。"""
    m = re.search(r"\d+", text)
    return int(m.group()) if m else None

def _last_two_digits_match(value: float | int | None, target: int) -> bool:
    """只看整数绝对值的个位和十位是否等于 target。"""
    if value is None:
        return False
    try:
        last_two = int(abs(float(value))) % 100
    except Exception:
        return False
    return last_two == target

def _format_table3_bin2_reference() -> str:
    """生成 Table 3 Bin2 体素范围说明，供启动弹窗展示。"""
    lines = ["Table 3（Bin2 体素 um → 物镜，按倍率从高到低查表）："]
    for obj, _size_range, (b2_min, b2_max) in OBJECTIVE_TABLE3:
        lines.append(f"  {obj:>4s}: {b2_min:g} - {b2_max:g} um")
    return "\n".join(lines)

def _lookup_objective_from_resolution_bin2(resolution_bin2_um: float) -> str | None:
    """按“分辨率 = Bin2 体素(um)”在 Table 3 反查最终测试物镜。

    从高倍(40X)到低倍(FPX)扫描 OBJECTIVE_TABLE3，返回第一个 Bin2 体素范围覆盖该分辨率
    的物镜（= 能达到该体素里倍率最高/分辨率最优者）。范围有重叠，必要时可结合样品尺寸
    列再细化。未命中返回 None。
    """
    for obj, _size_range, (b2_min, b2_max) in OBJECTIVE_TABLE3:
        if b2_min <= resolution_bin2_um <= b2_max:
            logger.info(
                f"[Table3] 分辨率(Bin2 体素)={resolution_bin2_um}um → 物镜 {obj}"
                f"（Bin2 范围 {b2_min}-{b2_max}um）"
            )
            return obj
    logger.warning(f"[Table3] 分辨率(Bin2 体素)={resolution_bin2_um}um 未命中任何物镜 Bin2 范围")
    return None


def _nearest_odd_int(value: float) -> int:
    """投影数按 ZEISS 常用奇数值取整，避免偶数投影数。"""
    rounded = int(round(value))
    if rounded % 2 == 1:
        return rounded
    lower = rounded - 1
    upper = rounded + 1
    return lower if abs(value - lower) <= abs(value - upper) else upper


def estimate_projections_from_resolution_um(resolution_um: float) -> int:
    """
    根据用户输入的目标分辨率按比例计算投影数。

    分辨率越小，投影数越大；区间内线性插值，最后取最近奇数。
    """
    value = float(resolution_um)
    table = STEP20_PROJECTION_RESOLUTION_TABLE
    if value >= table[0][0]:
        return table[0][2]
    if value <= table[-1][1]:
        return table[-1][3]

    for high_um, low_um, low_proj, high_proj in table:
        if low_um <= value <= high_um:
            ratio = (high_um - value) / (high_um - low_um)
            projection = low_proj + ratio * (high_proj - low_proj)
            return _nearest_odd_int(projection)

    return int(STEP20_PROJECTIONS_VALUE)


def get_target_resolution_bin2_um(default: float = 6.0) -> tuple[float, str]:
    """启动时弹窗输入目标分辨率（Bin2 体素 um），与 OBJECTIVE_TABLE3 查表结果对应。

    返回 (体素大小 um, Table3 对应物镜名称)。
    """
    prompt_text = (
        f"{_format_table3_bin2_reference()}\n\n"
        "请输入目标分辨率（Bin2 体素大小，单位 um）："
    )
    while True:
        user_input = pyautogui.prompt(
            text=prompt_text,
            title="目标分辨率设置",
            default=str(default),
        )
        if user_input is None:
            pyautogui.alert(text="目标分辨率不可取消，请重新输入", title="提示")
            continue

        user_input = user_input.strip()
        if not user_input:
            pyautogui.alert(text="输入不能为空，请重新输入", title="输入错误")
            continue

        try:
            value = float(user_input)
        except ValueError:
            pyautogui.alert(
                text=f"'{user_input}' 不是合法数字，请输入整数或小数",
                title="输入错误",
            )
            continue

        if value <= 0:
            pyautogui.alert(text="分辨率必须大于 0", title="输入错误")
            continue

        looked_up = _lookup_objective_from_resolution_bin2(value)
        if looked_up is None:
            pyautogui.alert(
                text=(
                    f"输入值 {value:g} um 未命中 Table 3 任何物镜 Bin2 范围。\n"
                    "请参照上表范围重新输入。"
                ),
                title="输入超出范围",
            )
            continue

        pyautogui.alert(
            text=(
                f"目标分辨率（Bin2 体素）: {value:g} um\n"
                f"Table 3 对应物镜: {looked_up}\n\n"
                f"后续 step17 物镜链将从 {STEP17_OBJECTIVE_CHAIN_BASE[0]} 逐级对中至 {looked_up}。"
            ),
            title="分辨率已确认",
            button="继续运行",
        )
        logger.info(
            f"[启动] 目标分辨率 Bin2 体素={value:g} um → Table3 物镜 {looked_up}"
        )
        return value, looked_up

# ==================== Filter & objective UI helpers ====================

def _load_filter_rules_from_xlsx(xlsx_path: str) -> list[tuple[float, float, str]]:
    """
    从 xlsx 读取“波长区间(nm) -> 滤光片名”规则。
    支持两种格式（任一即可）：
    1) 明确列：min_nm / max_nm / filter（支持中英文字段名）
    2) 区间列：如 "0.5~1.0" + 滤光片列
    """
    try:
        import openpyxl
    except Exception as e:
        logger.warning(f"[滤光片] openpyxl 不可用，无法读取规则表: {e}")
        return []

    if not os.path.exists(xlsx_path):
        logger.warning(f"[滤光片] 规则表不存在: {xlsx_path}")
        return []

    wb = openpyxl.load_workbook(xlsx_path, data_only=True)
    rules: list[tuple[float, float, str]] = []

    def _norm(s: str) -> str:
        return re.sub(r"[^a-z0-9\u4e00-\u9fa5]", "", s.lower())

    for ws in wb.worksheets:
        rows = list(ws.iter_rows(values_only=True))
        if not rows:
            continue
        header_idx = None
        col_map: dict[str, int] = {}
        for i, row in enumerate(rows[:20]):
            vals = ["" if c is None else str(c).strip() for c in row]
            nvals = [_norm(v) for v in vals]
            for j, nv in enumerate(nvals):
                if nv in {"minnm", "wavelengthminnm", "min", "下限", "波长下限", "最小波长"}:
                    col_map["min"] = j
                elif nv in {"maxnm", "wavelengthmaxnm", "max", "上限", "波长上限", "最大波长"}:
                    col_map["max"] = j
                elif nv in {"filter", "滤光片", "filtername"}:
                    col_map["filter"] = j
                elif nv in {"range", "wavelengthrange", "波长范围"}:
                    col_map["range"] = j
            if "filter" in col_map and (("min" in col_map and "max" in col_map) or "range" in col_map):
                header_idx = i
                break
        if header_idx is None:
            continue

        for row in rows[header_idx + 1 :]:
            vals = [None if c is None else str(c).strip() for c in row]
            if not any(vals):
                continue
            filt = vals[col_map["filter"]] if col_map.get("filter", -1) < len(vals) else None
            if not filt:
                continue

            low_nm = None
            high_nm = None
            if "min" in col_map and "max" in col_map:
                vmin = vals[col_map["min"]] if col_map["min"] < len(vals) else None
                vmax = vals[col_map["max"]] if col_map["max"] < len(vals) else None
                try:
                    low_nm = float(vmin) if vmin is not None and vmin != "" else None
                    high_nm = float(vmax) if vmax is not None and vmax != "" else None
                except Exception:
                    low_nm, high_nm = None, None
            elif "range" in col_map:
                rng = vals[col_map["range"]] if col_map["range"] < len(vals) else None
                if rng:
                    m = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*[~\-]\s*([0-9]+(?:\.[0-9]+)?)", rng)
                    if m:
                        low_nm = float(m.group(1))
                        high_nm = float(m.group(2))

            if low_nm is None or high_nm is None:
                continue
            if high_nm < low_nm:
                low_nm, high_nm = high_nm, low_nm
            rules.append((low_nm, high_nm, filt))

    rules.sort(key=lambda x: (x[0], x[1]))
    if not rules:
        logger.warning("[滤光片] 规则表中未找到有效“波长区间->滤光片”数据，后续将回退 Air")
    else:
        logger.info(f"[滤光片] 已加载规则 {len(rules)} 条")
    return rules

def _extract_wavelength_nm_from_sample_box(collector_: TrajectoryCollector) -> float | None:
    """模型读取样品框文本，并提取波长（支持 nm / um / μm）。"""
    txt, _decision = qwen_read_screen_region(
        collector_,
        name="sample_wavelength_read",
        label="样品框波长",
        region=SAMPLE_WAVELENGTH_OCR_REGION,
        expected="wavelength",
        unit_hint="nm or um",
        instruction="观察样品信息框中与 wavelength/波长/illumination 相关的文本，读取带 nm 或 um/μm 单位的波长值。",
    )
    if not txt:
        logger.warning("[滤光片] 模型未能读取样品框波长文本")
        return None

    logger.info(f"[滤光片] 样品框模型读数文本: {txt}")
    m = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*(nm|um|μm)", txt, flags=re.IGNORECASE)
    if not m:
        logger.warning("[滤光片] 未在样品框文本中解析到波长单位(nm/um)")
        return None
    val = float(m.group(1))
    unit = m.group(2).lower()
    wl_nm = val * 1000.0 if unit in {"um", "μm"} else val
    logger.info(f"[滤光片] 解析波长: {wl_nm:.3f} nm")
    return wl_nm

def _select_filter_by_wavelength_nm(wavelength_nm: float | None, rules: list[tuple[float, float, str]]) -> str:
    """根据波长选择滤光片，匹配失败返回默认 Air。"""
    if wavelength_nm is None or not rules:
        return DEFAULT_FILTER_NAME
    for low_nm, high_nm, filt in rules:
        if low_nm <= wavelength_nm <= high_nm:
            logger.info(f"[滤光片] 波长 {wavelength_nm:.3f}nm 命中规则 [{low_nm}, {high_nm}] -> {filt}")
            return filt
    logger.warning(f"[滤光片] 波长 {wavelength_nm:.3f}nm 未命中任何规则，回退 {DEFAULT_FILTER_NAME}")
    return DEFAULT_FILTER_NAME

def _normalize_filter_label(label: str) -> str:
    """LE #1 / LE1 / le1 → LE1，便于查表名称与界面显示互认。"""
    return re.sub(r"[\s#]+", "", label.strip().upper())


def _resolve_filter_option_pos(filter_name: str) -> tuple[float, float] | None:
    target = _normalize_filter_label(filter_name)
    for key, pos in FILTER_OPTION_POSITIONS.items():
        if _normalize_filter_label(key) == target and pos != (0.0, 0.0):
            return pos
    return None


def select_filter_in_scan_setup(collector_: TrajectoryCollector, filter_name: str) -> None:
    """在 Acquisition 页通过 Source Filter 下拉框点选滤片（非键盘输入、无需 Apply）。

    必须先切到 Acquisition 再操作滤片；本函数第一步即 switch_to_acquisition_tab。
    流程：Acquisition 标签 → 点击 FILTER_DROPDOWN_POS 展开 → 点击对应 FILTER_OPTION_POSITIONS。
    """
    switch_to_acquisition_tab(collector_, description="切换到 Acquisition 页面（准备选择 Filter）")
    collector_.execute_action(
        action="click",
        x=FILTER_DROPDOWN_POS[0],
        y=FILTER_DROPDOWN_POS[1],
        step_instruction=f"展开 Filter 下拉框（目标: {filter_name}）",
    )
    wait_ui_ready(
        collector_=collector_,
        description="等待 Filter 下拉框展开",
        use_region=False,
        seconds=0.5,
    )

    target = filter_name.strip()
    option_pos = _resolve_filter_option_pos(target)

    if option_pos is None:
        logger.warning(
            f"[select_filter] '{filter_name}' 在 FILTER_OPTION_POSITIONS 中无有效坐标，"
            "请用 get_click_coord 标定下拉各选项后填入 FILTER_OPTION_POSITIONS。"
        )
        return

    collector_.execute_action(
        action="click",
        x=option_pos[0],
        y=option_pos[1],
        step_instruction=f"点击 Filter 下拉选项: {filter_name}",
    )
    wait_ui_ready(
        collector_=collector_,
        description=f"等待 Filter {filter_name} 选择生效",
        use_region=False,
        seconds=1.0,
    )

def select_objective_in_scan_setup(collector_: TrajectoryCollector, objective_name: str) -> None:
    """在 Scan Setup / Acquisition 里通过 Objective 下拉框点选物镜（非键盘输入）。

    流程：点击 OBJECTIVE_DROPDOWN_POS 展开 → 点击 STEP13_OBJECTIVE_OPTION_POSITIONS 中对应选项。
    标定方法：运行 get_click_coord，在下拉展开状态下逐一点击各物镜项并填入 STEP13_OBJECTIVE_OPTION_POSITIONS。
    """
    switch_to_acquisition_tab(collector_, description="切换到 Acquisition 页面（准备选择 Objective）")
    collector_.execute_action(
        action="click",
        x=OBJECTIVE_DROPDOWN_POS[0],
        y=OBJECTIVE_DROPDOWN_POS[1],
        step_instruction=f"展开 Objective 下拉框（目标: {objective_name}）",
    )
    wait_ui_ready(
        collector_=collector_,
        description="等待 Objective 下拉框展开",
        use_region=False,
        seconds=0.5,
    )

    target = objective_name.strip().upper()
    option_pos: tuple[float, float] | None = None
    for key, pos in STEP13_OBJECTIVE_OPTION_POSITIONS.items():
        if key.strip().upper() == target and pos != (0.0, 0.0):
            option_pos = pos
            break

    if option_pos is None:
        logger.warning(
            f"[select_objective] '{objective_name}' 在 STEP13_OBJECTIVE_OPTION_POSITIONS 中无有效坐标，"
            "请用 get_click_coord 标定下拉各物镜选项后填入 STEP13_OBJECTIVE_OPTION_POSITIONS。"
        )
        return

    collector_.execute_action(
        action="click",
        x=option_pos[0],
        y=option_pos[1],
        step_instruction=f"点击物镜选项: {objective_name}",
    )
    wait_ui_ready(
        collector_=collector_,
        description=f"等待物镜 {objective_name} 选择生效",
        use_region=False,
        seconds=1.0,
    )

def _input_exposure_in_scan_setup(collector_: TrajectoryCollector, exposure_s: float | int) -> None:
    """更新 Scan Setup 中曝光时间输入框的值。"""
    exposure_int = max(STEP16_MIN_EXPOSURE_S, int(math.ceil(float(exposure_s))))
    val_str = str(exposure_int)
    collector_.execute_action(
        action="click",
        x=STEP16_EXPOSURE_INPUT_POS[0],
        y=STEP16_EXPOSURE_INPUT_POS[1],
        step_instruction=f"切换曝光时间：点击 Exposure/曝光时间输入框（目标值 {val_str}s）",
    )
    time_sleep(0.1)
    collector_.execute_action(action="press", content='"ctrl" + "a"', step_instruction="全选曝光时间")
    time_sleep(0.05)
    collector_.execute_action(action="press", content='"backspace"', step_instruction="清空曝光时间")
    time_sleep(0.05)
    for ch in val_str:
        collector_.execute_action(action="press", content=f'"{ch}"', step_instruction=f"输入曝光时间字符 {ch}")
        time_sleep(0.05)
    collector_.execute_action(action="press", content='"enter"', step_instruction="确认曝光时间")
    wait_ui_ready(collector_=collector_, description="等待曝光时间更新生效", use_region=False, seconds=0.8)


def _minimum_exposure_for_transmittance(
    transmittance: float,
    threshold: int = STEP16_INTENSITY_THRESHOLD,
    min_exposure_s: int = STEP16_MIN_EXPOSURE_S,
) -> int | None:
    """
    计算最小整数曝光时间，使 transmittance * exposure_s > threshold。

    曝光时间必须是整数秒，且不能为 0。
    """
    if transmittance is None or transmittance <= 0:
        return None
    raw = float(threshold) / float(transmittance)
    exposure = max(int(min_exposure_s), math.floor(raw) + 1)
    while transmittance * exposure <= threshold:
        exposure += 1
    return exposure


def _click_acquisition_apply(collector_: TrajectoryCollector, desc: str) -> None:
    """点击 Acquisition/设置区域的普通 Apply 按钮。"""
    collector_.execute_action(
        action="click",
        x=STEP13_APPLY_BUTTON[0],
        y=STEP13_APPLY_BUTTON[1],
        step_instruction=desc,
    )
    wait_ui_ready(
        collector_=collector_,
        description=f"{desc}：等待 Apply 生效",
        use_region=False,
        seconds=1.5,
    )


def read_detector_distance_mm(collector_: TrajectoryCollector, desc: str = "Detector 距离模型读数") -> float | None:
    """模型读取 detector 当前距离（mm）。读不到返回 None。"""
    raw_text, _decision = qwen_read_screen_region(
        collector_,
        name="detector_distance_read",
        label=desc,
        region=DETECTOR_DISTANCE_OCR_REGION,
        expected="detector_distance",
        unit_hint="mm",
        instruction="观察 Detector Z / detector distance 的当前距离数字，读取输入框或显示框中的 mm 数值。",
    )
    value = _parse_float_from_text(raw_text) if raw_text else None
    logger.info(f"[Detector安全] {desc}: 模型读数='{raw_text}', 解析={value} mm")
    return value

def assert_detector_distance_safe(
    collector_: TrajectoryCollector,
    desc: str,
    min_mm: float = DETECTOR_DISTANCE_MIN_MM,
) -> float:
    """确保 detector 距离大于安全阈值；读不到或低于阈值则停止流程。"""
    value = read_detector_distance_mm(collector_, desc=desc)
    if value is None:
        raise RuntimeError(
            f"[Detector安全] {desc}: 模型无法识别 detector 距离，已停止。"
            f"请标定 DETECTOR_DISTANCE_OCR_REGION。"
        )
    value = normalized_detector_distance_mm(value)
    if value <= min_mm:
        raise RuntimeError(
            f"[Detector安全] {desc}: detector={value:.3f} mm <= {min_mm:.3f} mm，"
            "低于安全距离，停止调节。"
        )
    return value

def normalized_detector_distance_mm(value: float) -> float:
    """修正模型读数偶发把 97.006 读成 97006 这类小数点丢失的问题。"""
    if value > 1000.0:
        fixed = value / 1000.0
        logger.warning(f"[Detector安全] detector 模型读数疑似丢小数点: {value} -> {fixed}")
        return fixed
    return value

def normalized_source_value_mm(value: float) -> float:
    """修正模型读数偶发把 -30.002 读成 -30002、-20.028 读成 -20028 等小数点丢失问题。"""
    if value == 0:
        return value
    abs_v = abs(value)
    fixed = value
    if abs_v >= 1000.0:
        fixed = value / 1000.0
    elif abs_v >= 100.0:
        fixed = value / 10.0
    if fixed != value:
        logger.warning(f"[Source读数] 数值疑似丢小数点: {value} -> {fixed}")
    return fixed

def _parse_source_value_mm_from_text(text: str) -> float | None:
    """从 Source 距离模型读数文本解析数值（mm），并做小数点丢失修正。"""
    if not text:
        return None
    normalized = text.replace(",", ".").upper().replace("MM", "").strip().rstrip(".")
    value = _parse_float_from_text(normalized)
    if value is None:
        return None
    return normalized_source_value_mm(value)


def read_source_value_mm_by_model(
    collector_: TrajectoryCollector,
    desc: str = "Source 当前数值模型读数",
) -> tuple[str, float | None]:
    """模型读取 Source 当前距离（mm）。"""
    raw_text, _decision = qwen_read_screen_region(
        collector_,
        name="source_value_read",
        label=desc,
        region=STEP10_SOURCE_VALUE_OCR_REGION,
        expected="source_value",
        unit_hint="mm",
        instruction="观察 Motion Controller 中 Source Z/Source 当前距离的数值框，读取当前 Source 位置，注意负号和小数点。",
    )
    value = _parse_source_value_mm_from_text(raw_text) if raw_text else None
    logger.info(f"[Source读数] {desc}: 模型读数='{raw_text}', 解析={value} mm")
    return raw_text, value

def set_detector_step_size_by_distance(
    collector_: TrajectoryCollector,
    desc: str = "设置 detector step size",
    force: bool = False,
    step_size_override: float | int | str | None = None,
) -> tuple[float, str]:
    """
    设置 detector step size。
    - Agent 模式：由 step_size_override（模型给出）写入输入框
    - 回退模式：按 detector 距离规则 20/10/1
    """
    raw_distance_mm = assert_detector_distance_safe(collector_, f"{desc}：读取 detector 距离")
    distance_mm = normalized_detector_distance_mm(raw_distance_mm)

    if step_size_override is not None:
        step_size = _format_agent_step_size(step_size_override)
    elif agent_enabled():
        raise RuntimeError(
            f"[Detector] Agent 模式下必须提供模型给出的 step_size_override，desc={desc}"
        )
    elif distance_mm > DETECTOR_STEP_SIZE_MID_UNDER_MM:
        step_size = "20"
    elif distance_mm > DETECTOR_STEP_SIZE_FINE_UNDER_MM:
        step_size = "10"
    else:
        step_size = "1"

    last_step_size = getattr(collector_, "_last_detector_step_size", None)
    if not force and last_step_size == step_size:
        logger.info(
            f"[Detector安全] {desc}: detector={distance_mm:.3f}mm, "
            f"step size 仍为 {step_size}，无需重新输入"
        )
        return distance_mm, step_size

    set_axis_step_size(
        collector_,
        STEP14_DETECTOR_STEP_SIZE,
        step_size,
        desc,
        "_last_detector_step_size",
    )
    logger.info(f"[Detector安全] {desc}: detector={distance_mm:.3f}mm, step size={step_size}")
    time_sleep(0.3)
    return distance_mm, step_size


def _format_agent_step_size(step_size: float | int | str) -> str:
    value = float(step_size)
    if value == int(value):
        return str(int(value))
    return str(value)

def read_pixel_size_um(collector_: TrajectoryCollector, desc: str = "Pixel size 模型读数") -> float | None:
    """模型读取当前 Pixel size（µm）。读不到返回 None。"""
    if STEP14_PIXEL_SIZE_OCR_REGION == (0.0, 0.0, 0.0, 0.0):
        logger.warning(
            "[第十四步] STEP14_PIXEL_SIZE_OCR_REGION 仍为占位 (0,0,0,0)，"
            "请用 get_click_coord 标定 Pixel size 显示区域"
        )

    raw_text, _decision = qwen_read_screen_region(
        collector_,
        name="pixel_size_read",
        label=desc,
        region=STEP14_PIXEL_SIZE_OCR_REGION,
        expected="pixel_size",
        unit_hint="um",
        instruction="观察显示 Pixel size / voxel size 的数值区域，读取当前 Pixel size，单位通常是 um 或 µm。",
    )
    value = _parse_pixel_size_um_from_text(raw_text) if raw_text else None
    logger.info(f"[第十四步] {desc}: 模型读数='{raw_text}', 解析 pixel_size={value} um")
    return value

def step14_adjust_pixel_size_to_target(
    collector_: TrajectoryCollector,
    target_um: float,
    tolerance_um: float = STEP14_RESOLUTION_TOLERANCE_UM,
    max_clicks: int = STEP14_MAX_RESOLUTION_ADJUST_CLICKS,
) -> float | None:
    """
    边界达标后：由 Agent 根据截图与 OCR 调节 Pixel size 至目标值。
    step size 与方向均由模型给出；模型判定 proceed 后进入下一步。
    """
    logger.info(
        "[第十四步] Pixel size 调节已禁用：第十四步只根据 Side View 画面清晰度/边界可辨性调节 detector"
    )
    return None

    if STEP14_DETECTOR_BTN_RIGHT == (0.0, 0.0):
        raise RuntimeError(
            "[第十四步] STEP14_DETECTOR_BTN_RIGHT 未标定，无法右移调节分辨率。"
            "请用 get_click_coord 标定 detector 向右按钮。"
        )

    switch_to_motion_controller_tab(
        collector_,
        description="第十四步：分辨率调节前切换到 Motion Controller 页面",
    )

    if not agent_enabled():
        return _step14_adjust_pixel_size_to_target_legacy(
            collector_, target_um, tolerance_um, max_clicks
        )

    def _wait_stable() -> None:
        wait_ui_ready(
            collector_=collector_,
            description="第十四步：等待 Pixel size 调节生效",
            use_region=False,
            seconds=2.5,
        )

    last_current: float | None = None

    def build_inputs(iteration: int, screenshot) -> dict:
        nonlocal last_current
        wait_ui_ready(
            collector_=collector_,
            description="第十四步：等待界面稳定后模型读取 Pixel size",
            use_region=False,
            seconds=1.5,
        )
        last_current = read_pixel_size_um(
            collector_,
            desc=f"第十四步：Agent 分辨率模型读数 ({iteration})",
        )
        raw_distance = assert_detector_distance_safe(collector_, "第十四步：Agent 读取 detector 距离")
        return {
            "task": "adjust_pixel_size",
            "iteration": iteration,
            "target_um": target_um,
            "tolerance_um": tolerance_um,
            "current_um": last_current,
            "current_reading_source": "qwen_visual_model",
            "read_region": STEP14_PIXEL_SIZE_OCR_REGION,
            "detector_distance_mm": normalized_detector_distance_mm(raw_distance),
        }

    def apply_decision(decision, _screenshot) -> None:
        apply_detector_move(
            collector_,
            decision.direction,
            decision.step_size,
            int(decision.click_count),
            "第十四步：Agent 分辨率调节",
            step_size_input=STEP14_DETECTOR_STEP_SIZE,
            btn_left=STEP14_DETECTOR_BTN_LEFT,
            btn_right=STEP14_DETECTOR_BTN_RIGHT,
        )

    def on_proceed(_decision) -> bool:
        current = read_pixel_size_um(collector_, desc="第十四步：Agent proceed 校验模型读数")
        if current is None:
            return False
        if abs(current - target_um) <= tolerance_um:
            logger.info(
                f"[第十四步] Agent 判定可进入下一步，Pixel size={current:.4f} um "
                f"（目标 {target_um:.4f} ± {tolerance_um:.4f}）"
            )
            return True
        logger.warning(
            f"[第十四步] Agent 请求 proceed 但模型读数未达标: current={current:.4f}, target={target_um:.4f}"
        )
        return False

    run_agent_adjustment_loop(
        collector_,
        task_name="step14_pixel_size",
        prompt="prompts/adjust_pixel_size.md",
        max_iterations=max_clicks,
        build_inputs=build_inputs,
        get_screenshot=lambda: collector_.get_observation(),
        apply_decision=apply_decision,
        wait_after_apply=_wait_stable,
        on_proceed=on_proceed,
    )
    return last_current


def _step14_adjust_pixel_size_to_target_legacy(
    collector_: TrajectoryCollector,
    target_um: float,
    tolerance_um: float,
    max_clicks: int,
) -> float | None:
    """规则回退：模型读数 + 固定 step size 规则调节 Pixel size。"""
    current_um: float | None = None
    for it in range(max_clicks + 1):
        wait_ui_ready(
            collector_=collector_,
            description="第十四步：等待界面稳定后模型读取 Pixel size",
            use_region=False,
            seconds=1.5,
        )
        current_um = read_pixel_size_um(
            collector_,
            desc=f"第十四步：分辨率调节模型读数 ({it + 1}/{max_clicks + 1})",
        )
        if current_um is None:
            msg = (
                "[第十四步] 模型无法识别 Pixel size。"
                "请确认 Qwen Agent 已启用，并标定 STEP14_PIXEL_SIZE_OCR_REGION。"
            )
            if STEP14_STOP_ON_PIXEL_SIZE_OCR_FAIL:
                raise RuntimeError(f"{msg} 已停止。")
            logger.warning(f"{msg} 当前设置为跳过 Pixel size 微调并继续后续流程。")
            save_debug_screenshot(
                collector_,
                "step14_pixel_size_ocr_skipped",
                f"iter{it + 1}_skip",
                extra_info=(
                    f"target_um={target_um}\n"
                    f"tolerance_um={tolerance_um}\n"
                    f"max_clicks={max_clicks}\n"
                    f"region={STEP14_PIXEL_SIZE_OCR_REGION}\n"
                    "reason=pixel_size_model_read_failed\n"
                ),
            )
            return None

        delta = current_um - target_um
        logger.info(
            f"[第十四步] 分辨率调节第 {it + 1} 次：current={current_um:.4f} um, "
            f"target={target_um:.4f} um, delta={delta:+.4f} um, "
            f"tolerance=±{tolerance_um:.4f} um"
        )
        save_debug_screenshot(
            collector_,
            "step14_resolution",
            f"iter{it + 1}_pixel{current_um:.3f}",
            extra_info=(
                f"current_um={current_um}\n"
                f"target_um={target_um}\n"
                f"delta_um={delta}\n"
                f"tolerance_um={tolerance_um}\n"
            ),
        )

        if abs(delta) <= tolerance_um:
            logger.info(
                f"[第十四步] Pixel size 已达标：{current_um:.4f} um "
                f"（目标 {target_um:.4f} ± {tolerance_um:.4f}）"
            )
            return current_um

        if it >= max_clicks:
            break

        # Detector convention observed in real runs:
        # right decreases Pixel Size, left increases Pixel Size.
        direction = "right" if delta > 0 else "left"
        move_desc = (
            f"第十四步：分辨率调节 {'左移' if direction == 'left' else '右移'} "
            f"({it + 1}/{max_clicks})"
        )
        _click_detector_direction(
            collector_,
            direction,
            move_desc,
        )

    raise RuntimeError(
        f"[第十四步] 分辨率调节达到最大次数 {max_clicks} 仍未达标："
        f"last={current_um:.4f} um, target={target_um:.4f} ± {tolerance_um:.4f} um。"
        "请检查 STEP14_PIXEL_SIZE_OCR_REGION 或 detector 左右按钮坐标。"
    )

def _click_detector_direction(
    collector_: TrajectoryCollector,
    direction: str,
    desc: str,
    *,
    step_size: float | int | str | None = None,
    click_count: int = 1,
) -> None:
    """按方向点击 detector 左/右按钮；Agent 模式使用模型给出的 step_size 与 click_count。"""
    if direction not in ("left", "right"):
        raise ValueError(f"detector 移动方向必须是 left/right，收到: {direction}")
    if direction == "right" and STEP14_DETECTOR_BTN_RIGHT == (0.0, 0.0):
        raise RuntimeError(
            "[Detector] STEP14_DETECTOR_BTN_RIGHT 未标定，无法右移。"
            "请用 get_click_coord 标定 detector 向右按钮。"
        )

    if agent_enabled():
        if step_size is None:
            raise RuntimeError(f"[Detector] Agent 模式缺少模型 step_size: {desc}")
        apply_detector_move(
            collector_,
            direction,
            step_size,
            click_count,
            desc,
            step_size_input=STEP14_DETECTOR_STEP_SIZE,
            btn_left=STEP14_DETECTOR_BTN_LEFT,
            btn_right=STEP14_DETECTOR_BTN_RIGHT,
        )
        time_sleep(2.5)
        return

    for _ in range(click_count):
        set_detector_step_size_by_distance(collector_, f"{desc}：移动前设置 step size")
        btn_pos = STEP14_DETECTOR_BTN_RIGHT if direction == "right" else STEP14_DETECTOR_BTN_LEFT
        btn_tip = "向右" if direction == "right" else "向左"
        collector_.execute_action(
            action="click",
            x=btn_pos[0],
            y=btn_pos[1],
            step_instruction=f"{desc}：detector {btn_tip}",
        )
        time_sleep(2.5)
        set_detector_step_size_by_distance(collector_, f"{desc}：移动后更新 step size")

# ==================== Alignment helpers (step 4 / 5 / 7) ====================

def _require_agent_step_size_coord(coord: tuple[float, float], const_name: str) -> None:
    if coord == (0.0, 0.0):
        raise RuntimeError(
            f"Agent 对中模式需要先标定 {const_name}。"
            f"请打开 Motion Controller，用 get_click_coord 点击对应 Sample 轴的 step size 输入框中心，"
            f"将归一化坐标填入 ZEISSpowder_step17czy.py 中的 {const_name}。"
        )


DESCRIBE_SAMPLE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": [
        "visible_target",
        "shape_description",
        "center_feature",
        "not_sample",
        "sample_located",
        "confidence",
        "reason",
    ],
    "properties": {
        "visible_target": {"type": "string"},
        "shape_description": {"type": "string"},
        "center_feature": {"type": "string"},
        "not_sample": {"type": "array", "items": {"type": "string"}},
        "appearance_note": {"type": "string"},
        "sample_located": {"type": "boolean"},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        "reason": {"type": "string"},
    },
}


def _default_sample_definition() -> dict[str, Any]:
    """粗对中默认样品定义（视觉描述失败时的回退）。"""
    return {
        "target": (
            "预览图中从固定材料（热熔胶/夹具）上方或旁边伸出的真实样品主体；"
            "对中点是该主体可见段的几何中心，不是固定材料中心"
        ),
        "not_sample": [
            "白色热熔胶",
            "透明热熔胶",
            "半透明固定胶",
            "白色胶水",
            "包裹带",
            "固定带",
            "底部夹具",
            "黑色支撑杆",
            "背景边缘",
        ],
        "appearance_note": (
            "真实样品可能是细长棍状、柱状、探针球头、颗粒堆积状或不规则主体，"
            "外观会随批次变化；不要把固定热熔胶/胶块/夹具当作样品。"
        ),
    }


def _build_sample_definition_from_profile(profile: dict[str, Any] | None) -> dict[str, Any]:
    if not profile:
        return _default_sample_definition()
    not_sample = profile.get("not_sample")
    if not isinstance(not_sample, list):
        not_sample = _default_sample_definition()["not_sample"]
    return {
        "target": profile.get("visible_target") or _default_sample_definition()["target"],
        "shape_description": profile.get("shape_description", ""),
        "center_feature": profile.get("center_feature", ""),
        "not_sample": not_sample,
        "appearance_note": (
            profile.get("appearance_note")
            or "以本次运行开始时视觉识别的样品形貌为准；固定材料不是样品。"
        ),
        "sample_located": bool(profile.get("sample_located", True)),
        "session_description_reason": profile.get("reason", ""),
    }


def _infer_alignment_center_mode(profile: dict[str, Any] | None) -> str:
    """从用户/会话样品描述推断 Y 轴对中参考点模式。"""
    if not profile:
        return "auto"
    if profile.get("alignment_center_mode") in {"ball_top", "rod_middle", "tape_middle", "auto"}:
        return str(profile["alignment_center_mode"])

    text = " ".join(
        str(profile.get(key, "") or "")
        for key in ("visible_target", "shape_description", "center_feature", "appearance_note")
    ).lower()
    ball_keywords = (
        "球头",
        "球心",
        "圆球",
        "球体",
        "小球",
        "球形",
        "探针",
        "测头",
        "滚花",
        "stylus",
        "probe",
        "ball tip",
        "ball",
    )
    if any(keyword in text for keyword in ball_keywords):
        return "ball_top"
    glue_rod_keywords = ("热熔胶", "细杆", "针状", "毛细管", "粉末")
    if any(keyword in text for keyword in glue_rod_keywords):
        return "rod_middle"
    return "auto"


def _attach_alignment_center_mode(profile: dict[str, Any]) -> dict[str, Any]:
    profile = dict(profile)
    profile["alignment_center_mode"] = _infer_alignment_center_mode(profile)
    return profile


def _maybe_enable_probe_ball_mode(collector_: TrajectoryCollector, screenshot=None) -> None:
    """若截图上部能检测到探针圆球，自动切换为 ball_top 对中模式。"""
    profile = dict(getattr(collector_, "_sample_profile", None) or {})
    if _infer_alignment_center_mode(profile) == "ball_top":
        return

    screenshot = screenshot or collector_.get_observation()
    bgr = _to_bgr(screenshot)
    h, w = bgr.shape[:2]
    left, top, right, bottom = SELECTED_ROI_REGION
    x1, y1 = int(left * w), int(top * h)
    x2, y2 = int(right * w), int(bottom * h)
    roi = bgr[y1:y2, x1:x2]
    if roi.size == 0:
        return
    red_cols, red_rows = _detect_red_cols_rows(roi)
    if len(red_rows) == 0:
        return
    red_y = _pick_crosshair_red_row(red_rows, roi.shape[0])
    red_x = float(np.median(red_cols)) if len(red_cols) > 0 else None
    sphere = _detect_probe_sphere_center(roi, red_x, red_y)
    if sphere is None:
        return

    _, sphere_cy = sphere
    profile["alignment_center_mode"] = "ball_top"
    profile["visible_target"] = "竖直探针/支撑杆顶部的黑色圆球样品"
    profile["shape_description"] = "顶部为黑色圆球或球形颗粒，下方杆身、滚花金属段、夹具不是对中目标"
    profile["center_feature"] = "红十字中心应对准顶部圆球的球心，不是球杆连接处或杆身中段"
    profile["appearance_note"] = "当前样品按探针/球头模式处理；第四步上下对中只比较黑色圆球球心与红十字中心"
    profile["sample_located"] = True
    profile["confidence"] = max(float(profile.get("confidence", 0.0) or 0.0), 0.85)
    profile["reason"] = "自动视觉检测到红十字附近上方黑色圆球，启用球头对中模式"
    collector_._sample_profile = profile
    logger.info(
        f"[样品描述] 自动识别为探针球头模式: sphere_cy={sphere_cy:.1f}, red_y={red_y:.1f}"
    )


def _profile_from_user_text(text: str, source: str) -> dict[str, Any]:
    """将用户文字描述转为粗对中使用的 session sample profile。"""
    text = (text or "").strip()
    profile = {
        "visible_target": text,
        "shape_description": text,
        "center_feature": "以用户描述的样品主体可见段几何中心作为对中目标",
        "not_sample": _default_sample_definition()["not_sample"],
        "appearance_note": f"来自{source}；固定材料（热熔胶/夹具）不是样品",
        "sample_located": bool(text),
        "confidence": 1.0 if text else 0.0,
        "reason": f"{source}：{text}" if text else f"{source}为空",
    }
    profile = _attach_alignment_center_mode(profile)
    if profile.get("alignment_center_mode") == "ball_top":
        profile["center_feature"] = "红十字中心应对准顶部圆球的球心，不是球杆连接处或杆身中段"
    return profile


def prompt_user_sample_morphology(collector_: TrajectoryCollector) -> dict[str, Any]:
    """
    启动时弹窗请用户输入当前批次样品形貌，供第4/5/7步粗对中识别与居中。

    自动化时可设置环境变量跳过弹窗：
    - AURAID2_SAMPLE_DESCRIPTION=...  直接提供描述
    - AURAID2_SKIP_SAMPLE_PROMPT=1      与上者配合跳过弹窗
    """
    env_text = os.environ.get("AURAID2_SAMPLE_DESCRIPTION", "").strip()
    skip_prompt = os.getenv("AURAID2_SKIP_SAMPLE_PROMPT", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    if env_text:
        profile = _profile_from_user_text(env_text, "环境变量 AURAID2_SAMPLE_DESCRIPTION")
        collector_._sample_profile = profile
        logger.info(f"[样品描述] 使用环境变量: {env_text}")
        return profile

    existing = getattr(collector_, "_sample_profile", None)
    if existing and existing.get("visible_target"):
        return existing

    if skip_prompt:
        logger.warning("[样品描述] 已跳过弹窗但未提供 AURAID2_SAMPLE_DESCRIPTION，使用默认定义")
        profile = {
            **_default_sample_definition(),
            "sample_located": False,
            "confidence": 0.0,
            "reason": "跳过弹窗且无用户描述",
        }
        collector_._sample_profile = profile
        return profile

    prompt_text = (
        "请描述本次样品的形貌，供粗对中（第4/5/7步）识别样品并调节到红十字中心。\n\n"
        "请尽量写清楚：\n"
        "  1. 样品颜色、形状（细杆/探针/颗粒柱/块体等）\n"
        "  2. 相对固定材料的位置（如在白色热熔胶上方、夹具旁边）\n"
        "  3. 应对准红十字中心的是哪一部分（如顶部球头球心、可见段中点）\n\n"
        "示例（粉末细杆）：\n"
        "  白色热熔胶上方约 5mm 的黑色细杆，取可见段中点对中\n\n"
        "示例（探针/测头）：\n"
        "  竖直探针，顶部黑色小球头为对中目标，滚花金属段和黑色杆身不是中心"
    )
    while True:
        user_input = pyautogui.prompt(
            text=prompt_text,
            title="请输入本次样品形貌",
            default="",
        )
        if user_input is None:
            pyautogui.alert(text="样品形貌不可取消，请重新输入", title="提示")
            continue
        user_input = user_input.strip()
        if not user_input:
            pyautogui.alert(text="输入不能为空，请描述当前样品的形貌", title="输入错误")
            continue
        break

    profile = _profile_from_user_text(user_input, "启动时用户输入")
    collector_._sample_profile = profile
    logger.info(f"[样品描述] 用户输入: {user_input}")
    pyautogui.alert(
        text=(
            "已记录本次样品形貌，粗对中将按此描述定位样品：\n\n"
            f"{user_input}\n\n"
            "固定材料（热熔胶/夹具）不会当作样品。"
        ),
        title="样品形貌已确认",
        button="继续运行",
    )
    return profile


def _get_sample_definition(collector_: TrajectoryCollector) -> dict[str, Any]:
    profile = getattr(collector_, "_sample_profile", None)
    if profile and profile.get("visible_target"):
        return _build_sample_definition_from_profile(profile)
    env_text = os.environ.get("AURAID2_SAMPLE_DESCRIPTION", "").strip()
    if env_text:
        return _build_sample_definition_from_profile(_profile_from_user_text(env_text, "环境变量"))
    return _build_sample_definition_from_profile(profile)


def _describe_current_sample(collector_: TrajectoryCollector, screenshot=None) -> dict[str, Any]:
    """
    粗对中开始前确认样品形貌 profile；优先使用启动时用户输入，否则视觉模型补充识别。
    结果写入 collector_._sample_profile。
    """
    existing = getattr(collector_, "_sample_profile", None)
    if existing and existing.get("visible_target"):
        logger.info(
            "[样品描述] 使用启动时用户输入: "
            f"{existing.get('visible_target', '')}"
        )
        return existing

    env_text = os.environ.get("AURAID2_SAMPLE_DESCRIPTION", "").strip()
    if env_text:
        profile = _profile_from_user_text(env_text, "环境变量 AURAID2_SAMPLE_DESCRIPTION")
        collector_._sample_profile = profile
        logger.info(f"[样品描述] 使用环境变量: {env_text}")
        return profile

    if not agent_enabled():
        profile = {
            **_default_sample_definition(),
            "sample_located": False,
            "confidence": 0.0,
            "reason": "Agent 未启用，使用默认样品定义",
        }
        collector_._sample_profile = profile
        logger.info("[样品描述] Agent 未启用，使用默认样品定义")
        return profile

    screenshot = screenshot or collector_.get_observation()
    agent = get_collector_agent(collector_)
    decision = agent.perceive(
        name="describe_sample",
        prompt="prompts/describe_sample.md",
        images=[screenshot],
        inputs={
            "task": "describe_sample",
            "view": "0° VLC 预览，含红色十字线",
            "goal": "描述本次运行的真实样品主体，供后续粗对中定位并调节到红十字中心",
        },
        schema=DESCRIBE_SAMPLE_SCHEMA,
    )
    profile = {
        "visible_target": getattr(decision, "visible_target", ""),
        "shape_description": getattr(decision, "shape_description", ""),
        "center_feature": getattr(decision, "center_feature", ""),
        "not_sample": getattr(decision, "not_sample", None) or _default_sample_definition()["not_sample"],
        "appearance_note": getattr(decision, "appearance_note", ""),
        "sample_located": bool(getattr(decision, "sample_located", False)),
        "confidence": float(getattr(decision, "confidence", 0.0) or 0.0),
        "reason": getattr(decision, "reason", ""),
    }
    profile = _attach_alignment_center_mode(profile)
    collector_._sample_profile = profile
    logger.info(
        "[样品描述] "
        f"located={profile['sample_located']} conf={profile['confidence']:.2f} "
        f"target={profile['visible_target']} | {profile['reason']}"
    )
    save_debug_screenshot(
        collector_,
        "sample_describe",
        "粗对中前样品形貌描述",
        extra_info=(
            f"visible_target={profile['visible_target']}\n"
            f"shape={profile['shape_description']}\n"
            f"center_feature={profile['center_feature']}\n"
            f"reason={profile['reason']}"
        ),
    )
    return profile


def _cv_hint_step4_vertical(
    screenshot,
    tolerance_px: float,
    collector_: TrajectoryCollector | None = None,
) -> dict:
    profile = getattr(collector_, "_sample_profile", None) if collector_ is not None else None
    alignment_center = _infer_alignment_center_mode(profile)
    effective_tolerance = min(tolerance_px, STEP4_BALL_TOP_ALIGN_TOLERANCE_PX) if alignment_center == "ball_top" else tolerance_px
    result = check_sample_vs_red_line_vertical(
        img=screenshot,
        region=SELECTED_ROI_REGION,
        tolerance_px=effective_tolerance,
        anchor_template_path=STEP4_ANCHOR_TEMPLATE_PATH if STEP4_USE_TEMPLATE else None,
        sample_offset_up_px=STEP4_SAMPLE_OFFSET_UP_PX if STEP4_USE_TEMPLATE else None,
        template_match_threshold=STEP4_TEMPLATE_MATCH_THRESHOLD,
        alignment_center=alignment_center,
    )
    if result is None:
        return {"detected": False, "aligned": False, "alignment_center_mode": alignment_center}
    button_hint = result.side if result.side in ("up", "down") else "none"
    cv_trust = "low"
    warning = (
        "CV hint may be biased by glue, fixture, or support structures. "
        "Do not follow it blindly; judge the real sample body from the screenshot."
    )
    if alignment_center == "ball_top":
        cv_trust = "high"
        warning = (
            "Probe/ball-tip mode: CV uses the top sphere center as Y reference. "
            "If the sphere center is above the crosshair in the image, use direction=down; "
            "if it is below the crosshair, use direction=up."
        )
    return {
        "detected": True,
        "aligned": result.side == "aligned",
        "side": result.side,
        "suggested_button_direction": button_hint,
        "alignment_center_mode": alignment_center,
        "button_mapping_note": "side=up 表示样品对中点在红十字中心下方，需要点击 up；side=down 表示对中点在红十字中心上方，需要点击 down。",
        "move_amount_px": getattr(result, "move_amount_px", None),
        "signed_error_note": (
            "side=up means sample center is below crosshair; side=down means sample center is above crosshair"
        ),
        "move_instruction": result.move_instruction(),
        "trust_level": cv_trust,
        "use_as": "rough_reference_only",
        "warning": warning,
    }


def _cv_hint_horizontal(screenshot, tolerance_px: float) -> dict:
    result = check_sample_vs_red_line(
        img=screenshot,
        region=SELECTED_ROI_REGION,
        tolerance_px=tolerance_px,
    )
    if result is None:
        return {"detected": False, "aligned": False}
    button_hint = (
        "right"
        if result.side == "left"
        else "left"
        if result.side == "right"
        else "none"
    )
    return {
        "detected": True,
        "aligned": result.side == "aligned",
        "sample_side": result.side,
        "suggested_button_direction": button_hint,
        "move_amount_px": result.move_amount_px,
        "move_instruction": result.move_instruction(),
        "warning": (
            "CV hint may be biased by glue or support structures; "
            "model should judge the real sample body from the screenshot."
        ),
    }


def _agent_align_sample_axis(
    collector_: TrajectoryCollector,
    *,
    task_name: str,
    step_label: str,
    axis_name: str,
    view_angle: str,
    allowed_directions: list[str],
    step_size_input: tuple[float, float],
    step_size_const_name: str,
    cache_attr: str,
    btn_up: tuple[float, float] | None = None,
    btn_down: tuple[float, float] | None = None,
    btn_left: tuple[float, float] | None = None,
    btn_right: tuple[float, float] | None = None,
    max_iterations: int | None,
    tolerance_px: float,
    cv_hint_fn,
    debug_prefix: str,
) -> None:
    _require_agent_step_size_coord(step_size_input, step_size_const_name)
    last_direction: str | None = None
    same_direction_count = 0
    last_step_size: float | int | str | None = None

    def _wait_stable() -> None:
        wait_ui_ready(
            collector_=collector_,
            description=f"{step_label}：等待 Agent 对中移动生效",
            use_region=False,
            seconds=1.5,
        )

    def build_inputs(iteration: int, screenshot) -> dict:
        sample_def = _get_sample_definition(collector_)
        center_mode = _infer_alignment_center_mode(sample_def)
        effective_tolerance_px = (
            min(tolerance_px, STEP4_BALL_TOP_ALIGN_TOLERANCE_PX)
            if step_label == "第四步" and center_mode == "ball_top"
            else tolerance_px
        )
        step4_rules = None
        if step_label == "第四步" and center_mode == "ball_top":
            step4_rules = (
                "探针/球头模式：红十字横线+竖线交点必须落在顶部圆球的球心上。"
                "不要把球与杆连接处、滚花金属段或杆身中段当作已对准。"
                "若圆球球心在截图中高于红十字中心（球在横线上方），必须 direction=down；"
                "若圆球球心在截图中低于红十字中心（球在横线下方），必须 direction=up；"
                f"只有球心与红十字中心上下误差不超过 {effective_tolerance_px:g}px 时才 proceed。"
            )
        return {
            "prompt_version": "sample_alignment_v20260707_probe_ball_top_v10",
            "task": "sample_alignment",
            "step": step_label,
            "axis": axis_name,
            "view_angle": view_angle,
            "iteration": iteration,
            "allowed_directions": allowed_directions,
            "tolerance_px": effective_tolerance_px,
            "alignment_center_mode": center_mode,
            "step4_center_rules": step4_rules,
            "alignment_goal": {
                "target_reference": "红色水平线和红色竖线的交点，即红十字中心",
                "goal": "先在预览图中定位 session_sample_profile 描述的真实样品主体，再把它调节到红十字中心",
                "workflow": [
                    "1. 根据 session_sample_profile 在截图中找到真实样品主体",
                    "2. 判断样品中心相对红十字中心的偏差方向",
                    "3. 用 Sample 轴按钮把样品中心移到红十字中心附近",
                ],
                "step4_axis": "第四步只修正样品中心相对红十字中心的上下偏差",
                "step5_step7_axis": "第五步/第七步只修正样品中心相对红十字中心的左右偏差",
            },
            "session_sample_profile": sample_def,
            "sample_definition": sample_def,
            "cv_hint": cv_hint_fn(screenshot),
            "previous_direction": last_direction,
            "previous_step_size": last_step_size,
            "same_direction_count": same_direction_count,
            "allowed_step_size_range": [200, 500] if step_label in {"第四步", "第五步", "第七步"} else None,
            "axis_button_mapping": (
                {
                    "axis": "Sample Y",
                    "direction_field_means": "button_to_click",
                    "screen_motion": {
                        "direction=up": "使真实样品中心向红十字中心方向上移",
                        "direction=down": "使真实样品中心向红十字中心方向下移",
                    },
                    "rule": (
                        "样品中心低于红十字中心时输出 up；"
                        "样品中心高于红十字中心时输出 down。"
                    ),
                }
                if step_label == "第四步"
                else None
            ),
            "step_size_rule": (
                f"{step_label} 粗对中调节时，如果 status=adjust，step_size 必须在 200 到 500 之间；"
                "这里允许更大胆，不要过度保守。只有已经接近或需要 proceed/wait/abort 时才不要继续移动。"
                if step_label in {"第四步", "第五步", "第七步"}
                else None
            ),
        }

    def apply_decision(decision, _screenshot) -> None:
        nonlocal last_direction, last_step_size, same_direction_count
        hint = cv_hint_fn(_screenshot)
        suggested_direction = hint.get("suggested_button_direction")
        if (
            suggested_direction in allowed_directions
            and getattr(decision, "direction", None) != suggested_direction
        ):
            if (
                step_label == "第四步"
                and hint.get("alignment_center_mode") == "ball_top"
                and hint.get("detected")
                and not hint.get("aligned")
            ):
                old_direction = getattr(decision, "direction", None)
                decision.direction = suggested_direction
                decision.reason = (
                    f"{getattr(decision, 'reason', '')} | "
                    f"探针/球头模式方向保护：CV 检测球心相对红十字中心应 {suggested_direction}，"
                    f"修正模型方向 {old_direction}→{suggested_direction}"
                )
                logger.warning(
                    f"[{step_label}] 球头模式修正 Agent 方向 {old_direction}→{suggested_direction}; "
                    f"hint={hint}"
                )
            else:
                logger.info(
                    f"[{step_label}] Agent 方向 {getattr(decision, 'direction', None)} "
                    f"与 CV 建议 {suggested_direction} 不一致，尊重模型视觉判断继续执行。hint={hint}"
                )

        direction = getattr(decision, "direction", "none")
        if direction in allowed_directions:
            if direction == last_direction:
                same_direction_count += 1
            else:
                last_direction = direction
                same_direction_count = 1
            if (
                step_label == "第四步"
                and STEP4_AGENT_MAX_SAME_DIRECTION_CLICKS is not None
                and same_direction_count > STEP4_AGENT_MAX_SAME_DIRECTION_CLICKS
            ):
                raise RuntimeError(
                    f"[{step_label}] 连续 {same_direction_count} 次都要求向 {direction} 调节，"
                    "疑似识别点、按钮方向或模型判断异常，已停止以避免过调。"
                )
            last_step_size = getattr(decision, "step_size", None)

        save_debug_screenshot(
            collector_,
            debug_prefix,
            f"agent_{decision.direction}_{decision.step_size}",
            extra_info=f"reason={decision.reason}\n",
        )
        apply_alignment_move(
            collector_,
            decision.direction,
            decision.step_size,
            int(decision.click_count),
            f"{step_label}：Agent 对中",
            step_size_input=step_size_input,
            btn_up=btn_up,
            btn_down=btn_down,
            btn_left=btn_left,
            btn_right=btn_right,
            cache_attr=cache_attr,
        )

    def on_proceed(_decision) -> bool:
        screenshot = collector_.get_observation()
        hint = cv_hint_fn(screenshot)
        if hint.get("aligned"):
            logger.info(f"[{step_label}] Agent + CV 确认已对齐")
            return True
        if hint.get("alignment_center_mode") == "ball_top":
            logger.warning(
                f"[{step_label}] 探针球头模式：CV 未明确确认球心对齐，拒绝 Agent proceed。"
                f"hint={hint}, reason={getattr(_decision, 'reason', '')}"
            )
            return False
        confidence = float(getattr(_decision, "confidence", 0.0) or 0.0)
        if confidence >= STEP457_AGENT_PROCEED_MIN_CONFIDENCE:
            logger.warning(
                f"[{step_label}] Agent 请求 proceed（容差 {tolerance_px}px），"
                f"confidence={confidence:.2f}，尊重模型判断继续: "
                f"hint={hint}, reason={getattr(_decision, 'reason', '')}"
            )
            return True
        logger.warning(
            f"[{step_label}] Agent 请求 proceed 但置信度不足且 CV 未确认对齐: "
            f"confidence={confidence:.2f}, hint={hint}"
        )
        return False

    run_agent_adjustment_loop(
        collector_,
        task_name=task_name,
        prompt="prompts/adjust_sample_alignment.md",
        max_iterations=max_iterations,
        build_inputs=build_inputs,
        get_screenshot=lambda: collector_.get_observation(),
        apply_decision=apply_decision,
        wait_after_apply=_wait_stable,
        on_proceed=on_proceed,
    )


def _align_sample_y_to_crosshair(
    collector_: TrajectoryCollector,
    btn_up: tuple[float, float],
    btn_down: tuple[float, float],
    max_iterations: int | None = None,
    tolerance_px: float = STEP457_ALIGN_TOLERANCE_PX,
) -> None:
    """
    第四步：判断样品中心是否与红色横线重合，若不在则点击上下按钮直到对齐。
    Agent 模式：模型决定 up/down、step size、点击次数及是否进入下一步。
    """
    if agent_enabled():
        _agent_align_sample_axis(
            collector_,
            task_name="step4_y_align",
            step_label="第四步",
            axis_name="Sample Y",
            view_angle="0° VLC预览",
            allowed_directions=["up", "down"],
            step_size_input=STEP4_SAMPLE_Y_STEP_SIZE,
            step_size_const_name="STEP4_SAMPLE_Y_STEP_SIZE",
            cache_attr="_last_step4_y_step_size",
            btn_up=btn_up,
            btn_down=btn_down,
            max_iterations=max_iterations if max_iterations is not None else STEP457_ALIGN_MAX_AGENT_ITERATIONS,
            tolerance_px=tolerance_px,
            cv_hint_fn=lambda shot: _cv_hint_step4_vertical(shot, tolerance_px, collector_),
            debug_prefix="step4_align_live",
        )
        return

    _align_sample_y_to_crosshair_legacy(
        collector_, btn_up, btn_down, max_iterations, tolerance_px
    )


def _align_sample_y_to_crosshair_legacy(
    collector_: TrajectoryCollector,
    btn_up: tuple[float, float],
    btn_down: tuple[float, float],
    max_iterations: int | None = None,
    tolerance_px: float = STEP457_ALIGN_TOLERANCE_PX,
) -> None:
    """第四步 CV 规则回退。"""
    it = 0
    last_side: str | None = None
    same_direction_count = 0
    while max_iterations is None or it < max_iterations:
        it += 1
        screenshot = collector_.get_observation()
        collector_.last_screenshot = screenshot
        save_debug_screenshot(
            collector_,
            "step4_align_live",
            f"iter{it}_start",
            extra_info=f"iteration={it}\nstatus=start",
        )

        alignment_center = _infer_alignment_center_mode(getattr(collector_, "_sample_profile", None))
        result = check_sample_vs_red_line_vertical(
            img=screenshot,
            region=SELECTED_ROI_REGION,
            tolerance_px=tolerance_px,
            anchor_template_path=STEP4_ANCHOR_TEMPLATE_PATH if STEP4_USE_TEMPLATE else None,
            sample_offset_up_px=STEP4_SAMPLE_OFFSET_UP_PX if STEP4_USE_TEMPLATE else None,
            template_match_threshold=STEP4_TEMPLATE_MATCH_THRESHOLD,
            alignment_center=alignment_center,
            save_debug_path=os.path.join(CURR_DIR, "output", "step4_y_align_debug", f"iter{it:02d}.png"),
        )

        if result is None:
            logger.warning(f"[第四步] 第 {it} 次：未检测到横线或样品，跳过")
            time_sleep(1.0)
            continue

        logger.info(f"[第四步] 第 {it} 次：{result.move_instruction()}")

        if result.side == "aligned":
            logger.info("[第四步] 样品已垂直对齐到十字线")
            return

        if result.side == last_side:
            same_direction_count += 1
        else:
            last_side = result.side
            same_direction_count = 1
        if same_direction_count > STEP4_MAX_SAME_DIRECTION_CLICKS:
            logger.warning(
                f"[第四步] 连续 {same_direction_count} 次都要求向 {result.side} 调节，"
                "疑似识别点或按钮方向异常，停止第四步上下调节并继续后续流程"
            )
            return

        if result.side == "up":
            dx, dy = btn_up
            collector_.execute_action(
                action="click",
                x=dx,
                y=dy,
                step_instruction="第四步：样品在横线下方，点击 Sample Y 上移按钮",
            )
        else:
            dx, dy = btn_down
            collector_.execute_action(
                action="click",
                x=dx,
                y=dy,
                step_instruction="第四步：样品在横线上方，点击 Sample Y 下移按钮",
            )

        wait_ui_ready(
            collector_=collector_,
            description="等待样品移动完成",
            use_region=False,
            seconds=1.5,
        )

    logger.warning("[第四步] 达到最大迭代仍未垂直对齐，继续后续流程")

def _align_sample_to_red_line(
    collector_: TrajectoryCollector,
    btn_left: tuple[float, float],
    btn_right: tuple[float, float],
    step_name: str,
    max_iterations: int | None = None,
    tolerance_px: float = STEP457_ALIGN_TOLERANCE_PX,
    save_debug_dir: str | None = None,
    verify_with_probe_on_first_aligned: bool = False,
    *,
    step_size_input: tuple[float, float] | None = None,
    step_size_const_name: str = "",
    cache_attr: str = "",
    view_angle: str = "0°",
    task_suffix: str = "z",
) -> None:
    """
    通用：判断样品是否与红线重合，若不在则点击对应左右按钮直到对齐。
    Agent 模式：模型决定 left/right、step size、点击次数及是否进入下一步。
    """
    if agent_enabled():
        if step_size_input is None:
            raise RuntimeError(f"[{step_name}] Agent 模式缺少 step_size_input 配置")
        _agent_align_sample_axis(
            collector_,
            task_name=f"step{task_suffix}_align",
            step_label=step_name,
            axis_name=f"Sample {'Z' if task_suffix == '5' else 'X'}",
            view_angle=view_angle,
            allowed_directions=["left", "right"],
            step_size_input=step_size_input,
            step_size_const_name=step_size_const_name,
            cache_attr=cache_attr,
            btn_left=btn_left,
            btn_right=btn_right,
            max_iterations=max_iterations,
            tolerance_px=tolerance_px,
            cv_hint_fn=lambda shot: _cv_hint_horizontal(shot, tolerance_px),
            debug_prefix=f"{step_name}_align",
        )
        return

    _align_sample_to_red_line_legacy(
        collector_,
        btn_left,
        btn_right,
        step_name,
        max_iterations if max_iterations is not None else 20,
        tolerance_px,
        save_debug_dir,
        verify_with_probe_on_first_aligned,
    )


def _align_sample_to_red_line_legacy(
    collector_: TrajectoryCollector,
    btn_left: tuple[float, float],
    btn_right: tuple[float, float],
    step_name: str,
    max_iterations: int = 20,
    tolerance_px: float = STEP457_ALIGN_TOLERANCE_PX,
    save_debug_dir: str | None = None,
    verify_with_probe_on_first_aligned: bool = False,
) -> None:
    """
    通用 CV 规则回退：判断样品是否与红线重合，若不在则点击对应左右按钮直到对齐。
    """
    prev_side: str | None = None
    prev_move_amount: float | None = None
    for it in range(max_iterations):
        screenshot = collector_.get_observation()
        collector_.last_screenshot = screenshot

        debug_path = None
        locator_debug_path = None
        if save_debug_dir:
            os.makedirs(save_debug_dir, exist_ok=True)
            os.makedirs(SAMPLE_LOCATOR_LIVE_DEBUG_DIR, exist_ok=True)
            ts = datetime.datetime.now().strftime('%H%M%S_%f')[:-3]
            debug_path = os.path.join(
                save_debug_dir,
                f"{step_name}_alignment_overview_{ts}_{it}.png",
            )
            locator_debug_path = os.path.join(
                SAMPLE_LOCATOR_LIVE_DEBUG_DIR,
                f"{step_name}_sample_locator_{ts}_{it}.png",
            )
            logger.info(f"[{step_name}] 找样品点调试图前缀: {os.path.splitext(locator_debug_path)[0]}")
            try:
                screenshot.save(os.path.join(SAMPLE_LOCATOR_LIVE_DEBUG_DIR, f"{step_name}_screen_{ts}_{it}.png"))
            except Exception as e:
                logger.warning(f"[{step_name}] 保存找样品点原始截图失败: {e}")

        result = check_sample_vs_red_line(
            img=screenshot,
            region=SELECTED_ROI_REGION,
            tolerance_px=tolerance_px,
            save_debug_path=locator_debug_path,
        )

        # 按 alignment_utils 逻辑保存带标注的调试图（红线 + 物品台中心竖线）
        if save_debug_dir and debug_path:
            try:
                process_alignment_image(
                    img=screenshot,
                    region=SELECTED_ROI_REGION,
                    tolerance_px=tolerance_px,
                    output_path=debug_path,
                )
            except Exception as e:
                logger.warning(f"[{step_name}] 保存对齐调试图失败: {e}")

        if result is None:
            # 兜底：只试探一次（右移1次再左移1次复位），用运动差分估计样品在红线哪一侧
            probe = _probe_side_by_single_horizontal_motion(
                collector_=collector_,
                btn_right=btn_right,
                btn_left=btn_left,
                region=SELECTED_ROI_REGION,
                tolerance_px=tolerance_px,
                debug_dir=ALIGN_PROBE_DEBUG_DIR,
                debug_tag=f"{step_name}_{it+1}",
            )
            if probe is None:
                logger.warning(f"[{step_name}] 第 {it + 1} 次：未检测到红线或样品，且试探失败，跳过")
                save_debug_screenshot(
                    collector_,
                    f"{step_name}_align_live",
                    f"iter{it+1}_probe_failed",
                    extra_info=f"iteration={it+1}\nstatus=probe_failed",
                )
                time_sleep(1.0)
                continue
            side, move_amount = probe
            logger.info(f"[{step_name}] 第 {it + 1} 次：试探推断 side={side}, move≈{move_amount:.1f}px")
            if side == "aligned":
                logger.info(f"[{step_name}] 样品已对齐到红色竖线（试探判断）")
                return
            result_side = side
        else:
            result_side = result.side

        # 明确输出：往哪边移动、移动多少
        if result is not None:
            logger.info(f"[{step_name}] 第 {it + 1} 次：{result.move_instruction()}")
            move_amount_px = result.move_amount_px
            move_text = result.move_instruction()
        else:
            move_amount_px = move_amount
            if result_side == "left":
                move_text = f"样品在红线左侧，需向右移动约 {move_amount_px:.0f}px（试探）"
            else:
                move_text = f"样品在红线右侧，需向左移动约 {move_amount_px:.0f}px（试探）"
            logger.info(f"[{step_name}] 第 {it + 1} 次：{move_text}")
        save_debug_screenshot(
            collector_,
            f"{step_name}_align",
            f"iter{it+1}_{result_side}",
            extra_info=f"side={result_side}\nmove_amount_px={move_amount_px}\n{move_text}",
        )

        # 抖动抑制：若连续两次出现左右反向且幅度都很小，判定已基本稳定，避免来回点
        if (
            prev_side in ("left", "right")
            and result_side in ("left", "right")
            and prev_side != result_side
            and prev_move_amount is not None
            and prev_move_amount <= ALIGN_SIDE_FLIP_SUPPRESS_PX
            and move_amount_px <= ALIGN_SIDE_FLIP_SUPPRESS_PX
        ):
            logger.info(
                f"[{step_name}] 检测到小幅左右反复（{prev_move_amount:.1f}px -> {move_amount_px:.1f}px），判定稳定停止调节"
            )
            return

        if result is not None and result.side == "aligned":
            # 可选复核：首轮“已对齐”时先做一次左右试探，避免误判导致未执行 X 轴调整
            if verify_with_probe_on_first_aligned and it == 0:
                probe = _probe_side_by_single_horizontal_motion(
                    collector_=collector_,
                    btn_right=btn_right,
                    btn_left=btn_left,
                    region=SELECTED_ROI_REGION,
                    tolerance_px=tolerance_px,
                    debug_dir=ALIGN_PROBE_DEBUG_DIR,
                    debug_tag=f"{step_name}_{it+1}_verify_aligned",
                )
                if probe is not None:
                    p_side, p_move = probe
                    logger.info(f"[{step_name}] 首轮已对齐复核结果: side={p_side}, move≈{p_move:.1f}px")
                    if p_side != "aligned":
                        result_side = p_side
                        move_amount_px = p_move
                        move_text = (
                            f"复核判定样品在红线左侧，需向右移动约 {move_amount_px:.0f}px"
                            if result_side == "left"
                            else f"复核判定样品在红线右侧，需向左移动约 {move_amount_px:.0f}px"
                        )
                        logger.info(f"[{step_name}] 采用复核结果执行一次调整：{move_text}")
                        save_debug_screenshot(
                            collector_,
                            f"{step_name}_align",
                            f"iter{it+1}_verify_override_{result_side}",
                            extra_info=f"side={result_side}\nmove_amount_px={move_amount_px}\n{move_text}",
                        )
                    else:
                        logger.info(f"[{step_name}] 样品已对齐到红色竖线（复核确认）")
                        return
                else:
                    logger.info(f"[{step_name}] 样品已对齐到红色竖线（复核失败，按已对齐处理）")
                    return
            else:
                logger.info(f"[{step_name}] 样品已对齐到红色竖线")
                return

        # 按钮语义：样品在左需右移→点右按钮，样品在右需左移→点左按钮（与屏幕左右相反）
        if result_side == "left":
            # 样品在红线左侧，需使样品右移 → 点击右移按钮
            dx, dy = btn_right
            collector_.execute_action(
                action="click",
                x=dx,
                y=dy,
                step_instruction=f"{step_name}：样品在左，点击右移按钮使样品右移",
            )
        else:
            # 样品在红线右侧，需使样品左移 → 点击左移按钮
            dx, dy = btn_left
            collector_.execute_action(
                action="click",
                x=dx,
                y=dy,
                step_instruction=f"{step_name}：样品在右，点击左移按钮使样品左移",
            )
        collector_.last_screenshot = collector_.get_observation()
        save_debug_screenshot(
            collector_,
            f"{step_name}_align_live",
            f"iter{it+1}_after_click",
            extra_info=f"iteration={it+1}\nside={result_side}\naction=move_once",
        )

        wait_ui_ready(
            collector_=collector_,
            description="等待样品移动完成",
            use_region=False,
            seconds=1.5,
        )
        prev_side = result_side
        prev_move_amount = float(move_amount_px)

    logger.warning(f"[{step_name}] 达到最大迭代 {max_iterations} 次仍未对齐，继续后续流程")

def _probe_side_by_single_horizontal_motion(
    collector_: TrajectoryCollector,
    btn_right: tuple[float, float],
    btn_left: tuple[float, float],
    region: tuple[float, float, float, float],
    tolerance_px: float,
    debug_dir: str | None = None,
    debug_tag: str = "",
) -> tuple[str, float] | None:
    """
    只做一次水平试探：右移1次拍图，再左移1次复位。
    用 abs(I_right - I0) 的运动区域中心估计样品相对红线位置。
    返回 (side, move_px): side in {"left", "right", "aligned"}。
    """
    try:
        import cv2
        import numpy as np
    except Exception as e:
        logger.warning(f"[试探] 缺少图像依赖: {e}")
        return None

    def _save_probe_fail(
        reason: str,
        roi0_gray=None,
        roir_gray=None,
        diff_mask=None,
        red_x_val: float | None = None,
    ) -> None:
        if not debug_dir:
            return
        h0 = roi0_gray.shape[0] if roi0_gray is not None else 120
        w0 = roi0_gray.shape[1] if roi0_gray is not None else 160
        zero = np.zeros((h0, w0), dtype=np.uint8)
        _save_probe_debug_images(
            debug_dir=debug_dir,
            tag=f"{debug_tag or 'probe'}_{reason}",
            roi0=roi0_gray if roi0_gray is not None else zero,
            roir=roir_gray if roir_gray is not None else (roi0_gray if roi0_gray is not None else zero),
            diff_mask=diff_mask if diff_mask is not None else zero,
            red_x=0.0 if red_x_val is None else red_x_val,
            selected_bbox=None,
            selected_cx=None,
            diff_px=None,
            side=f"fail:{reason}",
        )

    img0 = collector_.get_observation()
    collector_.last_screenshot = img0
    red_pos = get_red_crosshair_position(img0, region=region)
    if red_pos is None:
        bgr0 = cv2.cvtColor(np.array(img0), cv2.COLOR_RGB2BGR)
        h0, w0 = bgr0.shape[:2]
        l0, t0, r0, b0 = region
        xx1, yy1 = int(l0 * w0), int(t0 * h0)
        xx2, yy2 = int(r0 * w0), int(b0 * h0)
        if xx2 > xx1 and yy2 > yy1:
            g0 = cv2.cvtColor(bgr0[yy1:yy2, xx1:xx2], cv2.COLOR_BGR2GRAY)
            _save_probe_fail("no_red_crosshair", roi0_gray=g0)
        else:
            _save_probe_fail("invalid_roi_before_probe")
        return None
    red_x, _ = red_pos

    # 右移一次
    collector_.execute_action(action="click", x=btn_right[0], y=btn_right[1], step_instruction="试探：右移1次")
    wait_ui_ready(collector_=collector_, description="试探右移后等待", use_region=False, seconds=0.6)
    img_r = collector_.get_observation()
    collector_.last_screenshot = img_r

    # 左移一次复位
    collector_.execute_action(action="click", x=btn_left[0], y=btn_left[1], step_instruction="试探：左移1次复位")
    wait_ui_ready(collector_=collector_, description="试探复位后等待", use_region=False, seconds=0.6)

    bgr0 = cv2.cvtColor(np.array(img0), cv2.COLOR_RGB2BGR)
    bgrr = cv2.cvtColor(np.array(img_r), cv2.COLOR_RGB2BGR)
    h, w = bgr0.shape[:2]
    l, t, r, b = region
    x1, y1 = int(l * w), int(t * h)
    x2, y2 = int(r * w), int(b * h)
    if x2 <= x1 or y2 <= y1:
        _save_probe_fail("invalid_roi_after_probe")
        return None

    g0 = cv2.cvtColor(bgr0[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
    gr = cv2.cvtColor(bgrr[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
    d = cv2.absdiff(gr, g0)
    _, dm = cv2.threshold(d, 18, 255, cv2.THRESH_BINARY)
    k = np.ones((3, 3), np.uint8)
    dm = cv2.morphologyEx(dm, cv2.MORPH_OPEN, k, iterations=1)
    dm = cv2.morphologyEx(dm, cv2.MORPH_CLOSE, k, iterations=1)

    contours, _ = cv2.findContours(dm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        _save_probe_fail("no_motion_contour", roi0_gray=g0, roir_gray=gr, diff_mask=dm, red_x_val=red_x)
        return None
    roi_h, roi_w = dm.shape[:2]
    roi_area = float(roi_h * roi_w)
    best = None
    best_area = 0.0
    for c in contours:
        area = float(cv2.contourArea(c))
        if area < max(8.0, roi_area * 0.0005):
            continue
        x, y, ww, hh = cv2.boundingRect(c)
        if x <= 1 or x + ww >= roi_w - 1:
            continue
        if area > best_area:
            best_area = area
            best = (x, y, ww, hh)
    if best is None:
        _save_probe_fail("no_valid_bbox", roi0_gray=g0, roir_gray=gr, diff_mask=dm, red_x_val=red_x)
        return None
    bx, by, bw, bh = best
    sample_cx = bx + bw / 2.0
    diff_px = sample_cx - red_x
    side = "aligned" if abs(diff_px) <= tolerance_px else ("left" if diff_px < 0 else "right")
    if debug_dir:
        _save_probe_debug_images(
            debug_dir=debug_dir,
            tag=debug_tag or "probe",
            roi0=g0,
            roir=gr,
            diff_mask=dm,
            red_x=red_x,
            selected_bbox=(bx, by, bw, bh),
            selected_cx=sample_cx,
            diff_px=diff_px,
            side=side,
        )
    if abs(diff_px) <= tolerance_px:
        return ("aligned", abs(diff_px))
    if diff_px < 0:
        return ("left", abs(diff_px))
    return ("right", abs(diff_px))

def _save_probe_debug_images(
    debug_dir: str,
    tag: str,
    roi0,
    roir,
    diff_mask,
    red_x: float,
    selected_bbox: tuple[int, int, int, int] | None,
    selected_cx: float | None,
    diff_px: float | None,
    side: str | None,
) -> None:
    """保存试探过程图：基准图、右移后图、差分掩码、选中点标注图。"""
    try:
        import cv2
        import numpy as np

        os.makedirs(debug_dir, exist_ok=True)
        ts = datetime.datetime.now().strftime("%H%M%S")
        safe_tag = "".join(c if c.isalnum() or c in "_-" else "_" for c in tag)[:40]
        prefix = f"{ts}_{safe_tag}" if safe_tag else ts

        cv2.imwrite(os.path.join(debug_dir, f"{prefix}_I0.png"), roi0)
        cv2.imwrite(os.path.join(debug_dir, f"{prefix}_Ir.png"), roir)
        cv2.imwrite(os.path.join(debug_dir, f"{prefix}_diff_mask.png"), diff_mask)

        ann = cv2.cvtColor(roir, cv2.COLOR_GRAY2BGR)
        rx = int(round(red_x))
        h, w = ann.shape[:2]
        cv2.line(ann, (rx, 0), (rx, h - 1), (0, 0, 255), 1)
        cv2.putText(ann, f"red_x={rx}", (max(2, rx + 4), 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)
        if selected_bbox is not None and selected_cx is not None:
            bx, by, bw, bh = selected_bbox
            cv2.rectangle(ann, (bx, by), (bx + bw, by + bh), (0, 255, 255), 1)
            scx = int(round(selected_cx))
            scy = int(round(by + bh / 2))
            cv2.circle(ann, (scx, scy), 4, (0, 255, 0), -1)
            diff_text = "n/a" if diff_px is None else f"{diff_px:.1f}"
            cv2.putText(
                ann,
                f"sample_x={scx} diff={diff_text} side={side or 'n/a'}",
                (6, max(20, by - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 255, 0),
                1,
            )
        cv2.imwrite(os.path.join(debug_dir, f"{prefix}_selected.png"), ann)
    except Exception as e:
        logger.warning(f"[试探] 保存过程图失败: {e}")

# ==================== Step 6 helpers ====================

def _step6_snap_to_nearest_mask_on_sample(
    mask_roi,
    ax: int,
    ay: int,
    radius: int,
    x_center: int,
    x_half_band: int,
) -> tuple[int, int]:
    """
    在锚点 (ax, ay) 附近，于二值 mask（白=255 为样品前景）上取离锚点最近的像素；
    仅考虑 |x - x_center| <= x_half_band，避免误吸到 ROI 内其它大块白区。
    若带内无前景：在 x_center 竖条上、锚点纵向外半径内找最近白像素；仍无则返回锚点。
    坐标均为 ROI 内像素。
    """
    import numpy as np

    h, w = mask_roi.shape[:2]
    if w <= 0 or h <= 0:
        return ax, ay
    x0 = max(0, ax - radius)
    x1m = min(w, ax + radius + 1)
    y0 = max(0, ay - radius)
    y1m = min(h, ay + radius + 1)
    patch = mask_roi[y0:y1m, x0:x1m]
    if patch.size == 0:
        return ax, ay
    cxp = ax - x0
    cyp = ay - y0
    ys, xs = np.where(patch > 127)
    if len(xs) == 0:
        return ax, ay
    gx = x0 + xs
    in_band = np.abs(gx - x_center) <= x_half_band
    ys_b, xs_b = ys[in_band], xs[in_band]
    if len(xs_b) == 0:
        xc = int(np.clip(x_center, 0, w - 1))
        col_y0, col_y1 = max(0, ay - radius), min(h, ay + radius + 1)
        col = mask_roi[col_y0:col_y1, xc]
        idx = np.where(col > 127)[0]
        if len(idx) == 0:
            return ax, ay
        rel_ay = ay - col_y0
        j = int(idx[np.argmin(np.abs(idx.astype(np.float32) - rel_ay))])
        return xc, col_y0 + j
    d2 = (xs_b.astype(np.float32) - cxp) ** 2 + (ys_b.astype(np.float32) - cyp) ** 2
    min_d2 = float(np.min(d2))
    sub = np.where(d2 == min_d2)[0]
    j = int(sub[np.argmin(ys_b[sub])])
    return int(x0 + xs_b[j]), int(y0 + ys_b[j])

def _step6_find_and_click_top_sample(
    collector_: TrajectoryCollector,
    region: tuple[float, float, float, float] = STEP6_TARGET_REGION,
    debug_dir: str = STEP6_TARGET_DEBUG_DIR,
) -> bool:
    """
    在右侧预览窗内检测样品位置并点击。优先使用新的视觉样品定位器，
    失败时回退到原来的第六步候选策略。
    """
    screenshot = collector_.get_observation()
    collector_.last_screenshot = screenshot
    os.makedirs(debug_dir, exist_ok=True)
    ts = datetime.datetime.now().strftime("%H%M%S")
    sample = locate_zeiss_visual_sample(
        screenshot,
        region=region,
        debug_path=os.path.join(debug_dir, f"{ts}_visual_sample.png"),
    )
    if sample is not None:
        try:
            w, h = screenshot.size
        except Exception:
            import numpy as np
            h, w = np.array(screenshot).shape[:2]
        nx = sample.center_x / w
        ny = sample.center_y / h
        logger.info(
            f"[第六步] 样品定位 method={sample.method} conf={sample.confidence:.2f} "
            f"top=({sample.center_x:.1f},{sample.center_y:.1f}) "
            f"middle=({sample.target_x:.1f},{sample.target_y:.1f}) norm=({nx:.6f},{ny:.6f})"
        )
        collector_.execute_action(
            action="click",
            x=nx,
            y=ny,
            step_instruction="第六步：点击识别到的样品位置",
        )
        wait_ui_ready(
            collector_=collector_,
            description="第六步：等待样品点击生效",
            use_region=False,
            seconds=1.0,
        )
        return True

    logger.warning("[第六步] 新样品定位算法未识别到样品，回退到旧候选策略")
    try:
        import cv2
        import numpy as np
    except Exception as e:
        logger.warning(f"[第六步] 缺少图像依赖，无法自动定位顶部样品: {e}")
        return False

    bgr = cv2.cvtColor(np.array(screenshot), cv2.COLOR_RGB2BGR)
    h, w = bgr.shape[:2]
    l, t, r, b = region
    x1, y1 = int(l * w), int(t * h)
    x2, y2 = int(r * w), int(b * h)
    roi = bgr[y1:y2, x1:x2].copy()
    if roi.size == 0:
        logger.warning("[第六步] 目标区域为空，跳过顶部样品点击")
        return False

    cv2.imwrite(os.path.join(debug_dir, f"{ts}_roi_raw.png"), roi)

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    # 暗色样品提取（二值化）
    _, mask = cv2.threshold(gray, STEP6_BINARY_THRESHOLD, 255, cv2.THRESH_BINARY_INV)
    mask = cv2.medianBlur(mask, 3)
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    cv2.imwrite(os.path.join(debug_dir, f"{ts}_roi_mask.png"), mask)

    roi_h, roi_w = roi.shape[:2]
    debug_img = roi.copy()

    # 1) 多尺度模板匹配，取最佳框
    template_path = STEP4_ANCHOR_TEMPLATE_PATH
    if template_path and os.path.exists(template_path):
        tmpl = cv2.imread(template_path, cv2.IMREAD_COLOR)
    else:
        tmpl = None
    best_loc = None
    best_wh = None
    best_score = -1.0
    if tmpl is not None:
        tgray_raw = cv2.cvtColor(tmpl, cv2.COLOR_BGR2GRAY)
        scales = [0.35, 0.45, 0.55, 0.70, 0.85, 1.00, 1.20, 1.40]
        for s in scales:
            tw = max(2, int(tgray_raw.shape[1] * s))
            th = max(2, int(tgray_raw.shape[0] * s))
            if tw > roi_w or th > roi_h:
                continue
            tgray = cv2.resize(
                tgray_raw,
                (tw, th),
                interpolation=cv2.INTER_AREA if s < 1.0 else cv2.INTER_LINEAR,
            )
            score_map = cv2.matchTemplate(gray, tgray, cv2.TM_CCOEFF_NORMED)
            _, max_val, _, max_loc = cv2.minMaxLoc(score_map)
            if max_val > best_score:
                best_score = float(max_val)
                best_loc = max_loc
                best_wh = (tw, th)

    use_template_rule = (
        best_loc is not None
        and best_wh is not None
        and best_score >= max(0.45, STEP6_TEMPLATE_MATCH_THRESHOLD - 0.10)
    )

    if use_template_rule:
        bx, by = best_loc
        bw, bh = best_wh
        cv2.rectangle(debug_img, (bx, by), (bx + bw, by + bh), (0, 255, 255), 2)
        cv2.putText(
            debug_img,
            f"tmpl={best_score:.3f}",
            (max(5, bx), max(18, by - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 255),
            1,
        )
        # 正式规则：模板框中心点向上固定 90 像素
        center_x_i = int(round(bx + bw / 2.0))
        center_y_i = int(round(by + bh / 2.0))
        anchor_x_i = center_x_i
        anchor_y_i = max(0, center_y_i - STEP6_CENTER_UP_PX)
        x_half_band = int(bw // 2 + STEP6_MASK_SNAP_X_MARGIN_PX)
        snap_x_i, snap_y_i = _step6_snap_to_nearest_mask_on_sample(
            mask,
            anchor_x_i,
            anchor_y_i,
            STEP6_MASK_SNAP_RADIUS_PX,
            center_x_i,
            x_half_band,
        )
        sel_cx_i, sel_cy_i = snap_x_i, snap_y_i
        sel_cx, sel_cy = float(sel_cx_i), float(sel_cy_i)

        cv2.circle(debug_img, (center_x_i, center_y_i), 3, (255, 0, 0), -1)
        cv2.circle(debug_img, (anchor_x_i, anchor_y_i), 4, (0, 165, 255), 1)
        cv2.circle(debug_img, (sel_cx_i, sel_cy_i), 5, (0, 0, 255), -1)
        cv2.drawMarker(debug_img, (sel_cx_i, sel_cy_i), (0, 0, 255), cv2.MARKER_CROSS, 16, 2)
        cv2.line(debug_img, (center_x_i, center_y_i), (anchor_x_i, anchor_y_i), (0, 165, 255), 1)
        if (snap_x_i, snap_y_i) != (anchor_x_i, anchor_y_i):
            cv2.line(debug_img, (anchor_x_i, anchor_y_i), (sel_cx_i, sel_cy_i), (0, 255, 0), 1)
        cv2.rectangle(
            debug_img,
            (
                max(0, anchor_x_i - STEP6_MASK_SNAP_RADIUS_PX),
                max(0, anchor_y_i - STEP6_MASK_SNAP_RADIUS_PX),
            ),
            (
                min(roi_w - 1, anchor_x_i + STEP6_MASK_SNAP_RADIUS_PX),
                min(roi_h - 1, anchor_y_i + STEP6_MASK_SNAP_RADIUS_PX),
            ),
            (128, 128, 128),
            1,
        )
        cv2.putText(
            debug_img,
            f"up{STEP6_CENTER_UP_PX} anchor=({anchor_x_i},{anchor_y_i}) snap=({sel_cx_i},{sel_cy_i})",
            (max(5, sel_cx_i + 6), max(15, sel_cy_i - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 0, 255),
            1,
        )
        cv2.imwrite(os.path.join(debug_dir, f"{ts}_selected.png"), debug_img)
        gx = x1 + sel_cx
        gy = y1 + sel_cy
    if not use_template_rule:
        # 兜底：原候选策略
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cx_ref = roi_w / 2.0
        max_dx = roi_w * STEP6_TARGET_MAX_CENTER_X_OFFSET_RATIO
        candidates: list[tuple[float, float, tuple[int, int, int, int]]] = []
        for c in contours:
            area = cv2.contourArea(c)
            if area < STEP6_TARGET_MIN_AREA or area > STEP6_TARGET_MAX_AREA:
                continue
            bx, by, bw, bh = cv2.boundingRect(c)
            cx = bx + bw / 2.0
            cy = by + bh / 2.0
            if abs(cx - cx_ref) > max_dx:
                continue
            if cy > roi_h * STEP6_TARGET_MAX_CENTER_Y_RATIO:
                continue
            candidates.append((cx, cy, (bx, by, bw, bh)))
            cv2.rectangle(debug_img, (bx, by), (bx + bw, by + bh), (0, 255, 255), 1)
        if not candidates:
            cv2.imwrite(os.path.join(debug_dir, f"{ts}_candidates_none.png"), debug_img)
            logger.warning("[第六步] 未检测到顶部样品候选，跳过自动点击")
            return False
        sel_cx, sel_cy, (bx, by, bw, bh) = min(candidates, key=lambda x: x[1])
        cv2.rectangle(debug_img, (bx, by), (bx + bw, by + bh), (0, 0, 255), 2)
        cv2.circle(debug_img, (int(sel_cx), int(sel_cy)), 4, (0, 0, 255), -1)
        cv2.putText(
            debug_img,
            f"fallback=({int(sel_cx)},{int(sel_cy)})",
            (max(5, int(sel_cx) + 6), max(15, int(sel_cy) - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 0, 255),
            1,
        )
        cv2.imwrite(os.path.join(debug_dir, f"{ts}_selected.png"), debug_img)
        gx = x1 + sel_cx
        gy = y1 + sel_cy

    nx = gx / w
    ny = gy / h
    logger.info(f"[第六步] 顶部样品目标点像素=({gx:.1f},{gy:.1f}) 归一化=({nx:.6f},{ny:.6f})")
    collector_.execute_action(
        action="click",
        x=nx,
        y=ny,
        step_instruction="第六步：点击胶水上方最上面的样品",
    )
    wait_ui_ready(
        collector_=collector_,
        description="第六步：等待顶部样品点击生效",
        use_region=False,
        seconds=1.0,
    )
    return True

# ==================== Step 8 helpers ====================

def _check_step8_params_all_green(screenshot) -> bool:
    """
    检查第八步右侧四行状态文字是否全部变为绿色。

    这些状态字会闪烁且笔画很细，不能用 ROI 平均颜色判断；这里改为统计
    ROI 内亮绿色像素占比，只要四个文字区域都达到阈值即认为完成。
    """
    try:
        import numpy as np
        img = np.array(screenshot)
        if len(img.shape) != 3:
            return False
        h, w = img.shape[:2]
        ratios: list[float] = []
        for idx, (left, top, right, bottom) in enumerate(STEP8_PARAM_CHECK_REGIONS, 1):
            x1 = int(max(0.0, min(1.0, left)) * w)
            y1 = int(max(0.0, min(1.0, top)) * h)
            x2 = int(max(0.0, min(1.0, right)) * w)
            y2 = int(max(0.0, min(1.0, bottom)) * h)
            if x2 <= x1 or y2 <= y1:
                return False
            roi = img[y1:y2, x1:x2, :3].astype(np.int16)
            r = roi[:, :, 0]
            g = roi[:, :, 1]
            b = roi[:, :, 2]
            green_mask = (g >= 90) & (g - r >= 25) & (g - b >= 25)
            ratio = float(green_mask.mean())
            ratios.append(ratio)
            if ratio < STEP8_PARAM_GREEN_MIN_RATIO:
                logger.info(
                    f"[第八步] 参数绿色检测未通过: idx={idx}, "
                    f"green_ratio={ratio:.4f}, threshold={STEP8_PARAM_GREEN_MIN_RATIO:.4f}, "
                    f"all={','.join(f'{v:.4f}' for v in ratios)}"
                )
                return False
        logger.info(f"[第八步] 参数绿色检测通过: ratios={','.join(f'{v:.4f}' for v in ratios)}")
        return True
    except Exception as e:
        logger.warning(f"[第八步] 检查参数绿色失败: {e}")
        return False


def _region_has_green_text(
    screenshot,
    region: tuple[float, float, float, float],
    min_ratio: float = 0.015,
) -> tuple[bool, float]:
    """检测固定区域内是否出现绿色文字，返回 (是否变绿, 绿色像素占比)。"""
    try:
        import numpy as np

        img = np.array(screenshot)
        if len(img.shape) != 3:
            return False, 0.0
        h, w = img.shape[:2]
        left, top, right, bottom = region
        x1 = int(max(0.0, min(1.0, left)) * w)
        y1 = int(max(0.0, min(1.0, top)) * h)
        x2 = int(max(0.0, min(1.0, right)) * w)
        y2 = int(max(0.0, min(1.0, bottom)) * h)
        if x2 <= x1 or y2 <= y1:
            return False, 0.0

        roi = img[y1:y2, x1:x2, :3].astype(np.int16)
        r = roi[:, :, 0]
        g = roi[:, :, 1]
        b = roi[:, :, 2]
        green_mask = (g >= 90) & (g - r >= 25) & (g - b >= 25)
        ratio = float(green_mask.mean())
        return ratio >= min_ratio, ratio
    except Exception as e:
        logger.warning(f"[绿色文字检测] 检查失败: {e}")
        return False, 0.0


def wait_for_green_text_region(
    collector_: TrajectoryCollector,
    region: tuple[float, float, float, float],
    description: str,
    timeout_s: float = 90.0,
    interval_s: float = 1.0,
    min_ratio: float = 0.015,
) -> bool:
    """轮询固定区域，直到文字变绿或超时。"""
    start = time.time()
    best_ratio = 0.0
    while time.time() - start < timeout_s:
        collector_.execute_action(
            action="wait",
            content=str(interval_s),
            step_instruction=description,
        )
        screenshot = collector_.get_observation()
        collector_.last_screenshot = screenshot
        ok, ratio = _region_has_green_text(screenshot, region, min_ratio=min_ratio)
        best_ratio = max(best_ratio, ratio)
        logger.info(f"[绿色文字检测] {description}: green_ratio={ratio:.4f}, threshold={min_ratio:.4f}")
        if ok:
            logger.info(f"[绿色文字检测] {description}: 已变绿")
            return True

    logger.warning(
        f"[绿色文字检测] {description}: 等待 {timeout_s:.0f}s 后仍未变绿，"
        f"best_ratio={best_ratio:.4f}，继续后续流程"
    )
    return False

# ==================== Step 9 / 15b helpers ====================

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

# ==================== Step 10 helpers ====================

def _step10_input_and_go(
    collector_: TrajectoryCollector,
    input_pos: tuple[0.583594, 0.768981],
    go_pos: tuple[0.59858, 0.772222],
    value: str,
    desc: str,
    double_click_input: bool = False,
    wait_after_go_s: float = 2.0,
) -> None:
    """在输入框输入值并点击 go。"""
    input_action = "doubleClick" if double_click_input else "click"
    collector_.execute_action(action=input_action, x=input_pos[0], y=input_pos[1], step_instruction=f"{desc}：点击输入框")
    time_sleep(0.15)
    collector_.execute_action(action="press", content='"ctrl" + "a"', step_instruction=f"{desc}：全选")
    time_sleep(0.05)
    collector_.execute_action(action="press", content='"backspace"', step_instruction=f"{desc}：清空")
    time_sleep(0.05)
    for ch in value:
        collector_.execute_action(action="press", content=f'"{ch}"', step_instruction=f"{desc}：输入 {ch}")
        time_sleep(0.05)
    time_sleep(0.1)
    collector_.execute_action(action="click", x=go_pos[0], y=go_pos[1], step_instruction=f"{desc}：点击 go")
    wait_ui_ready(collector_=collector_, description=f"{desc}：等待 go 生效", use_region=False, seconds=wait_after_go_s)

def _step10_wait_theta_rotation(collector_: TrajectoryCollector, desc: str) -> None:
    """Sample theta 切换后等待右侧 Side View 投影视图更新。"""
    wait_ui_ready(
        collector_=collector_,
        description=f"{desc}：等待投影视图切换",
        use_region=True,
        use_sem_region=False,
        region_left=STEP9_SAMPLE_CROP_REGION[0],
        region_top=STEP9_SAMPLE_CROP_REGION[1],
        region_right=STEP9_SAMPLE_CROP_REGION[2],
        region_bottom=STEP9_SAMPLE_CROP_REGION[3],
        seconds=15.0,
        interval=0.5,
        wait_for_stable=False,
    )

def _step10_projection_location_usable(
    location,
    img_w: int,
    img_h: int,
    alignment_mode: str = "auto",
) -> bool:
    """过滤贴边、底部 holder 等误检。"""
    if location is None:
        return False
    rel_x = float(location.center_x) / max(1, img_w)
    rel_y = float(location.center_y) / max(1, img_h)
    roi_l, roi_t, roi_r, roi_b = STEP9_SAMPLE_CROP_REGION
    roi_w = max(1e-6, roi_r - roi_l)
    roi_h = max(1e-6, roi_b - roi_t)
    rel_x_in_roi = (rel_x - roi_l) / roi_w
    rel_y_in_roi = (rel_y - roi_t) / roi_h
    if rel_x_in_roi < STEP10_PROJECTION_SAMPLE_EDGE_MARGIN_RATIO:
        return False
    if rel_x_in_roi > 1.0 - STEP10_PROJECTION_SAMPLE_EDGE_MARGIN_RATIO:
        return False
    holder_ratio = 0.42 if alignment_mode == "ball_top" else STEP10_PROJECTION_HOLDER_Y_RATIO
    if rel_y_in_roi > holder_ratio:
        return False
    return True

def _step10_detect_projection_sample_for_centering(screenshot, collector_=None):
    """
    第十步专用投影样品检测。

    支持右侧 Side View 中偏暗或偏亮的灰色细竖线样品；排除贴边竖线与底部黑色 holder。
    探针/球头模式优先检测 ROI 上部圆球，避免误点夹具底座。
    """
    import cv2
    import numpy as np
    from types import SimpleNamespace

    profile = getattr(collector_, "_sample_profile", None) if collector_ is not None else None
    alignment_mode = _infer_alignment_center_mode(profile)
    if alignment_mode in ("ball_top", "auto"):
        sphere_loc = detect_projection_sphere_top(screenshot, STEP9_SAMPLE_CROP_REGION)
        if sphere_loc is not None:
            img_w, img_h = screenshot.size
            if _step10_projection_location_usable(sphere_loc, img_w, img_h, alignment_mode):
                logger.info(
                    f"[第十步] 探针球头投影检测: center=({sphere_loc.center_x / img_w:.4f},"
                    f"{sphere_loc.center_y / img_h:.4f}), confidence={sphere_loc.confidence:.3f}"
                )
                return SimpleNamespace(
                    center_x=float(sphere_loc.center_x),
                    center_y=float(sphere_loc.center_y),
                    bbox=sphere_loc.bbox,
                    confidence=sphere_loc.confidence,
                    method=sphere_loc.method,
                )
        if alignment_mode == "ball_top":
            logger.warning("[第十步] ball_top 模式未检出顶部圆球，继续尝试竖向候选并偏向上部")

    img_rgb = np.array(screenshot)
    if img_rgb.ndim != 3:
        return detect_zeiss_projection_sample(screenshot, region=STEP9_SAMPLE_CROP_REGION)
    bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    img_h, img_w = bgr.shape[:2]
    left, top, right, bottom = STEP9_SAMPLE_CROP_REGION
    x1 = int(np.clip(left, 0.0, 1.0) * img_w)
    y1 = int(np.clip(top, 0.0, 1.0) * img_h)
    x2 = int(np.clip(right, 0.0, 1.0) * img_w)
    y2 = int(np.clip(bottom, 0.0, 1.0) * img_h)
    roi = bgr[y1:y2, x1:x2]
    roi_h, roi_w = roi.shape[:2]
    if roi_h < 80 or roi_w < 80:
        return detect_zeiss_projection_sample(screenshot, region=STEP9_SAMPLE_CROP_REGION)

    b = roi[:, :, 0].astype(np.int16)
    g = roi[:, :, 1].astype(np.int16)
    r = roi[:, :, 2].astype(np.int16)
    ui_mask = ((r > 145) & (r > g + 35) & (r > b + 35)) | ((b > 105) & (b > r + 20) & (b > g + 5))
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY).astype(np.float32)
    valid = ~ui_mask
    fill_value = float(np.median(gray[valid])) if np.any(valid) else float(np.median(gray))
    gray[ui_mask] = fill_value

    core_top = int(roi_h * 0.16)
    core_bottom = int(roi_h * 0.90)
    core = gray[core_top:core_bottom, :]
    if core.size == 0:
        return detect_zeiss_projection_sample(screenshot, region=STEP9_SAMPLE_CROP_REGION)

    # 灰/黑样品：同时用 |gray-bg|（灰色细线）与 max(0,bg-gray)（黑色样品）。
    bg = cv2.GaussianBlur(
        gray,
        (0, 0),
        sigmaX=max(25.0, roi_w * 0.065),
        sigmaY=max(8.0, roi_h * 0.018),
    )
    abs_contrast = np.abs(gray - bg)
    dark_only = np.maximum(0.0, bg - gray)
    enhanced = np.maximum(abs_contrast, dark_only)
    core_enhanced = enhanced[core_top:core_bottom, :]
    col_score = np.percentile(core_enhanced, 78, axis=0)
    kernel_w = max(5, min(19, (roi_w // 120) | 1))
    kernel = np.ones(kernel_w, dtype=np.float32) / float(kernel_w)
    dark_score = np.convolve(col_score, kernel, mode="same")
    max_dark = float(np.max(dark_score)) if dark_score.size else 0.0
    if max_dark < 0.6:
        fallback = detect_zeiss_projection_sample(screenshot, region=STEP9_SAMPLE_CROP_REGION)
        if _step10_projection_location_usable(fallback, img_w, img_h, alignment_mode):
            logger.info("[第十步] 主检测弱对比，回退 projection_column_adaptive 成功")
            return fallback
        return None

    threshold = max(0.8, float(np.percentile(dark_score, 72)), max_dark * 0.24)
    cols = np.where(dark_score >= threshold)[0]
    if len(cols) == 0:
        fallback = detect_zeiss_projection_sample(screenshot, region=STEP9_SAMPLE_CROP_REGION)
        if _step10_projection_location_usable(fallback, img_w, img_h, alignment_mode):
            logger.info("[第十步] 无列候选，回退 projection_column_adaptive 成功")
            return fallback
        return None

    runs: list[tuple[int, int]] = []
    start = int(cols[0])
    prev = int(cols[0])
    merge_gap = max(4, roi_w // 140)
    for col in cols[1:]:
        col = int(col)
        if col - prev <= merge_gap:
            prev = col
            continue
        runs.append((start, prev))
        start = prev = col
    runs.append((start, prev))

    candidates = []
    min_width = max(8, int(roi_w * STEP10_PROJECTION_SAMPLE_MIN_WIDTH_RATIO))
    max_width = max(28, int(roi_w * STEP10_PROJECTION_SAMPLE_MAX_WIDTH_RATIO))
    expected_width = max(18.0, roi_w * STEP10_PROJECTION_SAMPLE_EXPECTED_WIDTH_RATIO)
    edge_margin_x = int(roi_w * STEP10_PROJECTION_SAMPLE_EDGE_MARGIN_RATIO)
    roi_center_x = roi_w / 2.0
    for run_left, run_right in runs:
        # 稍微外扩，避免阈值只截到样品中间最暗的一段。
        pad = max(2, int((run_right - run_left + 1) * 0.12))
        run_left = max(0, run_left - pad)
        run_right = min(roi_w - 1, run_right + pad)
        width = run_right - run_left + 1
        if width < min_width or width > max_width:
            continue
        # Side View 左右边框、按钮边缘、红框边缘常出现很暗的竖线，但绝不是样品。
        # 第十步只需要对中图像内部的灰色样品主体，贴边候选直接丢弃。
        if run_left < edge_margin_x or run_right > roi_w - edge_margin_x:
            logger.info(
                f"[第十步] 丢弃贴边竖向候选: rel_x={((run_left + run_right) / 2.0) / max(1, roi_w):.3f}, "
                f"w={width}"
            )
            continue

        inside = core[:, run_left:run_right + 1]
        inside_enhanced = core_enhanced[:, run_left:run_right + 1]
        band = max(12, min(60, width))
        left_bg = core[:, max(0, run_left - band):run_left]
        right_bg = core[:, run_right + 1:min(roi_w, run_right + 1 + band)]
        bg_parts = [part for part in (left_bg, right_bg) if part.size > 0]
        local_bg = float(np.mean(np.concatenate([p.reshape(-1) for p in bg_parts]))) if bg_parts else float(np.percentile(core, 82))
        inside_mean = inside.mean(axis=1)
        row_dark_raw = np.abs(local_bg - inside_mean)
        row_dark_local = inside_enhanced.mean(axis=1)
        row_dark = np.maximum(row_dark_raw, row_dark_local)
        local_contrast = float(abs(local_bg - float(np.mean(inside))))
        darkness = max(float(np.percentile(inside_enhanced, 76)), local_contrast)
        support = float(np.count_nonzero(row_dark > max(2.0, darkness * 0.26)) / max(1, len(row_dark)))
        if (
            local_contrast < STEP10_PROJECTION_MIN_LOCAL_CONTRAST
            or darkness < STEP10_PROJECTION_MIN_DARKNESS
            or support < STEP10_PROJECTION_MIN_SUPPORT
        ):
            logger.info(
                f"[第十步] 丢弃弱对比候选: rel_x={((run_left + run_right) / 2.0) / max(1, roi_w):.3f}, "
                f"w={width}, local_contrast={local_contrast:.1f}, darkness={darkness:.1f}, support={support:.2f}"
            )
            continue

        row_idx = np.where(row_dark > max(2.0, darkness * 0.25))[0]
        if len(row_idx) > 0:
            y_top = core_top + int(row_idx[0])
            y_bottom = core_top + int(row_idx[-1])
        else:
            y_top, y_bottom = core_top, core_bottom - 1
        height = max(1, y_bottom - y_top + 1)
        center_y_roi = (y_top + y_bottom) / 2.0
        holder_y_ratio = 0.42 if alignment_mode == "ball_top" else STEP10_PROJECTION_HOLDER_Y_RATIO
        if center_y_roi > roi_h * holder_y_ratio:
            logger.info(
                f"[第十步] 丢弃底部 holder 候选: rel_y={center_y_roi / max(1, roi_h):.3f}, w={width}"
            )
            continue
        if height < roi_h * 0.24:
            continue

        center_x = (run_left + run_right) / 2.0
        center_dist = abs(center_x - roi_center_x) / max(1.0, roi_w)
        # 真实样品通常比残影更暗、更连续；中心残影只在存在多个候选时轻微降权。
        center_penalty = 0.82 if center_dist < 0.035 and len(runs) > 1 else 1.0
        width_ratio = min(width / expected_width, expected_width / max(width, 1.0))
        width_factor = float(np.clip(width_ratio, 0.22, 1.0))
        score = max(0.0, darkness) * max(1.0, local_contrast) * (height ** 0.5) * (0.45 + support) * width_factor * center_penalty
        if alignment_mode == "ball_top":
            upper_bonus = 1.0 + max(0.0, (0.45 - center_y_roi / max(1.0, roi_h))) * 2.8
            score *= upper_bonus
        candidates.append({
            "left": run_left,
            "right": run_right,
            "width": width,
            "center_x": center_x,
            "y_top": y_top,
            "y_bottom": y_bottom,
            "height": height,
            "darkness": darkness,
            "local_contrast": local_contrast,
            "support": support,
            "center_dist": center_dist,
            "score": float(score),
        })

    if not candidates:
        fallback = detect_zeiss_projection_sample(screenshot, region=STEP9_SAMPLE_CROP_REGION)
        if _step10_projection_location_usable(fallback, img_w, img_h, alignment_mode):
            logger.info("[第十步] 窄竖向候选为空，回退 projection_column_adaptive 成功")
            return fallback
        logger.warning("[第十步] 未找到有效窄竖向样品候选，放弃本次自动点击，避免点到背景阴影")
        return None

    candidates.sort(key=lambda item: item["score"], reverse=True)
    best = candidates[0]
    center_candidates = [c for c in candidates if c["center_dist"] < 0.035]
    off_center_candidates = [c for c in candidates if c["center_dist"] >= 0.035]
    if center_candidates and off_center_candidates:
        best_center = max(center_candidates, key=lambda item: item["score"])
        best_off = max(off_center_candidates, key=lambda item: item["score"])
        if (
            best is best_center
            and best_off["score"] >= best_center["score"] * 0.55
            and best_off["darkness"] >= max(3.0, best_center["darkness"] * 0.55)
        ):
            logger.info("[第十步] 检测到中心附近残影候选，改选偏心真实样品候选")
            best = best_off
        elif best_off["score"] > best_center["score"] * 1.08:
            best = best_off

    log_items = []
    for idx, c in enumerate(candidates[:5], start=1):
        log_items.append(
            f"{idx}:x={(x1 + c['center_x']) / img_w:.4f}, "
            f"w={c['width']}, dark={c['darkness']:.1f}, "
            f"contrast={c['local_contrast']:.1f}, support={c['support']:.2f}, "
            f"dist={c['center_dist']:.3f}, score={c['score']:.1f}"
        )
    logger.info("[第十步] 投影样品候选: " + " | ".join(log_items))

    max_score = max(1.0, candidates[0]["score"])
    center_x_g = x1 + best["center_x"]
    if alignment_mode == "ball_top":
        center_y_g = y1 + best["y_top"] + best["height"] * 0.15
    else:
        center_y_g = y1 + (best["y_top"] + best["y_bottom"]) / 2.0
    bbox = (
        int(x1 + best["left"]),
        int(y1 + best["y_top"]),
        int(best["width"]),
        int(best["height"]),
    )
    confidence = float(np.clip(best["score"] / max_score, 0.15, 1.0))
    return SimpleNamespace(
        center_x=float(center_x_g),
        center_y=float(center_y_g),
        bbox=bbox,
        confidence=confidence,
        method="step10_projection_multi_candidate",
    )

def _normalized_projection_centroid_for_click(
    screenshot,
    collector_: TrajectoryCollector,
) -> tuple[float | None, float | None]:
    """Side View 投影样品点击坐标（归一化），与第十步共用检测逻辑。"""
    location = _step10_detect_projection_sample_for_centering(screenshot, collector_=collector_)
    if location is None:
        return None, None
    img_w, img_h = screenshot.size
    return location.center_x / img_w, location.center_y / img_h

def _step10_check_sample_centered(collector_: TrajectoryCollector, center_tolerance: float = 0.015) -> bool:
    """判断 STEP9 右侧投影图中的竖直样品主体是否居中。"""
    screenshot = collector_.get_observation()
    collector_.last_screenshot = screenshot
    location = _step10_detect_projection_sample_for_centering(screenshot, collector_=collector_)
    region_cx = (STEP9_SAMPLE_CROP_REGION[0] + STEP9_SAMPLE_CROP_REGION[2]) / 2
    region_cy = (STEP9_SAMPLE_CROP_REGION[1] + STEP9_SAMPLE_CROP_REGION[3]) / 2
    if location is not None:
        img_w, img_h = screenshot.size
        sample_x = location.center_x / img_w
        sample_y = location.center_y / img_h
        dx, dy = abs(sample_x - region_cx), abs(sample_y - region_cy)
        # 第十步只校正左右位置；上下方向由前面的视觉对中/后续流程控制，避免双击时引入额外上下移动。
        is_centered = dx <= center_tolerance
        logger.info(
            f"[第十步] 投影样品中心=({sample_x:.4f},{sample_y:.4f}), "
            f"ROI中心=({region_cx:.4f},{region_cy:.4f}), dx={dx:.4f}, dy={dy:.4f}, "
            f"confidence={location.confidence:.3f}, 左右居中={is_centered}"
        )
        try:
            import cv2
            debug_dir = os.path.join(CURR_DIR, "output", "step10_projection_center_check")
            os.makedirs(debug_dir, exist_ok=True)
            marked = draw_projection_sample_detection(screenshot, location)
            cv2.imwrite(os.path.join(debug_dir, "projection_sample_marked.png"), marked)
        except Exception as exc:
            logger.debug(f"[第十步] 保存投影样品检测调试图失败: {exc}")
        return is_centered
    logger.warning("[第十步] 未检测到右侧投影图中的竖直样品主体，视为未居中")
    return False

def _step10_double_click_sample_center_by_cv(
    collector_: TrajectoryCollector,
    theta_desc: str,
    attempts: int = 2,
) -> bool:
    """第十步自动对中：双击 CV 检测到的投影样品中心。"""
    clicked_any = False
    for attempt in range(1, attempts + 1):
        screenshot = collector_.get_observation()
        collector_.last_screenshot = screenshot
        location = _step10_detect_projection_sample_for_centering(screenshot, collector_=collector_)
        if location is None:
            logger.warning(f"[第十步] {theta_desc} 第 {attempt} 次未检测到右侧投影样品主体，无法自动双击对中")
            continue

        img_w, img_h = screenshot.size
        sample_x = location.center_x / img_w
        sample_y = location.center_y / img_h
        roi_center_y = (STEP9_SAMPLE_CROP_REGION[1] + STEP9_SAMPLE_CROP_REGION[3]) / 2
        logger.info(
            f"[第十步] {theta_desc} 第 {attempt} 次投影样品左右中心 x={sample_x:.6f}, "
            f"样品质心y={sample_y:.6f}, ROI中心y={roi_center_y:.6f}, "
            f"bbox={getattr(location, 'bbox', None)}, confidence={location.confidence:.3f}，"
            "执行双击样品中心对中"
        )
        try:
            import cv2
            debug_dir = os.path.join(CURR_DIR, "output", "step10_projection_center_align")
            os.makedirs(debug_dir, exist_ok=True)
            marked = draw_projection_sample_detection(screenshot, location)
            cv2.imwrite(os.path.join(debug_dir, f"{theta_desc}_attempt{attempt}_marked.png"), marked)
        except Exception as exc:
            logger.debug(f"[第十步] 保存投影样品对中调试图失败: {exc}")
        collector_.execute_action(
            action="doubleClick",
            x=sample_x,
            y=sample_y,
            step_instruction=f"第十步 {theta_desc}：第 {attempt} 次双击投影样品中心对中",
        )
        clicked_any = True
        wait_ui_ready(
            collector_=collector_,
            description=f"第十步 {theta_desc}：双击后等待移动完成",
            use_region=False,
            seconds=20.0,
        )
        wait_ui_ready(
            collector_=collector_,
            description=f"第十步 {theta_desc}：等待投影视图响应后复查",
            use_region=True,
            use_sem_region=False,
            region_left=STEP9_SAMPLE_CROP_REGION[0],
            region_top=STEP9_SAMPLE_CROP_REGION[1],
            region_right=STEP9_SAMPLE_CROP_REGION[2],
            region_bottom=STEP9_SAMPLE_CROP_REGION[3],
            seconds=10.0,
            interval=1.0,
            wait_for_stable=False,
        )
    return clicked_any

def _step10_center_sample_if_needed(
    collector_: TrajectoryCollector,
    theta_desc: str,
    center_tolerance: float = 0.015,
) -> bool:
    """第十步在指定角度下检查左右居中；未居中时双击投影样品左右中心，等待移动稳定后复查。"""
    if _step10_check_sample_centered(collector_, center_tolerance):
        return True

    logger.warning(f"[第十步] {theta_desc} 时样品左右未居中，开始执行投影样品左右中心双击对中")
    if not _step10_double_click_sample_center_by_cv(collector_, theta_desc=theta_desc, attempts=2):
        logger.warning(f"[第十步] {theta_desc} 未能识别投影样品左右中心执行自动对中")
        return False

    if _step10_check_sample_centered(collector_, center_tolerance):
        logger.info(f"[第十步] {theta_desc} 双击对中后已左右居中")
        return True
    else:
        logger.warning(f"[第十步] {theta_desc} 双击对中后仍未左右居中，请检查 STEP9_SAMPLE_CROP_REGION 或样品识别结果")
        return False

def _step10_set_theta_and_center(
    collector_: TrajectoryCollector,
    theta_value: str,
    theta_desc: str,
    center_tolerance: float = 0.015,
) -> bool:
    """切换到指定 Sample theta 后强制双击样品一次，再确保该角度投影样品位于十字线中心。"""
    _step10_input_and_go(
        collector_,
        STEP10_SAMPLE_THETA_INPUT,
        STEP10_GO_BTN,
        theta_value,
        f"第十步 Sample theta {theta_desc}",
        double_click_input=True,
        wait_after_go_s=0.5,
    )
    _step10_wait_theta_rotation(collector_, f"第十步 Sample theta {theta_desc}")
    logger.info(f"[第十步] {theta_desc} 角度切换完成，强制执行一次投影样品左右中心双击对中")
    clicked = _step10_double_click_sample_center_by_cv(collector_, theta_desc=theta_desc, attempts=1)
    if clicked and _step10_check_sample_centered(collector_, center_tolerance):
        logger.info(f"[第十步] {theta_desc} 强制双击后已左右居中")
        return True
    if not clicked:
        logger.warning(f"[第十步] {theta_desc} 强制双击未成功识别样品，继续尝试居中修正")
    return _step10_center_sample_if_needed(collector_, theta_desc, center_tolerance)

def _step10_set_theta_and_check_only(
    collector_: TrajectoryCollector,
    theta_value: str,
    theta_desc: str,
    center_tolerance: float = 0.015,
) -> bool:
    """切换到指定 Sample theta 后也强制双击一次，再做双视角最终确认。"""
    _step10_input_and_go(
        collector_,
        STEP10_SAMPLE_THETA_INPUT,
        STEP10_GO_BTN,
        theta_value,
        f"第十步 Sample theta {theta_desc}复查",
        double_click_input=True,
        wait_after_go_s=0.5,
    )
    _step10_wait_theta_rotation(collector_, f"第十步 Sample theta {theta_desc}复查")
    logger.info(f"[第十步] {theta_desc} 复查角度切换完成，强制执行一次投影样品左右中心双击对中")
    clicked = _step10_double_click_sample_center_by_cv(
        collector_,
        theta_desc=f"{theta_desc}复查",
        attempts=1,
    )
    if not clicked:
        logger.warning(f"[第十步] {theta_desc} 复查强制双击未成功识别样品，继续执行居中检查")
    ok = _step10_check_sample_centered(collector_, center_tolerance)
    logger.info(f"[第十步] {theta_desc} 复查居中={ok}")
    return ok

def _step10_wait_source_value_last_two_digits(
    collector_: TrajectoryCollector,
    target_last_two: int = STEP10_SOURCE_TARGET_LAST_TWO_DIGITS,
    timeout_s: float = 60.0,
    interval_s: float = 1.0,
) -> float:
    """等待 Source 当前数值的个位和十位到达 target_last_two。"""
    t0 = time.time()
    last_raw = ""
    last_value: float | None = None
    while time.time() - t0 < timeout_s:
        raw_text, value = read_source_value_mm_by_model(
            collector_,
            desc=f"第十步：等待 Source 数值末两位为 {target_last_two:02d}",
        )
        last_raw = raw_text
        last_value = value
        last_two = int(abs(float(value))) % 100 if value is not None else None
        logger.info(
            f"[第十步 Source读数] raw='{raw_text}', value={value}, "
            f"last_two={last_two}, target={target_last_two}, region={STEP10_SOURCE_VALUE_OCR_REGION}"
        )
        if _last_two_digits_match(value, target_last_two):
            logger.info(f"[第十步 Source读数] 已确认 Source 数值末两位为 {target_last_two:02d}，继续下一步")
            return float(value)
        collector_.execute_action(
            action="wait",
            step_instruction=f"第十步：等待 Source 数值末两位变为 {target_last_two:02d}",
            duration=interval_s,
        )

    save_debug_screenshot(
        collector_,
        "step10_source_30_model_read_timeout",
        "Source数值末两位未到30",
        extra_info=(
            f"target_last_two={target_last_two}\n"
            f"timeout_s={timeout_s}\n"
            f"last_raw={last_raw}\n"
            f"last_value={last_value}\n"
            f"region={STEP10_SOURCE_VALUE_OCR_REGION}\n"
        ),
    )
    raise RuntimeError(
        f"[第十步 Source读数] 等待 {timeout_s:.0f}s 后仍未确认 Source 数值末两位为 "
        f"{target_last_two:02d}，last_raw='{last_raw}', last_value={last_value}。"
        "请检查 STEP10_SOURCE_VALUE_OCR_REGION。"
    )

def _step10_move_source_minus30_to_minus20(collector_: TrajectoryCollector) -> None:
    """第十步：Source -30 → 模型确认 → Agent 调节 step size 并右移至约 -20mm。"""
    switch_to_motion_controller_tab(collector_, description="第十步：切换到 Motion Controller（调节 Source）")

    _step10_input_and_go(
        collector_,
        STEP10_SOURCE_INPUT,
        STEP10_SOURCE_GO_BTN,
        "-30",
        "第十步 Source -30",
    )
    _step10_wait_source_value_last_two_digits(collector_)

    target_mm = -20.0
    tolerance_mm = 0.5

    if not agent_enabled():
        _step10_move_source_minus30_to_minus20_legacy(collector_)
        return

    def _wait_stable() -> None:
        wait_ui_ready(
            collector_=collector_,
            description="第十步：等待 Source 移动生效",
            use_region=False,
            seconds=0.5,
        )

    def build_inputs(iteration: int, _screenshot) -> dict:
        raw_text, current_mm = read_source_value_mm_by_model(
            collector_,
            desc=f"第十步：Agent Source 当前读数 ({iteration})",
        )
        return {
            "task": "adjust_source_distance",
            "iteration": iteration,
            "current_mm": current_mm,
            "current_raw": raw_text,
            "current_reading_source": "qwen_visual_model",
            "read_region": STEP10_SOURCE_VALUE_OCR_REGION,
            "target_mm": target_mm,
            "tolerance_mm": tolerance_mm,
            "start_mm": -30.0,
            "allowed_step_size_range": [1, 10],
            "step_size_rule": "Source 调节时 step_size 只能选择 1 到 10；不要选择 20、50、100、200、500。",
        }

    def apply_decision(decision, _screenshot) -> None:
        apply_source_move(
            collector_,
            decision.direction,
            decision.step_size,
            int(decision.click_count),
            "第十步：Agent Source 调节",
            step_size_input=STEP10_STEP_SIZE_INPUT,
            btn_right=STEP10_SOURCE_BTN_RIGHT,
            wait_fn=_wait_stable,
        )

    def on_proceed(_decision) -> bool:
        _raw_text, current_mm = read_source_value_mm_by_model(
            collector_,
            desc="第十步：Agent proceed 校验 Source 当前读数",
        )
        if current_mm is None:
            return False
        if abs(current_mm - target_mm) <= tolerance_mm:
            logger.info(f"[第十步] Agent 判定 Source 已到达 {current_mm:.3f} mm，可进入下一步")
            return True
        return False

    run_agent_adjustment_loop(
        collector_,
        task_name="step10_source",
        prompt="prompts/adjust_source_distance.md",
        max_iterations=None,
        build_inputs=build_inputs,
        get_screenshot=lambda: collector_.get_observation(),
        apply_decision=apply_decision,
        wait_after_apply=_wait_stable,
        on_proceed=on_proceed,
    )
    wait_ui_ready(
        collector_=collector_,
        description="第十步：等待 Source 移动到 -20mm",
        use_region=False,
        seconds=2.0,
    )


def _step10_move_source_minus30_to_minus20_legacy(collector_: TrajectoryCollector) -> None:
    """规则回退：固定 step size=1，右移 10 次。"""
    collector_.execute_action(
        action="click",
        x=STEP10_STEP_SIZE_INPUT[0],
        y=STEP10_STEP_SIZE_INPUT[1],
        step_instruction="第十步：点击 Source step size 输入框",
    )
    time_sleep(0.15)
    collector_.execute_action(action="press", content='"ctrl" + "a"', step_instruction="第十步：全选 step size")
    time_sleep(0.05)
    collector_.execute_action(action="press", content='"backspace"', step_instruction="第十步：清空 step size")
    time_sleep(0.05)
    collector_.execute_action(action="press", content='"1"', step_instruction="第十步：输入 step size 1")
    collector_.execute_action(action="press", content='"enter"', step_instruction="第十步：确认 step size")
    wait_ui_ready(
        collector_=collector_,
        description="第十步：等待 step size=1 生效",
        use_region=False,
        seconds=0.5,
    )

    logger.info(
        f"[第十步] 右移 Source 从 -30 到 -20mm，step size=1，共 "
        f"{STEP10_SOURCE_RIGHT_CLICKS_TO_MINUS20} 次"
    )
    for k in range(STEP10_SOURCE_RIGHT_CLICKS_TO_MINUS20):
        collector_.execute_action(
            action="click",
            x=STEP10_SOURCE_BTN_RIGHT[0],
            y=STEP10_SOURCE_BTN_RIGHT[1],
            step_instruction=f"第十步：Source 右移 {k + 1}/{STEP10_SOURCE_RIGHT_CLICKS_TO_MINUS20}",
        )
        wait_ui_ready(
            collector_=collector_,
            description=f"第十步：等待 Source 右移 {k + 1} 生效",
            use_region=False,
            seconds=0.5,
        )
    wait_ui_ready(
        collector_=collector_,
        description="第十步：等待 Source 移动到 -20mm",
        use_region=False,
        seconds=2.0,
    )

def step10_center_sample_two_angles(
    collector_: TrajectoryCollector,
    center_tolerance: float = 0.015,
    max_center_rounds: int = 10,
    desc_prefix: str = "第十步",
) -> None:
    """只执行 0°/-90° 双视角闭环对中，不移动 Source，不调节 detector。"""
    round_idx = 0
    undetected_rounds = 0
    while True:
        round_idx += 1
        logger.info(f"[{desc_prefix}] 双视角对中闭环第 {round_idx} 轮开始")

        screenshot = collector_.get_observation()
        collector_.last_screenshot = screenshot
        if _step10_detect_projection_sample_for_centering(screenshot, collector_=collector_) is None:
            undetected_rounds += 1
            logger.warning(
                f"[{desc_prefix}] 第 {round_idx} 轮无法识别灰色/黑色投影样品 "
                f"({undetected_rounds}/2)"
            )
            if undetected_rounds >= 2:
                logger.warning(
                    f"[{desc_prefix}] 连续无法识别 Side View 投影样品，跳过双视角对中，继续后续流程"
                )
                return
        else:
            undetected_rounds = 0

        ok_0 = _step10_set_theta_and_center(
            collector_=collector_,
            theta_value="0",
            theta_desc="0°",
            center_tolerance=center_tolerance,
        )
        ok_90 = _step10_set_theta_and_center(
            collector_=collector_,
            theta_value="-90",
            theta_desc="-90°",
            center_tolerance=center_tolerance,
        )

        verify_0 = _step10_set_theta_and_check_only(
            collector_=collector_,
            theta_value="0",
            theta_desc="0°",
            center_tolerance=center_tolerance,
        )
        verify_90 = _step10_set_theta_and_check_only(
            collector_=collector_,
            theta_value="-90",
            theta_desc="-90°",
            center_tolerance=center_tolerance,
        )

        if ok_0 and ok_90 and verify_0 and verify_90:
            logger.info(f"[{desc_prefix}] 双视角对中完成：0° 和 -90° 均已居中，共 {round_idx} 轮")
            return

        logger.warning(
            f"[{desc_prefix}] 双视角对中第 {round_idx} 轮未全部达标："
            f"ok_0={ok_0}, ok_90={ok_90}, verify_0={verify_0}, verify_90={verify_90}，继续下一轮"
        )
        if round_idx >= max_center_rounds:
            raise RuntimeError(
                f"[{desc_prefix}] 双视角对中达到最大迭代 {max_center_rounds} 轮仍未完成："
                f"ok_0={ok_0}, ok_90={ok_90}, verify_0={verify_0}, verify_90={verify_90}"
            )

# ==================== Step 12–15 helpers ====================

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


def _step14_side_edge_quality(
    screenshot,
    crop_region: tuple[float, float, float, float] = STEP9_SAMPLE_CROP_REGION,
) -> dict[str, Any]:
    """
    第十四步 detector 调节的硬门槛：左右边缘必须清楚、连续、过渡窄。

    返回字段用于给模型参考，也用于阻止模糊轮廓时 proceed。
    """
    import cv2
    import numpy as np

    img = np.array(screenshot)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if len(img.shape) == 3 else img
    h, w = gray.shape[:2]
    left, top, right, bottom = crop_region
    x1 = int(max(0.0, min(1.0, left)) * w)
    y1 = int(max(0.0, min(1.0, top)) * h)
    x2 = int(max(0.0, min(1.0, right)) * w)
    y2 = int(max(0.0, min(1.0, bottom)) * h)
    if x2 <= x1 or y2 <= y1:
        return {"ok": False, "reason": "ROI 无效"}

    roi = gray[y1:y2, x1:x2]
    roi_h, roi_w = roi.shape[:2]
    if roi_h <= 20 or roi_w <= 20:
        return {"ok": False, "reason": "ROI 太小"}

    y_top = int(roi_h * 0.18)
    y_bottom = int(roi_h * 0.88)
    core = roi[y_top:y_bottom, :].astype(np.float32)
    if core.size == 0:
        return {"ok": False, "reason": "中部检测区域为空"}

    dark_threshold = int(np.clip(np.percentile(core, 42), 45, 135))
    col_dark_ratio = (core <= dark_threshold).mean(axis=0)
    candidate_cols = np.where(col_dark_ratio >= STEP15_SAMPLE_COLUMN_DARK_RATIO_MIN)[0]
    if candidate_cols.size == 0:
        return {"ok": False, "reason": "未检测到可用于评价的主体列"}

    splits = np.where(np.diff(candidate_cols) > 1)[0] + 1
    runs = np.split(candidate_cols, splits)
    main_run = max(runs, key=len)
    sample_left = int(main_run[0])
    sample_right = int(main_run[-1])
    sample_width = sample_right - sample_left + 1
    if sample_width < max(8, int(roi_w * 0.03)):
        return {"ok": False, "reason": "主体过窄，无法可靠评价左右轮廓"}

    profile = core.mean(axis=0)
    grad = np.abs(np.diff(profile))
    band = max(6, int(roi_w * 0.035))

    def _one_edge(edge_x: int, side: str) -> dict[str, float | bool | str]:
        if side == "left":
            outside = profile[max(0, edge_x - band) : max(0, edge_x - 2)]
            inside = profile[min(roi_w, edge_x + 2) : min(roi_w, edge_x + band)]
            grad_window = grad[max(0, edge_x - band) : min(len(grad), edge_x + band)]
        else:
            inside = profile[max(0, edge_x - band) : max(0, edge_x - 2)]
            outside = profile[min(roi_w, edge_x + 2) : min(roi_w, edge_x + band)]
            grad_window = grad[max(0, edge_x - band) : min(len(grad), edge_x + band)]
        if outside.size < 2 or inside.size < 2 or grad_window.size == 0:
            return {
                "ok": False,
                "contrast": 0.0,
                "sharpness": 0.0,
                "transition_width_px": float(band * 2),
                "reason": "边缘附近背景或主体采样不足",
            }
        contrast = abs(float(np.mean(outside)) - float(np.mean(inside)))
        peak_grad = float(np.max(grad_window))
        transition_width = contrast / max(peak_grad, 0.001)
        sharpness = contrast / max(transition_width, 1.0)
        ok = (
            contrast >= STEP14_EDGE_CONTRAST_MIN
            and sharpness >= STEP14_EDGE_SHARPNESS_MIN
            and transition_width <= max(4.0, roi_w * STEP14_EDGE_TRANSITION_MAX_RATIO)
        )
        return {
            "ok": bool(ok),
            "contrast": round(contrast, 3),
            "sharpness": round(sharpness, 3),
            "transition_width_px": round(float(transition_width), 3),
            "reason": "边缘清楚" if ok else "边缘过渡宽或对比度不足",
        }

    left_edge = _one_edge(sample_left, "left")
    right_edge = _one_edge(sample_right, "right")
    ok = bool(left_edge["ok"] and right_edge["ok"])
    detail = (
        f"left={left_edge}; right={right_edge}; "
        f"要求 contrast≥{STEP14_EDGE_CONTRAST_MIN:g}, "
        f"sharpness≥{STEP14_EDGE_SHARPNESS_MIN:g}, "
        f"transition≤{STEP14_EDGE_TRANSITION_MAX_RATIO:.0%} ROI宽"
    )
    return {
        "ok": ok,
        "sample_left_ratio": round(sample_left / float(roi_w), 4),
        "sample_right_ratio": round(sample_right / float(roi_w), 4),
        "left_edge": left_edge,
        "right_edge": right_edge,
        "detail": detail,
    }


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

class SampleBoundaryMetrics(NamedTuple):
    ok: bool
    width_ratio: float
    height_ratio: float
    left_margin_ratio: float
    right_margin_ratio: float
    sides_visible: bool
    detail: str

def _step_sample_boundary_metrics(
    screenshot,
    crop_region: tuple[float, float, float, float] = STEP15_SAMPLE_CROP_REGION,
    min_width_ratio: float = STEP_SAMPLE_WIDTH_MIN,
    max_width_ratio: float = STEP_SAMPLE_WIDTH_MAX,
) -> SampleBoundaryMetrics:
    """Side View 样品边界检测，返回宽度占比、左右边距及是否达标。"""
    import cv2
    import numpy as np

    img = np.array(screenshot)
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    else:
        gray = img

    h, w = gray.shape[:2]
    left, top, right, bottom = crop_region
    x1 = int(max(0.0, min(1.0, left)) * w)
    y1 = int(max(0.0, min(1.0, top)) * h)
    x2 = int(max(0.0, min(1.0, right)) * w)
    y2 = int(max(0.0, min(1.0, bottom)) * h)
    if x2 <= x1 or y2 <= y1:
        return SampleBoundaryMetrics(False, 0.0, 0.0, 0.0, 0.0, False, "ROI 无效")

    roi = gray[y1:y2, x1:x2]
    roi_h, roi_w = roi.shape[:2]
    if roi_h <= 0 or roi_w <= 0:
        return SampleBoundaryMetrics(False, 0.0, 0.0, 0.0, 0.0, False, "ROI 为空")

    y_top = int(roi_h * 0.18)
    y_bottom = int(roi_h * 0.88)
    core = roi[y_top:y_bottom, :]
    if core.size == 0:
        return SampleBoundaryMetrics(False, 0.0, 0.0, 0.0, 0.0, False, "中部检测区域为空")

    dark_threshold = int(np.clip(np.percentile(core, 42), 45, 135))
    dark_mask = core <= dark_threshold
    col_dark_ratio = dark_mask.mean(axis=0)
    candidate_cols = np.where(col_dark_ratio >= STEP15_SAMPLE_COLUMN_DARK_RATIO_MIN)[0]
    if candidate_cols.size == 0:
        return SampleBoundaryMetrics(
            False,
            0.0,
            0.0,
            0.0,
            0.0,
            False,
            (
                f"未检测到连续黑色主体列；dark_threshold={dark_threshold}, "
                f"column_dark_ratio_min={STEP15_SAMPLE_COLUMN_DARK_RATIO_MIN:.0%}"
            ),
        )

    splits = np.where(np.diff(candidate_cols) > 1)[0] + 1
    runs = np.split(candidate_cols, splits)
    main_run = max(runs, key=len)
    sample_left = int(main_run[0])
    sample_right = int(main_run[-1])
    sample_width_px = sample_right - sample_left + 1
    width_ratio = sample_width_px / float(roi_w)
    left_margin_ratio = sample_left / float(roi_w)
    right_margin_ratio = (roi_w - 1 - sample_right) / float(roi_w)

    sides_visible = (
        left_margin_ratio >= STEP15_SAMPLE_SIDE_MARGIN_MIN
        and right_margin_ratio >= STEP15_SAMPLE_SIDE_MARGIN_MIN
    )

    # 主体与背景对比度：均匀噪声场宽高达标但对比度极低，需拒绝
    sample_body = core[:, sample_left : sample_right + 1]
    bg_slices: list[np.ndarray] = []
    if sample_left >= 3:
        bg_slices.append(core[:, :sample_left])
    if sample_right <= roi_w - 4:
        bg_slices.append(core[:, sample_right + 1 :])
    body_contrast = 0.0
    has_real_sample_body = False
    if bg_slices and sample_body.size > 0:
        bg_mean = float(np.mean([s.mean() for s in bg_slices if s.size > 0]))
        sample_mean = float(sample_body.mean())
        body_contrast = bg_mean - sample_mean
        has_real_sample_body = body_contrast >= STEP14_SAMPLE_BODY_CONTRAST_MIN

    ok = (
        min_width_ratio <= width_ratio <= max_width_ratio
        and sides_visible
        and has_real_sample_body
    )
    detail = (
        f"黑色主体宽度占比={width_ratio:.1%}（要求 {min_width_ratio:.0%}~{max_width_ratio:.0%}），"
        f"左边距={left_margin_ratio:.1%} 右边距={right_margin_ratio:.1%} "
        f"（要求均≥{STEP15_SAMPLE_SIDE_MARGIN_MIN:.0%}），"
        f"主体对比度={body_contrast:.1f}（要求≥{STEP14_SAMPLE_BODY_CONTRAST_MIN:.1f}），"
        f"dark_threshold={dark_threshold}"
    )
    return SampleBoundaryMetrics(
        ok,
        width_ratio,
        1.0,
        left_margin_ratio,
        right_margin_ratio,
        sides_visible,
        detail,
    )

def _decide_detector_move_for_sample_boundary(
    metrics: SampleBoundaryMetrics,
    min_width_ratio: float = STEP_SAMPLE_WIDTH_MIN,
    max_width_ratio: float = STEP_SAMPLE_WIDTH_MAX,
) -> str | None:
    """
    根据 Side View 边界指标决定 detector 移动方向。

    - 左右边界被裁切，或主体过宽（>max）→ 右移拉远，扩大 FOV
    - 边距足够但主体过窄（<min）→ 左移靠近，放大样品
    - 宽度在 [min, max] 且其余条件满足 → None
    """
    if metrics.ok:
        return None
    if not metrics.sides_visible or metrics.width_ratio > max_width_ratio:
        return "right"
    if metrics.width_ratio < min_width_ratio:
        return "left"
    return "right"

def _step15_sample_fills_crop_region(
    screenshot,
    crop_region: tuple[float, float, float, float] = STEP15_SAMPLE_CROP_REGION,
    min_width_ratio: float = STEP_SAMPLE_WIDTH_MIN,
    max_width_ratio: float = STEP_SAMPLE_WIDTH_MAX,
) -> tuple[bool, float, float, str]:
    """
    第十五步 Side View 检测：黑色样品主体宽度在 [min, max] 且左右留边。

    返回 (是否达标, 宽占比, 高度占比, 说明)。高度占比保留为接口兼容字段。
    """
    metrics = _step_sample_boundary_metrics(
        screenshot=screenshot,
        crop_region=crop_region,
        min_width_ratio=min_width_ratio,
        max_width_ratio=max_width_ratio,
    )
    return metrics.ok, metrics.width_ratio, metrics.height_ratio, metrics.detail

def _step14_sample_boundary_ready(screenshot) -> tuple[bool, float, float, str]:
    """第十四步：检测 Side View 样品边界，黑色主体宽度达到 STEP14 阈值即可。"""
    metrics = _step_sample_boundary_metrics(
        screenshot=screenshot,
        crop_region=STEP9_SAMPLE_CROP_REGION,
        min_width_ratio=STEP14_SAMPLE_WIDTH_MIN,
        max_width_ratio=STEP14_SAMPLE_WIDTH_MAX,
    )
    return metrics.ok, metrics.width_ratio, metrics.height_ratio, metrics.detail

# ==================== Step 17 helpers ====================

def _hover_sample_ocr_transmission_and_select_filter(
    collector_: TrajectoryCollector,
    objective_name: str,
    *,
    log_tag: str = "滤片",
) -> tuple[float | None, str]:
    """悬停样品 → 模型读取 Transmittance → 查表换滤片（不含 Stop/Ref）。"""
    screenshot = collector_.get_observation()
    collector_.last_screenshot = screenshot
    sx, sy, _, _ = select_sample_from_sem(
        screenshot=screenshot,
        crop_region=STEP9_SAMPLE_CROP_REGION,
        threshold_value=0.5,
        min_contour_area=50,
        top_n=1,
        output_dir=os.path.join(CURR_DIR, "output", "transmission_hover"),
    )
    if sx is not None and sy is not None:
        collector_.execute_action(
            action="moveTo",
            x=sx,
            y=sy,
            step_instruction=f"{log_tag}：鼠标移到样品质心读 Transmittance（{objective_name}）",
        )
        time_sleep(1.0)
    else:
        logger.warning(f"[{log_tag}] {objective_name}: 未检测到样品质心，直接读取当前 Transmittance")

    screenshot = collector_.get_observation()
    collector_.last_screenshot = screenshot
    transmission_val: float | None = None
    raw_text, _decision = qwen_read_screen_region(
        collector_,
        name="transmission_read",
        label=f"{log_tag}：{objective_name} Transmittance",
        region=STEP16_TRANSMISSION_OCR_REGION,
        expected="transmission",
        unit_hint="percent",
        instruction="观察样品悬停后显示的 Transmittance/透过率区域，读取百分比或数值。",
    )
    transmission_val = _parse_float_from_text(raw_text) if raw_text else None
    logger.info(f"[{log_tag}] {objective_name} Transmittance 模型读数='{raw_text}' → {transmission_val}")

    table_id = STEP16_OBJECTIVE_FILTER_TABLE.get(objective_name, 1)
    filter_table = FILTER_TABLE1_TRANSMISSION if table_id == 1 else FILTER_TABLE2_TRANSMISSION
    filter_name = DEFAULT_FILTER_NAME
    if transmission_val is not None:
        for t_min, t_max, fname in filter_table:
            if t_min <= transmission_val <= t_max:
                filter_name = fname
                break
    logger.info(
        f"[{log_tag}] {objective_name} 透过率={transmission_val} → 滤片 {filter_name}（Table{table_id}）"
    )
    select_filter_in_scan_setup(collector_, filter_name)
    return transmission_val, filter_name


def _prepare_read_transmission_and_select_filter(
    collector_: TrajectoryCollector,
    objective_name: str,
    *,
    log_tag: str = "第十六步",
) -> tuple[float | None, str]:
    """第十六步专用：Stop → Ref → 悬停样品模型读数 → 查表换滤片。"""
    collector_.execute_action(
        action="click",
        x=STEP16_STOP_RED_BUTTON[0],
        y=STEP16_STOP_RED_BUTTON[1],
        step_instruction=f"{log_tag}：关闭当前视频，点击 Stop 按钮",
    )
    wait_ui_ready(
        collector_=collector_,
        description=f"{log_tag}：等待 Stop 生效",
        use_region=False,
        seconds=1.0,
    )

    collector_.execute_action(
        action="click",
        x=STEP16_REF_BUTTON[0],
        y=STEP16_REF_BUTTON[1],
        step_instruction=f"{log_tag}：点击 Ref",
    )
    wait_ui_ready(
        collector_=collector_,
        description=f"{log_tag}：等待 Ref 生效",
        use_region=False,
        seconds=2.0,
    )

    return _hover_sample_ocr_transmission_and_select_filter(
        collector_, objective_name, log_tag=log_tag
    )


def _step17_read_transmission_and_select_filter(
    collector_: TrajectoryCollector, objective_name: str
) -> tuple[float | None, str]:
    """第十七步扩展链：仅悬停样品读透过率并换滤片（不含 Stop/Ref）。"""
    return _hover_sample_ocr_transmission_and_select_filter(
        collector_, objective_name, log_tag="第十七步"
    )

# ==================== Workflow steps (step 1 → step 22) ====================

def step1_first_operation(collector_: TrajectoryCollector) -> None:
    """
    第一步：打开 ZEISS Scout-and-Scan 软件主窗口（need_open_software=True 时执行）。

    目的：
        从桌面启动 ZEISS Xradia Versa 采集软件，进入 Scout-and-Scan 主界面。

    操作流程：
        1. 双击任务栏「显示桌面」区域，最小化其他窗口；
        2. 双击 ZEISS 图标（任务栏或桌面占位坐标）；
        3. wait_ui_ready 等待桌面/主窗口稳定（默认 10s）。

    前置条件：
        机器已登录 Windows，ZEISS 图标可见；本步坐标为占位，需 get_norm_coord 标定。

    产出：
        软件主窗口处于前台，后续步骤可继续点击。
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

def step2_set_output_directory(collector_: TrajectoryCollector, dir_path: str, scan_idx: int) -> None:
    """
    第二步：设置数据输出路径与本次扫描命名。

    目的：
        指定 CT 重建数据保存目录，并为当前次扫描生成唯一文件夹名。

    操作流程：
        1. 点击 Scout-and-Scan 中「输出路径/数据存储」输入框；
        2. Ctrl+A → Backspace 清空 → 逐字符输入 dir_path → Enter；
        3. 点击名称输入框，输入「YYYYMMDD-(scan_idx+1)」→ Enter。

    参数：
        dir_path : 根输出目录（main 中 OUTPUT_DIR）
        scan_idx : 当前循环序号（0 起），用于生成 -1、-2… 后缀

    产出：
        软件侧已绑定保存路径与本次扫描名称。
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
    第三步：新建/加载扫描流程并进入下一页。

    目的：
        在 Scout-and-Scan 向导中点击「+」创建或加载样品项，再点「前进/Next」
        进入 VLC 预览与样品准备界面。

    操作流程：
        1. 点击「+」按钮（占位坐标 x_plus, y_plus）；
        2. 等待 1s；
        3. 点击「前进/Next」（x_next, y_next）；
        4. 等待页面切换（2s）。

    注意：
        本机模式下需确保 ZEISS 窗口已获焦点，否则点击会落到其他窗口。
    """
    # 本机模式下需确保 ZEISS 窗口已获得焦点，否则点击会落到其他窗口；可适当延长等待
    time_sleep(1.0)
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
    第四步：放大预览并完成 Y 轴（上下）对中。

    目的：
        在 VLC 相机预览中放大样品，调节 Z 距离使样品清晰，再使样品中心与红色十字横线重合。

    操作流程：
        1. 连点 4 次「放大」按钮（x_zoom, y_zoom）；
        2. 点击 Z 距离微调钮，wait_ui_ready 等待 SELECTED_ROI_REGION 画面稳定（最长 30s）；
        3. 调用 _describe_current_sample 识别当前批次样品形貌；
        4. 调用 _align_sample_y_to_crosshair：
           先按 session 样品描述定位样品，再 CV/Agent 判断相对红十字偏差；
           点击 STEP4_BTN_Y_UP / STEP4_BTN_Y_DOWN 迭代，容差 STEP457_ALIGN_TOLERANCE_PX。

    关键常量：
        SELECTED_ROI_REGION, STEP4_BTN_Y_UP/DOWN

    产出：
        0° 预览下样品在竖直方向已与十字线对齐。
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
    # 微调 Z 距离，使样品在预览中足够可见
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

    # 粗对中前：描述当前批次样品形貌，供后续 Y/Z/X 对中识别样品
    _describe_current_sample(collector_)
    _maybe_enable_probe_ball_mode(collector_)

    # Y 轴调节：定位样品并居中于红十字（上下）
    _align_sample_y_to_crosshair(
        collector_=collector_,
        btn_up=STEP4_BTN_Y_UP,
        btn_down=STEP4_BTN_Y_DOWN,
        max_iterations=None,
        tolerance_px=STEP457_ALIGN_TOLERANCE_PX,
    )

def step5_align_sample_to_red_line(
    collector_: TrajectoryCollector,
    max_iterations: int | None = None,
    tolerance_px: float = STEP457_ALIGN_TOLERANCE_PX,
    save_debug_dir: str | None = None,
) -> None:
    """
    第五步：0° 视角下左右（Sample Z）对中。

    目的：
        在旋转到 -90° 之前，使样品中心与预览区红色竖线（旋转轴指示）重合。

    操作流程：
        1. 点击 0° 旋钮附近预备钮 (0.195833, 0.726852)；
        2. wait_ui_ready 等待 SELECTED_ROI_REGION 稳定 15s；
        3. _align_sample_to_red_line：
           CV（check_sample_vs_red_line）检测样品相对竖线左/右偏移；
           点击 STEP5_BTN_MOVE_LEFT/RIGHT 迭代；
           可选 save_debug_dir 保存对齐过程图。

    参数：
        max_iterations : Agent 模式下为 None 表示直到模型 proceed/abort；CV 回退默认 20 次
        tolerance_px   : 对齐容差像素（默认 STEP457_ALIGN_TOLERANCE_PX，已放宽）

    产出：
        0° 下样品已与红色竖线对齐，可进入第六步旋转。
    """
    # 1. 先点击指定按钮
    collector_.execute_action(
        action="click",
        x=0.195833,
        y=0.726852,
        step_instruction="第五步：点击调节按钮，准备对齐",
    )
    # 2. 等待图像稳定 15s
    wait_ui_ready(
        collector_=collector_,
        description="第五步：等待图像稳定",
        use_region=True,
        use_sem_region=False,
        region_left=SELECTED_ROI_REGION[0],
        region_top=SELECTED_ROI_REGION[1],
        region_right=SELECTED_ROI_REGION[2],
        region_bottom=SELECTED_ROI_REGION[3],
        seconds=15.0,
        interval=1.0,
        wait_for_stable=True,
    )
    # 3. 开始调节对齐
    _align_sample_to_red_line(
        collector_=collector_,
        btn_left=STEP5_BTN_MOVE_LEFT,
        btn_right=STEP5_BTN_MOVE_RIGHT,
        step_name="第五步",
        max_iterations=max_iterations,
        tolerance_px=tolerance_px,
        save_debug_dir=save_debug_dir,
        step_size_input=STEP5_SAMPLE_Z_STEP_SIZE,
        step_size_const_name="STEP5_SAMPLE_Z_STEP_SIZE",
        cache_attr="_last_step5_z_step_size",
        view_angle="0°",
        task_suffix="5",
    )

def step6_rotate_view_90(
    collector_: TrajectoryCollector,
    target_deg: str = "-90",
    click_top_sample: bool = False,
) -> None:
    """
    第六步：切换样品旋转角，并可选点击右侧预览中的样品位置。

    目的：
        将 Sample theta 切换到 -90°（或验证时切回 0°），并在右侧相机预览中
        点击胶水/毛细管上方最上方的粉末样品颗粒，作为 -90° 下的参考点。

    操作流程：
        1. 点击 STEP6_BTN_0 或 STEP6_BTN_NEG90；
        2. 等待旋转完成（5s）；
        3. 若 click_top_sample=True：
           _step6_find_and_click_top_sample 优先 locate_zeiss_visual_sample，
           失败则回退轮廓/模板策略，在 STEP6_TARGET_REGION 内点击。

    参数：
        target_deg       : "0" 或 "-90"
        click_top_sample : 是否在 -90° 下自动点击顶部样品（main 中为 True）
    """
    if str(target_deg).strip() == "0":
        dx, dy = STEP6_BTN_0
        tip = "第六步：点击 0° 旋钮"
    else:
        dx, dy = STEP6_BTN_NEG90
        tip = "第六步：点击 -90° 旋钮"
    collector_.execute_action(
        action="click",
        x=dx,
        y=dy,
        step_instruction=tip,
    )
    wait_ui_ready(
        collector_=collector_,
        description=f"等待旋转到 {target_deg}° 完成",
        use_region=False,
        seconds=5.0,
    )
    if click_top_sample:
        ok = _step6_find_and_click_top_sample(collector_)
        if not ok:
            logger.warning("[第六步] 自动点击顶部样品失败，请检查 STEP6_TARGET_REGION 或阈值参数")

def step7_align_sample_after_rotate(
    collector_: TrajectoryCollector,
    max_iterations: int | None = None,
    tolerance_px: float = STEP457_ALIGN_TOLERANCE_PX,
    save_debug_dir: str | None = None,
) -> None:
    """
    第七步：-90° 视角下左右（Sample X）对中。

    目的：
        旋转 90° 后样品在水平方向可能偏移，用 -90° 专用的左右按钮将样品
        再次对齐到红色竖线。

    操作流程：
        调用 _align_sample_to_red_line，使用 STEP7_BTN_MOVE_LEFT/RIGHT；
        首次判定 aligned 时会做 _probe_side_by_single_horizontal_motion 探针验证，
        避免小幅 overshoot 误判已对齐。

    参数：
        max_iterations, tolerance_px, save_debug_dir — 同第五步

    产出：
        -90° 下样品与竖线对齐。
    """
    _align_sample_to_red_line(
        collector_=collector_,
        btn_left=STEP7_BTN_MOVE_LEFT,
        btn_right=STEP7_BTN_MOVE_RIGHT,
        step_name="第七步",
        max_iterations=max_iterations,
        tolerance_px=tolerance_px,
        save_debug_dir=save_debug_dir,
        verify_with_probe_on_first_aligned=True,
        step_size_input=STEP7_SAMPLE_X_STEP_SIZE,
        step_size_const_name="STEP7_SAMPLE_X_STEP_SIZE",
        cache_attr="_last_step7_x_step_size",
        view_angle="-90°",
        task_suffix="7",
    )

def step7b_verify_center_at_0_and_90(
    collector_: TrajectoryCollector,
    max_iterations: int | None = None,
    tolerance_px: float = STEP457_ALIGN_TOLERANCE_PX,
) -> None:
    """
    第七步 b：双视角对中一致性验证。

    目的：
        第五步/第七步单独对中后，旋转过程中可能仍有漂移；本步在 0° 与 -90°
        各复验一轮，必要时再微调，确保两个视角下样品均落在红线中心。

    操作流程：
        1. step6_rotate_view_90(0°) → _align_sample_to_red_line（STEP5 按钮）；
        2. step6_rotate_view_90(-90°) → _align_sample_to_red_line（STEP7 按钮）。

    参数：
        max_iterations : Agent 模式下为 None 表示直到模型 proceed/abort；CV 回退默认 20 次
    """
    # 1. 旋回 0°
    step6_rotate_view_90(collector_, target_deg="0")
    wait_ui_ready(
        collector_=collector_,
        description="等待旋回 0° 完成",
        use_region=False,
        seconds=5.0,
    )
    logger.info("[对中验证] 旋回 0°，验证样品是否仍与红线对齐")
    _align_sample_to_red_line(
        collector_=collector_,
        btn_left=STEP5_BTN_MOVE_LEFT,
        btn_right=STEP5_BTN_MOVE_RIGHT,
        step_name="对中验证_0°",
        max_iterations=max_iterations,
        tolerance_px=tolerance_px,
        save_debug_dir=None,
        step_size_input=STEP5_SAMPLE_Z_STEP_SIZE,
        step_size_const_name="STEP5_SAMPLE_Z_STEP_SIZE",
        cache_attr="_last_step5_z_step_size",
        view_angle="0°",
        task_suffix="5",
    )

    # 2. 旋到 -90°
    step6_rotate_view_90(collector_, target_deg="-90")
    wait_ui_ready(
        collector_=collector_,
        description="等待旋到 -90° 完成",
        use_region=False,
        seconds=5.0,
    )
    logger.info("[对中验证] 回到 -90° 确认样品居中")
    _align_sample_to_red_line(
        collector_=collector_,
        btn_left=STEP7_BTN_MOVE_LEFT,
        btn_right=STEP7_BTN_MOVE_RIGHT,
        step_name="对中验证_-90°",
        max_iterations=max_iterations,
        tolerance_px=tolerance_px,
        save_debug_dir=None,
        step_size_input=STEP7_SAMPLE_X_STEP_SIZE,
        step_size_const_name="STEP7_SAMPLE_X_STEP_SIZE",
        cache_attr="_last_step7_x_step_size",
        view_angle="-90°",
        task_suffix="7",
    )

def step8_set_experience_params(collector_: TrajectoryCollector) -> None:
    """
    第八步：Scout 经验参数（Experience parameters）设置与校验。

    目的：
        按实验室经验值配置 Scout 阶段的 4 个关联参数，并确认软件指示器全部变绿
        （STEP8_PARAM_CHECK_REGIONS）后再进入下一界面。

    操作流程：
        1. 依次点击 4 个参数位（占位坐标 clicks[]）；
        2. 在 (0.595313, 0.706944) 输入 80，在 (0.586458, 0.733796) 输入 10；
        3. 点击「应用」；
        4. 轮询最多 60s：_check_step8_params_all_green 检测四区是否均为绿色；
        5. 点击右下角进入下一页 (0.936198, 0.890278)。

    产出：
        经验参数已应用且通过绿点校验。
    """
    # 1-4: legacy calibrated clicks from the pre-workflow script. These positions
    # are intentionally executed as-is because the controls are tightly packed.
    clicks = [
        (0.607031, 0.658333, "打开/确认 Webcam View 与参数区域"),
        (0.598437, 0.68287, "选择 Objective 下拉项 4X"),
        (0.603125, 0.681944, "确认 4X 参数项"),
        (0.594271, 0.700463, "定位到经验参数输入区域"),
    ]
    for k, (dx, dy, desc) in enumerate(clicks, 1):
        collector_.execute_action(
            action="click",
            x=dx,
            y=dy,
            step_instruction=f"第八步固定标定点击序列：第 {k} 个位置 - {desc}",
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
    dx, dy = 0.604948, 0.772222
    collector_.execute_action(
        action="click",
        x=dx,
        y=dy,
        step_instruction="点击应用",
    )

    # 轮询：四个参数全部变为绿色即可进入下一步，无需等满 60s
    time_sleep(1.0)  # 等待应用按钮响应
    timeout_s = 60.0
    interval_s = 0.5
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        time_sleep(interval_s)
        screenshot = collector_.get_observation()
        collector_.last_screenshot = screenshot
        if _check_step8_params_all_green(screenshot):
            logger.info("[第八步] 四个参数已全部变绿，进入下一步")
            break
    else:
        msg = "[第八步] 等待参数变绿超时，保存截图后继续执行，请检查 STEP8_PARAM_CHECK_REGIONS 或参数是否应用成功"
        logger.warning(msg)
        save_debug_screenshot(
            collector_=collector_,
            step_name="step8_param_green_timeout",
            action_desc="参数变绿超时",
            extra_info=(
                f"timeout_s={timeout_s}\n"
                f"STEP8_PARAM_CHECK_REGIONS={STEP8_PARAM_CHECK_REGIONS}\n"
                f"STEP8_PARAM_GREEN_MIN_RATIO={STEP8_PARAM_GREEN_MIN_RATIO}\n"
                f"STEP8_STOP_ON_PARAM_TIMEOUT={STEP8_STOP_ON_PARAM_TIMEOUT}\n"
            ),
        )
        if STEP8_STOP_ON_PARAM_TIMEOUT:
            raise RuntimeError(msg)
    dx, dy = 0.936198, 0.890278
    collector_.execute_action(
            action="click",
            x=dx,
            y=dy,
            step_instruction="点击进入下一个界面",
        )
    wait_ui_ready(
        collector_=collector_,
        description="第八步：等待进入 Side View / Single Image 界面",
        use_region=False,
        use_sem_region=False,
        seconds=2.0,
    )
    step8_after_next_select_objective_04x(collector_)

def step8_after_next_select_objective_04x(collector_: TrajectoryCollector) -> None:
    """第八步 Next 后：选择 Objective=0.4X，点击 Apply 后再进入 Side View / Acq。"""
    save_debug_screenshot(
        collector_=collector_,
        step_name="step8_after_next_objective_before",
        action_desc="选择0_4X前_准备Apply",
        extra_info=(
            f"STEP8_AFTER_NEXT_OBJECTIVE_DROPDOWN={STEP8_AFTER_NEXT_OBJECTIVE_DROPDOWN}\n"
            f"STEP8_AFTER_NEXT_OBJECTIVE_04X_OPTION={STEP8_AFTER_NEXT_OBJECTIVE_04X_OPTION}\n"
            f"STEP13_APPLY_BUTTON={STEP13_APPLY_BUTTON}\n"
            "apply_clicked=pending\n"
        ),
    )
    collector_.execute_action(
        action="click",
        x=STEP8_AFTER_NEXT_OBJECTIVE_DROPDOWN[0],
        y=STEP8_AFTER_NEXT_OBJECTIVE_DROPDOWN[1],
        step_instruction="第八步 Next 后：展开 Objective 下拉框",
    )
    wait_ui_ready(
        collector_=collector_,
        description="第八步 Next 后：等待 Objective 下拉展开",
        use_region=False,
        use_sem_region=False,
        seconds=0.5,
    )
    collector_.execute_action(
        action="click",
        x=STEP8_AFTER_NEXT_OBJECTIVE_04X_OPTION[0],
        y=STEP8_AFTER_NEXT_OBJECTIVE_04X_OPTION[1],
        step_instruction="第八步 Next 后：选择 Objective 0.4X",
    )
    wait_ui_ready(
        collector_=collector_,
        description="第八步 Next 后：等待 Objective 0.4X 选择生效",
        use_region=False,
        use_sem_region=False,
        seconds=1.0,
    )
    collector_.execute_action(
        action="click",
        x=STEP13_APPLY_BUTTON[0],
        y=STEP13_APPLY_BUTTON[1],
        step_instruction="第八步 Next 后：点击 Apply 应用 Objective 0.4X",
    )
    wait_for_green_text_region(
        collector_=collector_,
        region=STEP14_OBJECTIVE_APPLY_GREEN_TEXT_REGION,
        description="第八步 Next 后：等待 Objective 0.4X Apply 后绿色文字就绪",
        timeout_s=60.0,
        interval_s=1.0,
        min_ratio=STEP14_OBJECTIVE_APPLY_GREEN_MIN_RATIO,
    )
    save_debug_screenshot(
        collector_=collector_,
        step_name="step8_after_next_objective_after",
        action_desc="选择0_4X后_已Apply",
        extra_info="selected=0.4X\napply_clicked=True\nnext=Side View / Acq\n",
    )

def step9_select_sideview_single_image(collector_: TrajectoryCollector) -> None:
    """第九步前置：依次点击 Side View 和 Acq / Single Image。"""
    save_debug_screenshot(
        collector_=collector_,
        step_name="step9_sideview_single_before",
        action_desc="点击前",
        extra_info=(
            f"STEP8_SIDEVIEW_BUTTON={STEP8_SIDEVIEW_BUTTON}\n"
            f"STEP8_ACQ_SINGLE_IMAGE_BUTTON={STEP8_SINGLE_IMAGE_BUTTON}\n"
        ),
    )
    collector_.execute_action(
        action="click",
        x=STEP8_SIDEVIEW_BUTTON[0],
        y=STEP8_SIDEVIEW_BUTTON[1],
        step_instruction="第九步前：点击 Side View",
    )
    wait_ui_ready(
        collector_=collector_,
        description="第九步前：等待 Side View 生效",
        use_region=False,
        use_sem_region=False,
        seconds=1.0,
    )
    save_debug_screenshot(
        collector_=collector_,
        step_name="step9_after_sideview_click",
        action_desc="点击SideView后",
        extra_info=f"clicked={STEP8_SIDEVIEW_BUTTON}\n",
    )
    collector_.execute_action(
        action="click",
        x=STEP8_SINGLE_IMAGE_BUTTON[0],
        y=STEP8_SINGLE_IMAGE_BUTTON[1],
        step_instruction="第九步前：点击 Acq / Single Image",
    )
    wait_ui_ready(
        collector_=collector_,
        description="第九步前：等待 Acq / Single Image 生效",
        use_region=False,
        use_sem_region=False,
        seconds=1.0,
    )
    save_debug_screenshot(
        collector_=collector_,
        step_name="step9_after_single_image_click",
        action_desc="点击Acq_SingleImage后",
        extra_info=f"clicked={STEP8_SINGLE_IMAGE_BUTTON}\n",
    )

def step9_click_then_double_click_sample_center(collector_: TrajectoryCollector) -> None:
    """
    第九步：界面切换与视场稳定。

    目的：
        通过固定 3 次点击切换到合适的预览/调节界面，并等待 STEP9_SAMPLE_CROP_REGION
        内画面稳定，为 step12（占比）、step14（清晰度）、step15（黑色主体占比）提供一致 ROI。

    操作流程：
        1. 点击 Side View；
        2. 点击 Acq / Single Image；
        3. wait_ui_ready 监测 STEP9_SAMPLE_CROP_REGION 稳定（最长 30s）。

    说明：
        样品质心 CV 双击已移至 step15b；本步不再执行 doubleClick。
    """
    step9_select_sideview_single_image(collector_)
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

def step10_input_90_and_center_sample(collector_: TrajectoryCollector, center_tolerance: float = 0.015) -> None:
    """
    第十步：Motion Controller — 0°/-90° 双视角对中，再调节 Source 到 -20mm。

    目的：
        在 motion controller 面板中确认 0°/-90° 样品投影仍左右居中；
        对中完成后 Source 输入 -30、OCR 确认末两位 30、step size=1、右移 10 次到 -20。

    操作流程：
        1. 点击 STEP10_MOTION_CONTROLLER_TAB；
        2. 双视角闭环对中；
        3. Source -30 → OCR 末两位 30 → step size=1 → 右移 10 次到 -20mm。
    """
    switch_to_motion_controller_tab(collector_, description="第十步：切换到 Motion Controller 页面")

    step10_center_sample_two_angles(
        collector_=collector_,
        center_tolerance=center_tolerance,
        max_center_rounds=10,
        desc_prefix="第十步",
    )

    _step10_move_source_minus30_to_minus20(collector_)

def step11_confirm_and_set_1(collector_: TrajectoryCollector) -> None:
    """
    第十一步：Motion Controller 补充确认与步长设 1。

    目的：
        对第十步后的 Source/detector 相关输入框做确认回车，并将另一输入框
        数值改为 1（与界面步进单位配合，占位坐标需按实机标定）。

    操作流程：
        1. 点击 (0.589063, 0.771296) → Enter；
        2. 点击 (0.597917, 0.727315) → 全选清空 → 输入 1 → Enter。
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

def step12_adjust_until_sample_25pct(
    collector_: TrajectoryCollector,
    target_ratio: float = 0.25,
    max_iterations: int = 30,
    dark_threshold: int = 100,
) -> None:
    """
    第十二步：调节样品在视场中的占比至约 25%。

    目的：
        通过反复点击「放大/靠近」类调节钮，使 STEP9_SAMPLE_CROP_REGION 内
        暗色样品像素占比达到 target_ratio（默认 25%），保证后续对中与扫描视场合适。

    操作流程：
        循环：截图 → _sample_area_ratio_in_region 计算暗区占比 →
        未达标则点击 (0.59974, 0.749074) → 等待界面更新；
        每次迭代保存 step12_ratio 调试图。

    参数：
        target_ratio   : 目标占比（默认 0.25）
        max_iterations : 最大点击次数（默认 30）
        dark_threshold : 二值化阈值（默认 100）
    """
    btn_x, btn_y = 0.59974, 0.749074
    for it in range(max_iterations):
        screenshot = collector_.get_observation()
        collector_.last_screenshot = screenshot
        ratio = _sample_area_ratio_in_region(screenshot, STEP9_SAMPLE_CROP_REGION, dark_threshold)
        logger.info(f"[第十二步] 第 {it + 1} 次：样品占比={ratio*100:.1f}%，目标={target_ratio*100:.0f}%")
        save_debug_screenshot(
            collector_,
            "step12_ratio",
            f"iter{it+1}_ratio{ratio*100:.1f}pct",
            extra_info=f"ratio={ratio*100:.1f}%\ntarget={target_ratio*100:.0f}%",
        )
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
    第十三步：固定点击序列（含物镜/界面切换）。

    目的：
        按实验室标定的 5 个坐标依次点击，完成从低倍到高倍（如 1X→4X）等
        界面切换；部分点击之间需等待镜头与预览刷新。

    操作流程：
        1. 开始前 time_sleep(10) 等待上一界面稳定；
        2. 依次点击 positions 列表 5 个坐标（每次间隔 0.5s）；
        3. wait_ui_ready 1s。

    坐标列表（归一化 x, y）：
        (0.27526, 0.686111), (0.331771, 0.710185), (0.319531, 0.746296)×2,
        (0.460417, 0.803704)

    注意：
        第 3、4 次为同一点；切换镜头后预览变化大，可考虑增加 region 稳定检测。
    """
    #加一个识别判断是否稳定这一步是是切换镜头，主要就是从1x切换到4x，中间有一步需要等待的时间比较长，增加图片判别
    time_sleep(10)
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
    # 最后一次点击为 Apply：等待固定位置文字变绿，表示倍镜切换稳定后再进入第十四步。
    wait_for_green_text_region(
        collector_=collector_,
        region=STEP14_OBJECTIVE_APPLY_GREEN_TEXT_REGION,
        description="第十三步：等待倍镜 Apply 后绿色文字就绪",
        timeout_s=90.0,
        interval_s=1.0,
        min_ratio=STEP14_OBJECTIVE_APPLY_GREEN_MIN_RATIO,
    )

def _objective_chain_from_current_to_target(
    target_objective_name: str,
    current_objective_name: str = STEP13_OBJECTIVE_START_NAME,
) -> list[str]:
    """生成从当前物镜逐级切到目标物镜的链，不包含当前物镜本身。"""
    ordered = ["FPX", "0.4X", "4X", "20X", "40X"]
    target = target_objective_name.strip().upper()
    current = current_objective_name.strip().upper()
    if target not in ordered:
        logger.warning(f"[第十三步] 未知目标物镜 {target_objective_name}，按原值直接尝试")
        return [target_objective_name]
    if current not in ordered:
        current = "0.4X"

    current_idx = ordered.index(current)
    target_idx = ordered.index(target)
    if target_idx <= current_idx:
        return [] if target_idx == current_idx else [target_objective_name]
    return ordered[current_idx + 1: target_idx + 1]

def _resolve_target_objective_from_resolution(
    resolution_bin2_um: float | None,
    final_objective_name: str | None = None,
) -> str:
    """按输入体素确定目标物镜；未命中时使用传入兜底物镜。"""
    target_objective = final_objective_name or STEP13_OBJECTIVE_START_NAME
    if resolution_bin2_um is not None:
        looked_up = _lookup_objective_from_resolution_bin2(resolution_bin2_um)
        if looked_up is not None:
            target_objective = looked_up
    return target_objective

def _step13_switch_objective_and_apply(
    collector_: TrajectoryCollector,
    objective_name: str,
    resolution_bin2_um: float | None = None,
    target_objective_name: str | None = None,
    chain: list[str] | None = None,
) -> None:
    """第十三步单次动作：选择一个物镜、点击 Apply、等待绿色文字稳定。"""
    option_pos = STEP13_OBJECTIVE_OPTION_POSITIONS.get(objective_name)
    if option_pos is None or option_pos == (0.0, 0.0):
        raise RuntimeError(f"[第十三步] 物镜 {objective_name} 没有有效选项坐标")

    switch_to_acquisition_tab(collector_, description=f"第十三步：切换到 Acquisition 页面（准备切 {objective_name}）")
    logger.info(
        f"[第十三步] 准备切换物镜 {objective_name}: "
        f"dropdown={STEP13_OBJECTIVE_DROPDOWN}, option={option_pos}, apply={STEP13_APPLY_BUTTON}"
    )
    save_debug_screenshot(
        collector_,
        f"step13_{objective_name}_before_dropdown",
        f"准备展开{objective_name}下拉",
        extra_info=(
            f"dropdown={STEP13_OBJECTIVE_DROPDOWN}\n"
            f"option={option_pos}\n"
            f"apply={STEP13_APPLY_BUTTON}\n"
        ),
    )
    collector_.execute_action(
        action="click",
        x=STEP13_OBJECTIVE_DROPDOWN[0],
        y=STEP13_OBJECTIVE_DROPDOWN[1],
        step_instruction=f"第十三步：展开 Objective 下拉框（目标 {objective_name}）",
    )
    wait_ui_ready(
        collector_=collector_,
        description=f"第十三步：等待 Objective 下拉展开（{objective_name}）",
        use_region=False,
        use_sem_region=False,
        seconds=0.5,
    )
    collector_.execute_action(
        action="click",
        x=option_pos[0],
        y=option_pos[1],
        step_instruction=f"第十三步：选择物镜 {objective_name}",
    )
    wait_ui_ready(
        collector_=collector_,
        description=f"第十三步：等待物镜 {objective_name} 选择生效",
        use_region=False,
        use_sem_region=False,
        seconds=0.5,
    )
    collector_.execute_action(
        action="click",
        x=STEP13_APPLY_BUTTON[0],
        y=STEP13_APPLY_BUTTON[1],
        step_instruction=f"第十三步：点击 Apply 切换到 {objective_name}",
    )
    wait_for_green_text_region(
        collector_=collector_,
        region=STEP14_OBJECTIVE_APPLY_GREEN_TEXT_REGION,
        description=f"第十三步：等待倍镜 {objective_name} Apply 后绿色文字就绪",
        timeout_s=90.0,
        interval_s=1.0,
        min_ratio=STEP14_OBJECTIVE_APPLY_GREEN_MIN_RATIO,
    )
    save_debug_screenshot(
        collector_,
        f"step13_objective_{objective_name}",
        f"切换到{objective_name}后",
        extra_info=(
            f"resolution_bin2_um={resolution_bin2_um}\n"
            f"target_objective={target_objective_name}\n"
            f"chain={chain}\n"
        ),
    )

def step13_adjust_resolution_objective_chain(
    collector_: TrajectoryCollector,
    resolution_bin2_um: float | None = None,
    final_objective_name: str | None = None,
) -> str:
    """
    第十三步：按目标体素逐级切换物镜。

    例：输入体素 0.5 um → Table3 命中 40X → 从当前 0.4X 依次切 4X、20X、40X。
    每次选择物镜后点击 Apply，并等待固定绿色文字区域稳定。
    """
    target_objective = _resolve_target_objective_from_resolution(resolution_bin2_um, final_objective_name)
    chain = _objective_chain_from_current_to_target(
        target_objective_name=target_objective,
        current_objective_name=STEP13_OBJECTIVE_START_NAME,
    )
    logger.info(
        f"[第十三步] 目标体素={resolution_bin2_um}um, "
        f"目标物镜={target_objective}, 逐级切换链={chain or '[无需切换]'}"
    )

    for obj in chain:
        _step13_switch_objective_and_apply(
            collector_=collector_,
            objective_name=obj,
            resolution_bin2_um=resolution_bin2_um,
            target_objective_name=target_objective,
            chain=chain,
        )

    return target_objective

def step13_to_step15_objective_adjustment_loop(
    collector_: TrajectoryCollector,
    resolution_bin2_um: float | None = None,
    final_objective_name: str | None = None,
    min_clarity: float = 150.0,
    max_left_clicks: int = 15,
) -> str:
    """
    第十三到十五步循环：每切换一个倍镜，完成 detector 调节、黑色主体检查；中间倍镜 step14 后重新对中。

    例：0.5 um → 40X 时，流程为：
    4X → step14(边界) → 对中 → step15 → 20X → step14(边界) → 对中 → step15
    → 40X → step14(边界+分辨率) → [跳过最后对中] → step15
    """
    target_objective = _resolve_target_objective_from_resolution(resolution_bin2_um, final_objective_name)
    chain = _objective_chain_from_current_to_target(
        target_objective_name=target_objective,
        current_objective_name=STEP13_OBJECTIVE_START_NAME,
    )
    if not chain:
        chain = [target_objective]

    logger.info(
        f"[第13-15步循环] 目标体素={resolution_bin2_um}um, "
        f"目标物镜={target_objective}, 循环链={chain}"
    )

    current_objective = STEP13_OBJECTIVE_START_NAME
    for obj in chain:
        objective_switched = False
        if obj.strip().upper() != current_objective.strip().upper():
            save_debug_screenshot(collector_, f"step13_{obj}_before", f"切换{obj}前")
            _step13_switch_objective_and_apply(
                collector_=collector_,
                objective_name=obj,
                resolution_bin2_um=resolution_bin2_um,
                target_objective_name=target_objective,
                chain=chain,
            )
            save_debug_screenshot(collector_, f"step13_{obj}_after", f"切换{obj}后")
            current_objective = obj
            objective_switched = True

        if not objective_switched:
            logger.info(
                f"[第13-15步循环] 物镜 {obj} 未发生切换，跳过第十四步 detector 调节"
            )
        else:
            is_target_objective = obj.strip().upper() == target_objective.strip().upper()
            save_debug_screenshot(collector_, f"step14_{obj}_before", f"{obj}_清晰度调节前")
            step14_input_100_and_adjust_until_clear(
                collector_=collector_,
                target_resolution_um=resolution_bin2_um,
                adjust_resolution=is_target_objective,
                min_clarity=min_clarity,
                max_left_clicks=max_left_clicks,
            )
            save_debug_screenshot(collector_, f"step14_{obj}_after", f"{obj}_清晰度调节后")

            if STEP14_SKIP_FINAL_RECENTER and is_target_objective:
                logger.info(
                    f"[第13-15步循环] 物镜 {obj} 为目标倍镜，暂时跳过 step14 后最后一次双视角对中"
                )
            else:
                logger.info(f"[第13-15步循环] 物镜 {obj} detector 调节完成，开始双视角对中")
                save_debug_screenshot(collector_, f"step14_{obj}_recenter_before", f"{obj}_对中前")
                step10_center_sample_two_angles(
                    collector_=collector_,
                    center_tolerance=STEP10_CENTER_TOLERANCE_AFTER_STEP14,
                    max_center_rounds=5,
                    desc_prefix=f"倍镜{obj} step14后",
                )
                save_debug_screenshot(collector_, f"step14_{obj}_recenter_after", f"{obj}_对中后")

        save_debug_screenshot(collector_, f"step15_{obj}_before", f"{obj}_黑色主体占比检查前")
        current_objective = step15_prepare_before_scan(
            collector_=collector_,
            initial_objective_name=obj,
            fallback_objectives=[],
        )
        save_debug_screenshot(collector_, f"step15_{obj}_after", f"{obj}_黑色主体占比检查后")
        logger.info(f"[第13-15步循环] 物镜 {obj} 已完成 step14/step15，当前物镜={current_objective}")

    return current_objective

def _step14_finish_when_boundary_ready(
    collector_: TrajectoryCollector,
    *,
    adjust_resolution: bool,
    target_resolution_um: float | None,
    resolution_tolerance_um: float,
    max_resolution_adjust_clicks: int,
) -> None:
    if adjust_resolution:
        logger.info(
            "[第十四步] 已到达目标倍镜；当前 detector 调节以目标分辨率达标或 Side View 轮廓清晰为停止条件，"
            "不再进入单独的 Pixel size 微调循环"
        )
    else:
        logger.info("[第十四步] Side View 画面清晰且边界可辨，完成 detector 调节")


def _step14_agent_adjust_boundary(
    collector_: TrajectoryCollector,
    *,
    adjust_resolution: bool,
    target_resolution_um: float | None,
    max_left_clicks: int,
    resolution_tolerance_um: float,
    max_resolution_adjust_clicks: int,
) -> None:
    def _wait_stable() -> None:
        wait_ui_ready(
            collector_=collector_,
            description="第十四步：等待 detector 边界调节生效",
            use_region=False,
            seconds=2.5,
        )

    def build_inputs(iteration: int, screenshot) -> dict:
        metrics = _step_sample_boundary_metrics(
            screenshot,
            crop_region=STEP9_SAMPLE_CROP_REGION,
            min_width_ratio=STEP14_SAMPLE_WIDTH_MIN,
            max_width_ratio=STEP14_SAMPLE_WIDTH_MAX,
        )
        clarity_score = _region_clarity_score(screenshot, STEP9_SAMPLE_CROP_REGION)
        edge_quality = _step14_side_edge_quality(screenshot, STEP9_SAMPLE_CROP_REGION)
        current_pixel_size_um: float | None = None
        resolution_satisfied = False
        if adjust_resolution and target_resolution_um is not None:
            current_pixel_size_um = read_pixel_size_um(
                collector_,
                desc=f"第十四步：Detector 调节分辨率达标检查 ({iteration})",
            )
            resolution_satisfied = (
                current_pixel_size_um is not None
                and abs(current_pixel_size_um - target_resolution_um) <= resolution_tolerance_um
            )
        raw_distance = assert_detector_distance_safe(collector_, "第十四步：Agent 读取 detector 距离")
        return {
            "task": "adjust_detector_boundary",
            "iteration": iteration,
            "min_width_ratio": STEP14_SAMPLE_WIDTH_MIN,
            "max_width_ratio": STEP14_SAMPLE_WIDTH_MAX,
            "metrics": metrics._asdict(),
            "clarity_score": round(float(clarity_score), 4),
            "edge_quality": edge_quality,
            "target_resolution_um": target_resolution_um if adjust_resolution else None,
            "current_pixel_size_um": current_pixel_size_um,
            "resolution_tolerance_um": resolution_tolerance_um if adjust_resolution else None,
            "resolution_satisfied": resolution_satisfied,
            "allowed_step_size_range": [5, 100],
            "step_size_rule": "Detector 调节时 step_size 必须在 5 到 100 之间选择。",
            "detector_pixel_size_direction_rule": (
                "真实运行中 detector 右移会让 Pixel Size 变小，detector 左移会让 Pixel Size 变大；"
                "current_pixel_size_um > target_resolution_um 时应右移，"
                "current_pixel_size_um < target_resolution_um 时应左移。"
            ),
            "visual_goal": (
                "调节 detector。若 current_pixel_size_um 已达到 target_resolution_um±tolerance，立即进入下一步；"
                "否则 direction 优先按 Pixel Size 与目标值关系决定，再根据 Side View 页面中样品主体左右轮廓是否明显、连续、过渡窄来决定步长和是否继续调节。"
            ),
            "crop_region": STEP9_SAMPLE_CROP_REGION,
            "adjust_resolution_flag_ignored": bool(adjust_resolution),
            "detector_distance_mm": normalized_detector_distance_mm(raw_distance),
        }

    def apply_decision(decision, screenshot) -> None:
        save_debug_screenshot(
            collector_,
            "step14_boundary_agent",
            f"agent_{decision.direction}_{decision.step_size}",
            extra_info=f"reason={decision.reason}\n",
        )
        apply_detector_move(
            collector_,
            decision.direction,
            decision.step_size,
            int(decision.click_count),
            "第十四步：Agent 边界调节",
            step_size_input=STEP14_DETECTOR_STEP_SIZE,
            btn_left=STEP14_DETECTOR_BTN_LEFT,
            btn_right=STEP14_DETECTOR_BTN_RIGHT,
        )

    def on_proceed(_decision) -> bool:
        screenshot = collector_.get_observation()
        metrics = _step_sample_boundary_metrics(
            screenshot,
            crop_region=STEP9_SAMPLE_CROP_REGION,
            min_width_ratio=STEP14_SAMPLE_WIDTH_MIN,
            max_width_ratio=STEP14_SAMPLE_WIDTH_MAX,
        )
        clarity_score = _region_clarity_score(screenshot, STEP9_SAMPLE_CROP_REGION)
        edge_quality = _step14_side_edge_quality(screenshot, STEP9_SAMPLE_CROP_REGION)
        if adjust_resolution and target_resolution_um is not None:
            current_pixel_size_um = read_pixel_size_um(
                collector_,
                desc="第十四步：Agent proceed 校验目标分辨率",
            )
            if (
                current_pixel_size_um is not None
                and abs(current_pixel_size_um - target_resolution_um) <= resolution_tolerance_um
            ):
                logger.info(
                    f"[第十四步] Pixel size={current_pixel_size_um:.4f} um 已达到目标 "
                    f"{target_resolution_um:.4f}±{resolution_tolerance_um:.4f} um，停止 detector 调节"
                )
                _step14_finish_when_boundary_ready(
                    collector_,
                    adjust_resolution=adjust_resolution,
                    target_resolution_um=target_resolution_um,
                    resolution_tolerance_um=resolution_tolerance_um,
                    max_resolution_adjust_clicks=max_resolution_adjust_clicks,
                )
                return True

        if not edge_quality.get("ok"):
            logger.warning(
                f"[第十四步] Agent 请求 proceed 但左右轮廓仍不够清晰，继续调节；"
                f"clarity={clarity_score:.2f}, edge_quality={edge_quality}"
            )
            return False
        logger.info(
            f"[第十四步] Agent 请求 proceed，接受模型画面判断；"
            f"本地参考 metrics_ok={metrics.ok}, clarity={clarity_score:.2f}, "
            f"edge_quality={edge_quality}, detail={metrics.detail}"
        )
        _step14_finish_when_boundary_ready(
            collector_,
            adjust_resolution=adjust_resolution,
            target_resolution_um=target_resolution_um,
            resolution_tolerance_um=resolution_tolerance_um,
            max_resolution_adjust_clicks=max_resolution_adjust_clicks,
        )
        return True

    run_agent_adjustment_loop(
        collector_,
        task_name="step14_boundary",
        prompt="prompts/adjust_detector_boundary.md",
        max_iterations=None,
        build_inputs=build_inputs,
        get_screenshot=lambda: collector_.get_observation(),
        apply_decision=apply_decision,
        wait_after_apply=_wait_stable,
        on_proceed=on_proceed,
    )


def _step14_adjust_boundary_legacy(
    collector_: TrajectoryCollector,
    *,
    adjust_resolution: bool,
    target_resolution_um: float | None,
    max_left_clicks: int,
    resolution_tolerance_um: float,
    max_resolution_adjust_clicks: int,
) -> None:
    for it in range(max_left_clicks + 1):
        wait_ui_ready(
            collector_=collector_,
            description="第十四步：等待界面稳定后检测样品边界",
            use_region=False,
            seconds=1.5,
        )
        screenshot = collector_.get_observation()
        collector_.last_screenshot = screenshot
        metrics = _step_sample_boundary_metrics(
            screenshot,
            crop_region=STEP9_SAMPLE_CROP_REGION,
            min_width_ratio=STEP14_SAMPLE_WIDTH_MIN,
            max_width_ratio=STEP14_SAMPLE_WIDTH_MAX,
        )
        ready = metrics.ok
        width_ratio = metrics.width_ratio
        detail = metrics.detail
        logger.info(
            f"[第十四步] 第 {it + 1} 次边界检测：ready={ready}, "
            f"black_width_ratio={width_ratio:.1%}, {detail}"
        )
        save_debug_screenshot(
            collector_,
            "step14_boundary",
            f"iter{it+1}_width{width_ratio:.0%}",
            extra_info=(
                f"ready={ready}\n"
                f"black_width_ratio={width_ratio:.4f}\n"
                f"target_width_ratio={STEP14_SAMPLE_WIDTH_MIN:.4f}~{STEP14_SAMPLE_WIDTH_MAX:.4f}\n"
                f"{detail}\n"
            ),
        )
        if ready:
            _step14_finish_when_boundary_ready(
                collector_,
                adjust_resolution=adjust_resolution,
                target_resolution_um=target_resolution_um,
                resolution_tolerance_um=resolution_tolerance_um,
                max_resolution_adjust_clicks=max_resolution_adjust_clicks,
            )
            return

        if it >= max_left_clicks:
            break

        direction = _decide_detector_move_for_sample_boundary(
            metrics,
            STEP14_SAMPLE_WIDTH_MIN,
            STEP14_SAMPLE_WIDTH_MAX,
        )
        if direction is None:
            logger.warning(
                f"[第十四步] 边界未完全达标但无法判定移动方向，停止 detector 调节：{detail}"
            )
            break
        _click_detector_direction(
            collector_,
            direction,
            f"第十四步：边界未达标 detector {'右移' if direction == 'right' else '左移'} ({it + 1}/{max_left_clicks})",
        )

    raise RuntimeError(
        f"[第十四步] 达到最大调节 {max_left_clicks} 次后样品边界/宽度仍未达标（要求 "
        f"{STEP14_SAMPLE_WIDTH_MIN:.0%}~{STEP14_SAMPLE_WIDTH_MAX:.0%}），"
        f"请检查 STEP9_SAMPLE_CROP_REGION 或 detector 移动方向。"
    )

def step14_input_100_and_adjust_until_clear(
    collector_: TrajectoryCollector,
    target_resolution_um: float | None = None,
    adjust_resolution: bool = False,
    min_clarity: float = 150.0,
    max_left_clicks: int = 15,
    resolution_tolerance_um: float = STEP14_RESOLUTION_TOLERANCE_UM,
    max_resolution_adjust_clicks: int = STEP14_MAX_RESOLUTION_ADJUST_CLICKS,
) -> None:
    """
    第十四步：切换倍镜后调节 detector，使当前 Side View 画面清晰、样品边界完整可辨。

    前置：本步仅在 step13_to_step15 循环中「实际切换了倍镜」后调用。
    第十步对中等流程不得调节 detector。

    目的：
        让模型观察 Side View 页面，判断样品主体是否清晰、边界是否可辨、尺寸是否合适。
        若当前 Pixel size 已达到用户设定目标分辨率，则停止 detector 调节；
        未达标时再根据 Side View 轮廓清晰度继续判断 left/right。
        对中由调用方在 step14 完成后执行。

    操作流程：
        1. 点击 STEP10_MOTION_CONTROLLER_TAB；
        2. 模型观察 STEP9_SAMPLE_CROP_REGION 对应的 Side View 画面；
        3. 若 Pixel size 达到 target_resolution_um±tolerance，完成本步；
        4. 未达标且不清晰、边界不可辨或尺寸不合适时调节 detector。

    参数：
        target_resolution_um          : 目标 Pixel size；目标倍镜下用于停止 detector 调节
        adjust_resolution             : 是否在目标倍镜下启用目标分辨率停止条件
        min_clarity                   : 保留兼容字段；模型以截图视觉判断为主
        max_left_clicks               : 边界未达标时最多调节次数（默认 15）
        resolution_tolerance_um       : Pixel size 达标容差
        max_resolution_adjust_clicks  : 保留兼容字段
    """
    if hasattr(collector_, "_last_detector_step_size"):
        delattr(collector_, "_last_detector_step_size")

    # 1. 切到 motion controller 标签页
    switch_to_motion_controller_tab(collector_, description="第十四步：切换到 Motion Controller 页面")

    if agent_enabled():
        _step14_agent_adjust_boundary(
            collector_,
            adjust_resolution=adjust_resolution,
            target_resolution_um=target_resolution_um,
            max_left_clicks=max_left_clicks,
            resolution_tolerance_um=resolution_tolerance_um,
            max_resolution_adjust_clicks=max_resolution_adjust_clicks,
        )
        return

    _step14_adjust_boundary_legacy(
        collector_,
        adjust_resolution=adjust_resolution,
        target_resolution_um=target_resolution_um,
        max_left_clicks=max_left_clicks,
        resolution_tolerance_um=resolution_tolerance_um,
        max_resolution_adjust_clicks=max_resolution_adjust_clicks,
    )

def step15_prepare_before_scan(
    collector_: TrajectoryCollector,
    initial_objective_name: str,
    fallback_objectives: list[str] | None = None,
) -> str:
    """
    第十五步：扫描前运动参数与 Side View 黑色主体占比检查。

    目的：
        保持第十四步调好的 Source/detector 位置，只复查 detector 安全距离；
        随后确认样品在 STEP15 Side View 裁剪框内黑色主体宽度占比达标且左右边界可见；
        若不达标则切换物镜重试。

    操作流程：
        1. 切换到 Motion Controller，OCR 复查 detector 安全距离；
        2. _step15_sample_fills_crop_region：检测黑色主体宽度占比与左右边界；
        3. 若宽度占比不在 30%~80% 或左右边界不可辨：
           点击 STEP15_ACQUISITION_TAB → select_objective_in_scan_setup(fallback)；
        4. 仍不达标则 pyautogui.confirm 询问是否继续。

    参数：
        initial_objective_name : 启动时 Table3/用户输入的物镜
        fallback_objectives  : 回退列表 STEP15_FALLBACK_OBJECTIVES

    返回：
        str — 最终采用的 scan_objective_name
    """
    chain = fallback_objectives if fallback_objectives is not None else list(STEP15_FALLBACK_OBJECTIVES)
    current_objective = initial_objective_name

    switch_to_motion_controller_tab(collector_, description="第十五步：切换到 Motion Controller 页面")

    assert_detector_distance_safe(collector_, "第十五步：保持第十四步 detector 位置，仅复查安全距离")

    def _black_body_check(tag: str) -> tuple[bool, float, float, str]:
        wait_ui_ready(
            collector_=collector_,
            description="第十五步：等待界面稳定后检测黑色主体占比",
            use_region=False,
            seconds=1.5,
        )
        screenshot = collector_.get_observation()
        collector_.last_screenshot = screenshot
        fills, rw, rh, detail = _step15_sample_fills_crop_region(screenshot)
        logger.info(f"[第十五步] 黑色主体占比判定 [{tag}] objective={current_objective}: {fills} — {detail}")
        save_debug_screenshot(
            collector_,
            "step15_fill",
            f"黑色主体检查_{tag}_{current_objective}",
            extra_info=(
                f"objective={current_objective}\nfills={fills}\nblack_width_ratio={rw:.4f}\n"
                f"height_ratio={rh:.4f}\n{detail}"
            ),
        )
        return fills, rw, rh, detail

    fills, rw, rh, detail = _black_body_check("initial")
    if fills:
        return current_objective

    for next_name in chain:
        if next_name == current_objective:
            continue
        logger.info(f"[第十五步] 黑色主体占比/边界未达标，点击 Acquisition 并切换物镜 → {next_name}")
        collector_.execute_action(
            action="click",
            x=STEP15_ACQUISITION_TAB[0],
            y=STEP15_ACQUISITION_TAB[1],
            step_instruction="第十五步：点击 Acquisition",
        )
        time_sleep(0.4)
        select_objective_in_scan_setup(collector_, next_name)
        current_objective = next_name
        wait_ui_ready(
            collector_=collector_,
            description="第十五步：切换物镜后等待预览稳定",
            use_region=False,
            seconds=2.0,
        )
        fills, rw, rh, detail = _black_body_check(f"obj_{next_name}")
        if fills:
            logger.info(f"[第十五步] 切换至 {next_name} 后黑色主体占比/边界已达标")
            return current_objective

    choice = pyautogui.confirm(
        text=(
            f"已尝试当前物镜及回退列表，黑色主体占比或左右边界仍未达标。\n{detail}\n\n"
            "是否仍继续扫描？"
        ),
        title="第十五步",
        buttons=["继续", "停止"],
    )
    if choice != "继续":
        raise RuntimeError("用户中止：黑色主体占比/边界未达标且未选择继续")
    return current_objective

def step15b_double_click_sample_center_by_cv(collector_: TrajectoryCollector) -> None:
    """
    第十五步 b：CV 质心双击 — 触发「样品两侧对齐」。

    目的：
        在 Scout 预览中双击样品质心，使 ZEISS 软件自动将样品两侧与视场对齐；
        执行两次并重新 CV 检测，提高高倍切换后的对中精度。

    操作流程：
        1. Side View 投影检测（与第十步相同，探针模式优先顶部圆球）得归一化质心；
        2. doubleClick 第 1 次 → 等待 1s → 再识别 → doubleClick 第 2 次；
        3. pyautogui.confirm 人工确认；失败时可手动点选质心并记录。

    产出：
        调试图 output/step15b_sample/；step17 多物镜链中每切换物镜也会复用本函数。
    """
    import cv2

    def _do_double_click(nx: float, ny: float, desc: str) -> None:
        collector_.execute_action(action="doubleClick", x=nx, y=ny, step_instruction=desc)
        wait_ui_ready(collector_=collector_, description="等待双击完成", use_region=False, seconds=2.0)

    debug_dir = os.path.join(CURR_DIR, "output", "step15b_sample")
    os.makedirs(debug_dir, exist_ok=True)

    def _detect_and_save(tag: str) -> tuple[float | None, float | None]:
        screenshot = collector_.get_observation()
        collector_.last_screenshot = screenshot
        location = _step10_detect_projection_sample_for_centering(screenshot, collector_=collector_)
        if location is not None:
            try:
                marked = draw_projection_sample_detection(screenshot, location)
                cv2.imwrite(os.path.join(debug_dir, f"{tag}_marked.png"), marked)
            except Exception as exc:
                logger.debug(f"[第十五步后] 保存投影检测调试图失败: {exc}")
            img_w, img_h = screenshot.size
            return location.center_x / img_w, location.center_y / img_h
        return None, None

    # 第一次：CV 动态识别样品质心并双击
    sample_x, sample_y = _detect_and_save("attempt1")
    if sample_x is not None and sample_y is not None:
        logger.info(f"[第十五步后] 第1次 CV 质心=({sample_x:.6f},{sample_y:.6f})")
        _do_double_click(sample_x, sample_y, "第十五步后：第1次双击CV质心（样品两侧对齐）")
    else:
        logger.warning("[第十五步后] 第1次未检测到有效质心，跳过自动双击")

    # 第二次：再次 CV 动态识别质心并双击
    time_sleep(1.0)
    sample_x, sample_y = _detect_and_save("attempt2")
    if sample_x is not None and sample_y is not None:
        logger.info(f"[第十五步后] 第2次 CV 质心=({sample_x:.6f},{sample_y:.6f})")
        _do_double_click(sample_x, sample_y, "第十五步后：第2次双击CV质心（样品两侧对齐）")
    else:
        logger.warning("[第十五步后] 第2次未检测到有效质心，跳过自动双击")

    # 由人判断是否可行
    resp = pyautogui.confirm(
        text="CV 识别的样品质心双击是否正确？两侧是否已对齐？",
        title="第十五步后：人工确认",
        buttons=["可行，继续", "不可行，需手动点击"],
    )
    if resp == "可行，继续":
        logger.info("[第十五步后] 用户确认自动选择可行，继续")
        return

    # 不可行：由人点击，程序记录位置并执行双击
    pyautogui.alert(
        text="请在弹出的图像窗口中点击正确的样品质心位置，点击后窗口将关闭。",
        title="第十五步后：手动选择",
        button="确定",
    )
    screenshot = collector_.get_observation()
    collector_.last_screenshot = screenshot
    clicked = _wait_for_user_click_on_image(screenshot, "第十五步后：请点击正确样品质心")
    if clicked is not None:
        cx, cy = clicked
        logger.info(f"[第十五步后] 人工记录位置: x_norm={cx:.6f}, y_norm={cy:.6f}")
        record_path = os.path.join(CURR_DIR, "output", "step15b_manual_click_record.txt")
        os.makedirs(os.path.dirname(record_path), exist_ok=True)
        with open(record_path, "a", encoding="utf-8") as f:
            f.write(f"{datetime.datetime.now().isoformat()} x_norm={cx:.6f} y_norm={cy:.6f}\n")
        _do_double_click(cx, cy, "第十五步后：按人工点击位置双击")
    else:
        logger.warning("[第十五步后] 用户未点击或取消，跳过手动双击")

def step16_select_objective_filter_and_ref(
    collector_: TrajectoryCollector,
    objective_name: str,
    current_exposure_s: int,
    intensity_threshold: int = STEP16_INTENSITY_THRESHOLD,
) -> int:
    """
    第十六步：物镜、滤片、Stop/Ref 与曝光校准（Acquisition 前最后一轮 Scout 设置）。

    目的：
        在最终扫描物镜下完成透过率滤片选择，Apply 后拍照，再根据屏幕上显示的
        Transmittance 计算最小整数曝光时间，使 Transmittance × exposure_s > 5000。

    操作流程：
        1. select_objective_in_scan_setup(objective_name)；
        2. Stop → Ref → 鼠标悬停样品 → 模型读取 Transmittance → 查表换滤片；
        3. 点击普通 Apply，使滤片设置生效；
        4. 点击拍摄按钮做单张采集；
        5. 读取屏幕上的 Transmittance，计算最小整数 exposure_s，使 Transmittance × exposure_s > 5000；
        6. 在 STEP16_EXPOSURE_INPUT_POS 写入曝光时间，再点击普通 Apply；
        4. 点击 STEP15_ACQUISITION_TAB。

    参数：
        objective_name, current_exposure_s, intensity_threshold

    返回：
        int — 校准后的整数秒 exposure_s，供 run_single_powder_scan 使用
    """
    # ── 1. 下拉点选物镜，使用所选物镜查看样品 ──────────────────────────
    logger.info(f"[第十六步] 下拉点选物镜: {objective_name}")
    select_objective_in_scan_setup(collector_, objective_name)
    wait_ui_ready(
        collector_=collector_,
        description=f"第十六步：等待物镜 {objective_name} 切换后图像更新",
        use_region=False,
        seconds=2.0,
    )

    # ── 2. Stop → Ref → 悬停样品 → 模型读取 Transmittance → 换滤片 ─────
    transmission_val, filter_name = _prepare_read_transmission_and_select_filter(
        collector_, objective_name, log_tag="第十六步"
    )

    # ── 3. 滤片完成后点击 Apply，再拍照 ─────────────────────────────
    _click_acquisition_apply(
        collector_,
        f"第十六步：滤片 {filter_name} 已选择，点击 Apply 使滤片生效",
    )
    step17_single_capture_by_camera_icon(collector_)

    # ── 4. 拍照后读取屏幕 Transmittance，按 Transmittance × exposure > 5000 计算曝光 ──
    exposure_s = max(STEP16_MIN_EXPOSURE_S, int(math.ceil(float(current_exposure_s))))
    post_capture_text, _decision = qwen_read_screen_region(
        collector_,
        name="transmission_after_capture_read",
        label="第十六步：拍照后 Transmittance",
        region=STEP16_TRANSMISSION_OCR_REGION,
        expected="transmission",
        unit_hint="counts_or_value",
        instruction=(
            "观察拍照后屏幕上显示的 Transmittance 数值。读取用于计算曝光时间的数字，"
            "不要读取 Voltage、Power、Projection、Pixel Size 或 Exposure 输入框。"
        ),
    )
    post_capture_transmission = (
        _parse_float_from_text(post_capture_text)
        if post_capture_text
        else None
    )
    if post_capture_transmission is not None:
        transmission_val = post_capture_transmission
    logger.info(
        f"[第十六步] 拍照后 Transmittance 模型读数='{post_capture_text}', "
        f"解析={post_capture_transmission}, 用于曝光计算={transmission_val}"
    )

    new_exposure = (
        _minimum_exposure_for_transmittance(transmission_val, intensity_threshold)
        if transmission_val is not None
        else None
    )
    if new_exposure is None:
        logger.warning(
            f"[第十六步] 无法根据 Transmittance={transmission_val} 计算曝光，"
            f"保留当前曝光 {exposure_s}s"
        )
    else:
        logger.info(
            f"[第十六步] Transmittance={transmission_val}, "
            f"计算最小曝光={new_exposure}s，使 {transmission_val}×{new_exposure}="
            f"{transmission_val * new_exposure:.2f} > {intensity_threshold}"
        )
        exposure_s = new_exposure
        _input_exposure_in_scan_setup(collector_, exposure_s)
        _click_acquisition_apply(
            collector_,
            f"第十六步：曝光时间 {exposure_s}s 已填写，点击 Apply 使曝光生效",
        )

    # ── 5. 图像稳定后点击 Acquisition ─────────────────────────────
    collector_.execute_action(
        action="click",
        x=STEP15_ACQUISITION_TAB[0],
        y=STEP15_ACQUISITION_TAB[1],
        step_instruction="第十六步：图像稳定后点击 Acquisition",
    )
    wait_ui_ready(
        collector_=collector_,
        description="第十六步：等待 Acquisition 点击生效",
        use_region=False,
        seconds=1.0,
    )
    return exposure_s

def step17_single_capture_by_camera_icon(collector_: TrajectoryCollector) -> None:
    """
    第十七步（子步骤）：单张 Scout 采集。

    目的：
        在多物镜对中与滤片设置完成后，点击预览区中间相机图标，采集一张
        参考投影/预览图（QuickRef 流程中的 single capture）。

    操作：
        点击 STEP17_CAMERA_SINGLE_CAPTURE_BUTTON，等待 2s。

    说明：
        通常由 step17_multi_objective_center_and_capture 在物镜链全部完成后调用。
    """
    collector_.execute_action(
        action="click",
        x=STEP17_CAMERA_SINGLE_CAPTURE_BUTTON[0],
        y=STEP17_CAMERA_SINGLE_CAPTURE_BUTTON[1],
        step_instruction="第十七步：点击拍摄，点击中间相机图标进行单张采集",
    )
    wait_ui_ready(
        collector_=collector_,
        description="第十七步：等待单张采集完成",
        use_region=False,
        seconds=2.0,
    )

def step17_multi_objective_center_and_capture(
    collector_: TrajectoryCollector,
    resolution_bin2_um: float | None = None,
    final_objective_name: str = "0.4X",
) -> None:
    """
    第十七步（扩展）：多物镜逐级对中 + 每物镜换滤片 + 单张采集。

    目的：
        从低倍到目标物镜逐步放大并对中，每个倍率下根据样品透过率选滤片，
        最后在目标物镜下做单张 Scout 采集。

    流程：
        0. resolution_bin2_um 查 OBJECTIVE_TABLE3 确定 final_objective_name；
        1. 物镜链 = [STEP17_OBJECTIVE_CHAIN_BASE 中倍率低于目标的项] + [最终物镜]；
        2. 对每个 obj：select_objective → step15b → _step17_read_transmission_and_select_filter；
        3. step17_single_capture_by_camera_icon。

    参数：
        resolution_bin2_um   : 目标 Bin2 体素 (µm)，对应 VOXEL_SIZE_UM
        final_objective_name : Table3 未命中时的兜底物镜

    调试目录：
        step17_{物镜}_switched / _centered / _filter
    """
    # 0) 分辨率(Bin2 体素) → Table 3 → 最终测试物镜
    if resolution_bin2_um is not None:
        looked_up = _lookup_objective_from_resolution_bin2(resolution_bin2_um)
        if looked_up is not None:
            final_objective_name = looked_up

    # 1) 组装物镜链：base 中倍率 < 最终物镜的，再接最终物镜（逐级放大到目标为止，不过冲）
    final_rank = STEP17_OBJECTIVE_MAG_RANK.get(final_objective_name, 99)
    chain: list[str] = [
        o for o in STEP17_OBJECTIVE_CHAIN_BASE
        if STEP17_OBJECTIVE_MAG_RANK.get(o, 99) < final_rank
    ]
    chain.append(final_objective_name)
    logger.info(f"[第十七步] 多物镜对中链（最终物镜={final_objective_name}）: {chain}")

    for obj in chain:
        logger.info("=" * 26 + f" [第十七步] 物镜 {obj} " + "=" * 26)
        # 1) 切物镜
        select_objective_in_scan_setup(collector_, obj)
        wait_ui_ready(
            collector_=collector_,
            description=f"第十七步：等待物镜 {obj} 切换后图像更新",
            use_region=False,
            seconds=2.0,
        )
        save_debug_screenshot(collector_, f"step17_{obj}_switched", f"切到物镜 {obj}")

        # 2) CV 质心双击对中（复用 step15b）
        step15b_double_click_sample_center_by_cv(collector_)
        save_debug_screenshot(collector_, f"step17_{obj}_centered", f"物镜 {obj} 对中后")

        # 3) 移到样品读 Transmission → 查表选滤片 → 换片
        _step17_read_transmission_and_select_filter(collector_, obj)
        save_debug_screenshot(collector_, f"step17_{obj}_filter", f"物镜 {obj} 滤片切换后")

    # 全部物镜处理完 → 原 step17：点击中间相机图标做单张采集
    logger.info("[第十七步] 多物镜对中完成，执行单张采集")
    step17_single_capture_by_camera_icon(collector_)

def step18_click_bottom_right_small_arrow(collector_: TrajectoryCollector) -> None:
    """
    第十八步：进入扫描参数配置区。

    目的：
        点击界面右下角小箭头（STEP18_BOTTOM_RIGHT_SMALL_ARROW），展开或跳转到
        3D 扫描参数（投影数、体素、Binning 等）设置面板。
    """
    collector_.execute_action(
        action="click",
        x=STEP18_BOTTOM_RIGHT_SMALL_ARROW[0],
        y=STEP18_BOTTOM_RIGHT_SMALL_ARROW[1],
        step_instruction="第十八步：点击右下角小箭头",
    )
    wait_ui_ready(
        collector_=collector_,
        description="第十八步：等待小箭头点击生效",
        use_region=False,
        seconds=1.0,
    )

def step19_click_and_select_custom(collector_: TrajectoryCollector) -> None:
    """
    第十九步：选择 custom 扫描/投影模式。

    目的：
        点击 STEP19_CLICK_TARGET 展开下拉，再点击 STEP19_CUSTOM_OPTION_POS
        选择「custom」，以便在 step20 中自定义投影数（如 2001）。

    操作流程：
        1. 点击目标控件 → 等待 0.5s；
        2. 点击 custom 选项 → 等待 1s。
    """
    collector_.execute_action(
        action="click",
        x=STEP19_CLICK_TARGET[0],
        y=STEP19_CLICK_TARGET[1],
        step_instruction="第十九步：点击目标控件",
    )
    wait_ui_ready(
        collector_=collector_,
        description="第十九步：等待控件展开",
        use_region=False,
        seconds=0.5,
    )
    collector_.execute_action(
        action="click",
        x=STEP19_CUSTOM_OPTION_POS[0],
        y=STEP19_CUSTOM_OPTION_POS[1],
        step_instruction="第十九步：点击 custom 选项",
    )
    wait_ui_ready(
        collector_=collector_,
        description="第十九步：等待 custom 生效",
        use_region=False,
        seconds=1.0,
    )

def step20_input_projections_2001(
    collector_: TrajectoryCollector,
    projections_value: int | str | None = None,
) -> None:
    """
    第二十步：设置投影数（Projections）。

    目的：
        在 STEP20_PROJECTIONS_INPUT_POS 填入投影张数。默认使用启动时根据目标分辨率
        计算得到的 STEP20_PROJECTIONS_VALUE。

    操作流程：
        点击输入框 → Ctrl+A → 清空 → 逐字符输入 → Enter。
    """
    value_text = str(projections_value if projections_value is not None else STEP20_PROJECTIONS_VALUE)
    logger.info(f"[第二十步] 按目标分辨率设置 Projections={value_text}")
    collector_.execute_action(
        action="click",
        x=STEP20_PROJECTIONS_INPUT_POS[0],
        y=STEP20_PROJECTIONS_INPUT_POS[1],
        step_instruction=f"第二十步：修改投影数为 {value_text}，点击 Projections/投影数输入框",
    )
    time_sleep(0.1)
    collector_.execute_action(
        action="press",
        content='"ctrl" + "a"',
        step_instruction="第二十步：全选",
    )
    time_sleep(0.05)
    collector_.execute_action(
        action="press",
        content='"backspace"',
        step_instruction="第二十步：清空",
    )
    time_sleep(0.05)
    for ch in value_text:
        collector_.execute_action(
            action="press",
            content=f'"{ch}"',
            step_instruction=f"第二十步：输入 {ch}",
        )
        time_sleep(0.05)
    collector_.execute_action(
        action="press",
        content='"enter"',
        step_instruction=f"第二十步：确认投影数 {value_text}",
    )
    wait_ui_ready(
        collector_=collector_,
        description=f"第二十步：等待投影数 {value_text} 生效",
        use_region=False,
        seconds=1.0,
    )

def step21_click_specified_coord(collector_: TrajectoryCollector) -> None:
    """
    第二十一步：扫描参数界面确认点击（占位）。

    目的：
        点击 STEP21_CLICK_POS 处控件，通常为参数页上的确认或下一步按钮
        （需用 get_norm_coord 结合实机界面标定）。
    """
    collector_.execute_action(
        action="click",
        x=STEP21_CLICK_POS[0],
        y=STEP21_CLICK_POS[1],
        step_instruction="第二十一步：点击指定坐标",
    )
    wait_ui_ready(
        collector_=collector_,
        description="第二十一步：等待点击生效",
        use_region=False,
        seconds=1.0,
    )

def step22_click_specified_coord(collector_: TrajectoryCollector) -> None:
    """
    第二十二步：进入可启动扫描的最终界面状态（占位）。

    目的：
        点击 STEP22_CLICK_POS，完成扫描向导最后一步导航，使界面处于
        run_single_powder_scan / Start 可执行的状态。
    """
    collector_.execute_action(
        action="click",
        x=STEP22_CLICK_POS[0],
        y=STEP22_CLICK_POS[1],
        step_instruction="第二十二步：点击指定坐标",
    )
    wait_ui_ready(
        collector_=collector_,
        description="第二十二步：等待点击生效",
        use_region=False,
        seconds=1.0,
    )

# ==================== Scan execution ====================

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
    写入 3D 扫描核心参数（Scan Setup 区域）。

    目的：
        在启动扫描前设置物镜、滤片、体素、kV、功率、曝光、投影数、Binning。

    操作流程：
        1. select_objective_in_scan_setup；
        2. FILTER_RULES_XLSX + 样品框 OCR 波长选滤片 → select_filter_in_scan_setup；
        3. _input_number_at_ratio 依次填入各数值（坐标均为占位，需标定）。

    注意：
        step16/17 已做过的物镜/滤片/曝光以本函数写入值为最终扫描参数。
    """
    screenshot_ = collector_.get_observation()
    collector_.last_screenshot = screenshot_

    select_objective_in_scan_setup(collector_, objective_name)
    filter_rules = _load_filter_rules_from_xlsx(FILTER_RULES_XLSX)
    wavelength_nm = _extract_wavelength_nm_from_sample_box(collector_)
    filter_name = _select_filter_by_wavelength_nm(wavelength_nm, filter_rules)
    select_filter_in_scan_setup(collector_, filter_name)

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
    点击 Start 并等待单次 3D 扫描完成。

    目的：
        在参数就绪后启动扫描，并通过 wait_ui_ready(wait_for_stable=True)
        监测界面变化，判定扫描结束。

    参数：
        scan_name : 轨迹步骤说明中使用的扫描名称
    """
    env_pos = os.getenv("AURAID2_SCAN_START_BUTTON_POS", "").strip()
    if env_pos:
        try:
            parts = [float(part.strip()) for part in re.split(r"[,，\s]+", env_pos) if part.strip()]
            dx, dy = parts[0], parts[1]
        except Exception as exc:
            raise RuntimeError(
                f"AURAID2_SCAN_START_BUTTON_POS 格式错误，应为 'x,y'，当前为 {env_pos!r}"
            ) from exc
    else:
        dx, dy = SCAN_START_BUTTON_POS

    if (dx, dy) == (0.0, 0.0) or not (0.0 < dx < 1.0 and 0.0 < dy < 1.0):
        save_debug_screenshot(
            collector_,
            "scan_start_unset",
            "开始扫描按钮未标定",
            extra_info=(
                f"SCAN_START_BUTTON_POS={SCAN_START_BUTTON_POS}\n"
                "请在最终 Scan/Run 页面用 get_click_coord 标定真正的 Start/Start Scan 按钮，"
                "然后修改 SCAN_START_BUTTON_POS，或设置环境变量 "
                "AURAID2_SCAN_START_BUTTON_POS=\"x,y\"。\n"
                "旧占位 0.90,0.90 可能点到 New Sample/Exit，已禁止继续。"
            ),
        )
        raise RuntimeError(
            "[开始扫描] Start/Start Scan 按钮坐标未标定，已停止。"
            "请设置 SCAN_START_BUTTON_POS 或 AURAID2_SCAN_START_BUTTON_POS。"
        )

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
    单次粉末 3D 扫描入口：写参数 → 点 Start → 等待结束。

    目的：
        封装 set_powder_scan_parameters + start_scan_and_wait，供 main 循环调用。

    参数：
        idx, objective_name, voxel_size_um, tube_voltage_kV, power_W,
        exposure_s, projections, binning — 与 QuickRef 粉末推荐参数一致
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
    start_scan_and_wait(collector_=collector_, scan_name=scan_name    )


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

    # 启动时输入目标分辨率（Bin2 体素 um），按 Table 3 确定初始/最终物镜
    VOXEL_SIZE_UM, OBJECTIVE_NAME = get_target_resolution_bin2_um(default=6.0)
    scan_objective_name = OBJECTIVE_NAME  # 第十五步成功后会按实际选择结果覆盖

    # ========= 典型粉末扫描参数（来自官方 QuickRef 指南的推荐思路） =========
    # - 加粗参考点：
    #   * 步骤 6：Objective=0.4X，Voltage=80kV(薄/低密度) 或 140kV(厚/高密度)，Exposure=1s，Bin=2，Filter=Air，Power=最大允许功率
    #   * 步骤 18：调整曝光时间使 counts > 5000
    #   * 步骤 19：全视场扫描常用 1601（FPX:2401, frames=5），内部断层可用 >2001（FPX:3501）
    #
    # 下方给出一套“中等吸收粉末样品”的默认参数，你可以按样品情况修改：
    TUBE_VOLTAGE_KV = 80.0         # 起始管电压 (kV)，薄/低密度样品优先使用 80 kV
    POWER_W = 7.0                  # 功率 (W)，建议设为当前 kV 下系统允许的最大功率附近
    EXPOSURE_S = 3                 # 曝光时间 (s)，必须为整数秒，最小 1
    PROJECTIONS = estimate_projections_from_resolution_um(VOXEL_SIZE_UM)
    STEP20_PROJECTIONS_VALUE = str(PROJECTIONS)
    logger.info(
        f"[启动] 目标分辨率 {VOXEL_SIZE_UM:g} um → 按比例计算 Projections={PROJECTIONS}"
    )
    BINNING = 2                    # Binning 因子，指南中推荐在粉末扫描中使用 Bin=2

    # 调试模式：True 时保存运行过程截图到 debug_zeiss_run/，便于排查问题
    DEBUG_SAVE_IMAGES = True
    _workflow_run_dir = os.environ.get("AURAID2_WORKFLOW_RUN_DIR", "").strip()
    if _workflow_run_dir:
        DEBUG_OUTPUT_DIR = os.path.join(_workflow_run_dir, "debug_zeiss_run")
    else:
        DEBUG_OUTPUT_DIR = "./debug_zeiss_run"
    # 临时去掉第1步（打开软件）和第2步（设置输出路径）。当前主流程固定从第3步开始。
    SKIP_STEP1_AND_STEP2 = True

    if USE_LOCAL_MODE:
        collector = create_local_collector(
            root_dir=ROOT_DIR,
            application=APPLICATION,
            query=QUERY,
            username=USERNAME,
        )
        logger.info("使用本机模式（无需 desktop_backend）")
    else:
        collector = create_collector(
            root_dir=ROOT_DIR,
            server_path=DESKTOPS[initial_desktop],
            application=APPLICATION,
            query=QUERY,
            username=USERNAME,
        )

    install_qwen_gui_control_on_collector(collector)

    logger.info("=" * 50)
    logger.info("Start Acquisition: ZEISS Xradia Versa on powder sample")
    logger.info(
        f"目标分辨率 Bin2 体素={VOXEL_SIZE_UM:g} um，Table3 物镜={OBJECTIVE_NAME}"
    )
    if DEBUG_SAVE_IMAGES:
        logger.info(f"调试模式已开启，过程截图将保存至: {DEBUG_OUTPUT_DIR}")
    logger.info("=" * 50 + "\n")

    try:
        screenshot = collector.get_observation()
        collector.last_screenshot = screenshot
        save_debug_screenshot(collector, "init", "启动后首帧", extra_info=f"分辨率: {screenshot.width}x{screenshot.height}")
        # Keep the runtime ROI aligned with the same ZEISS VLC viewport used by
        # the standalone locator test script.
        SEM_IMAGE_REGION = ZEISS_VLC_IMAGE_REGION
        SELECTED_ROI_REGION = ZEISS_VLC_IMAGE_REGION

        logger.info("[临时去掉] 打开软件步骤；保留运行前确认")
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

        prompt_user_sample_morphology(collector)

        for i in range(scan_count):
            # ── 每次扫描：临时从 step3 开始执行（输出路径与扫描命名设置已去掉） ──
            logger.info("[临时去掉] 输出路径与扫描命名设置，直接从第三步开始")

            # 第三步：「+」→「前进」，进入样品准备页
            save_debug_screenshot(collector, "step3_before", "点击加号前")
            step3_plus_and_next(collector_=collector)
            save_debug_screenshot(collector, "step3_after", "点击加号前进后")

            # 第四步：放大 4 次 + Z 微调 + Y 轴十字线对中
            save_debug_screenshot(collector, "step4_before", "放大前")
            step4_zoom_in_four_times(collector_=collector)
            save_debug_screenshot(collector, "step4_after", "放大后")

            # 第五步：0° Sample Z 左右对中（红色竖线）
            save_debug_screenshot(collector, "step5_before", "对齐前")
            step5_align_sample_to_red_line(
                collector_=collector,
                max_iterations=None,
                tolerance_px=STEP457_ALIGN_TOLERANCE_PX,
                save_debug_dir=os.path.join(CURR_DIR, "output", "step5_align_debug"),
            )
            save_debug_screenshot(collector, "step5_after", "对齐后")

            # 第六步：-90° 旋转 + CV 点击右侧顶部样品
            save_debug_screenshot(collector, "step6_before", "旋转前")
            step6_rotate_view_90(collector_=collector, click_top_sample=True)
            save_debug_screenshot(collector, "step6_after", "旋转后")

            # 第七步：-90° Sample X 左右对中
            save_debug_screenshot(collector, "step7_before", "旋转后对齐前")
            step7_align_sample_after_rotate(
                collector_=collector,
                max_iterations=None,
                tolerance_px=STEP457_ALIGN_TOLERANCE_PX,
                save_debug_dir=os.path.join(CURR_DIR, "output", "step7_align_debug"),
            )
            save_debug_screenshot(collector, "step7_after", "旋转后对齐完成")

            # 第七步 b：0°/-90° 双视角对中复验
            save_debug_screenshot(collector, "step7b_before", "对中验证前")
            step7b_verify_center_at_0_and_90(
                collector_=collector,
                max_iterations=None,
                tolerance_px=STEP457_ALIGN_TOLERANCE_PX,
            )
            save_debug_screenshot(collector, "step7b_after", "对中验证完成")

            # 第八步：经验参数 80/10 + 四轮询绿点
            save_debug_screenshot(collector, "step8_before", "经验参数前")
            step8_set_experience_params(collector_=collector)
            save_debug_screenshot(collector, "step8_after", "经验参数后")

            # 第九步：Single Image 图标点击 + STEP9 ROI 稳定等待
            save_debug_screenshot(collector, "step9_before", "第九步执行前")
            step9_click_then_double_click_sample_center(collector_=collector)
            save_debug_screenshot(collector, "step9_after", "第九步执行后")

            # 第十步：0°/-90° 双视角对中 → Source -30 → OCR → 右移到 -20mm
            save_debug_screenshot(collector, "step10_before", "双视角对中前")
            step10_input_90_and_center_sample(collector_=collector)
            save_debug_screenshot(collector, "step10_after", "双视角对中后")

            logger.info("[主流程] 跳过第十一/十二步，直接进入第13-15步倍镜循环")
            save_debug_screenshot(collector, "step12_skipped", "进入倍镜循环")

            # 第十三到十五步：每切换倍镜 → step14 → 对中 → step15 边界检查
            save_debug_screenshot(collector, "step13_to_15_before", "倍镜循环调节前")
            scan_objective_name = step13_to_step15_objective_adjustment_loop(
                collector_=collector,
                resolution_bin2_um=VOXEL_SIZE_UM,
                final_objective_name=OBJECTIVE_NAME,
                min_clarity=150.0,
                max_left_clicks=15,
            )
            save_debug_screenshot(collector, "step13_to_15_after", "倍镜循环调节后")
            time_sleep(5)

            # 对中完成后：第十六步选滤片 / Stop / Ref / 曝光校准
            save_debug_screenshot(collector, "step16_before", "第十六步（滤片/Ref）前")
            EXPOSURE_S = step16_select_objective_filter_and_ref(
                collector_=collector,
                objective_name=scan_objective_name,
                current_exposure_s=EXPOSURE_S,
            )
            save_debug_screenshot(collector, "step16_after", "第十六步（扩展）后")

            # 第十七步：单张采集已在第十六步“滤片 Apply 后、曝光修改前”完成，避免重复拍照。
            save_debug_screenshot(collector, "step17_skipped", "第十七步单张采集已在第十六步完成")

            # 第十八步：右下角小箭头 → 扫描参数区
            save_debug_screenshot(collector, "step18_before", "点击右下角小箭头前")
            step18_click_bottom_right_small_arrow(collector_=collector)
            save_debug_screenshot(collector, "step18_after", "点击右下角小箭头后")

            # 第十九步：选择 custom 模式
            save_debug_screenshot(collector, "step19_before", "点击目标并选择custom前")
            step19_click_and_select_custom(collector_=collector)
            save_debug_screenshot(collector, "step19_after", "点击目标并选择custom后")

            # 第二十步：按目标分辨率设置投影数
            save_debug_screenshot(collector, "step20_before", f"输入投影数 {PROJECTIONS} 前")
            step20_input_projections_2001(collector_=collector, projections_value=PROJECTIONS)
            save_debug_screenshot(collector, "step20_after", f"输入投影数 {PROJECTIONS} 后")

            # 第二十一步：扫描向导确认点击（STEP21_CLICK_POS）
            save_debug_screenshot(collector, "step21_before", "点击指定坐标前")
            step21_click_specified_coord(collector_=collector)
            save_debug_screenshot(collector, "step21_after", "点击指定坐标后")

            # 第二十二步：进入可 Start 扫描的最终状态（STEP22_CLICK_POS）
            save_debug_screenshot(collector, "step22_before", "点击指定坐标前")
            step22_click_specified_coord(collector_=collector)
            save_debug_screenshot(collector, "step22_after", "点击指定坐标后")

            # 启动 3D 扫描：写入参数并等待完成
            save_debug_screenshot(collector, "scan_before", "开始扫描前")
            run_single_powder_scan(
                collector_=collector,
                idx=i,
                objective_name=scan_objective_name,
                voxel_size_um=VOXEL_SIZE_UM,
                tube_voltage_kV=TUBE_VOLTAGE_KV,
                power_W=POWER_W,
                exposure_s=EXPOSURE_S,
                projections=PROJECTIONS,
                binning=BINNING,
            )

    except KeyboardInterrupt as e:
        logger.info(f"\nScript terminated by ESC key: {e}")
        save_interrupt_snapshot(collector, f"KeyboardInterrupt: {e}")
    except Exception as e:
        logger.info(f"❌ ZEISS 脚本运行过程中出错: {e}")
        save_interrupt_snapshot(collector, f"Exception: {e}")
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
