#!/usr/bin/env python3
"""
点击屏幕获取归一化坐标 (0~1)，用于标定 ZEISSpowder_step17czy.py 中的 UI 常量。

用法:
  python tools/get_click_coord.py
  python tools/get_click_coord.py --guide step_size

操作:
  - 左键点击: 输出归一化坐标，并复制到剪贴板（若安装了 pyperclip）
  - 右键点击: 输出矩形区域 (left, top, right, bottom)，用于 OCR 区域标定
  - Esc: 退出

标定 step size 前请:
  1. 打开 ZEISS Scout-and-Scan
  2. 切换到 Motion Controller 标签页
  3. 确保 Sample Y / Z / X、Source、Detector 各行可见
"""

from __future__ import annotations

import argparse
import sys
import time

try:
    import pyautogui
except ImportError:
    print("请先安装: pip install pyautogui")
    sys.exit(1)

try:
    import pyperclip
except ImportError:
    pyperclip = None

try:
    from pynput import keyboard, mouse
except ImportError:
    print("请先安装: pip install pynput")
    sys.exit(1)

try:
    import mss
except ImportError:
    mss = None


STEP_SIZE_GUIDE: list[tuple[str, str]] = [
    ("STEP4_SAMPLE_Y_STEP_SIZE", "第四步 Sample Y 行 — step size 数字输入框中心"),
    ("STEP5_SAMPLE_Z_STEP_SIZE", "第五步 Sample Z 行 — step size 数字输入框中心"),
    ("STEP7_SAMPLE_X_STEP_SIZE", "第七步 Sample X 行 — step size 数字输入框中心"),
    ("STEP10_STEP_SIZE_INPUT", "第十步 Source 行 — step size 数字输入框中心"),
    ("STEP14_DETECTOR_STEP_SIZE", "第十四步 Detector 行 — step size 数字输入框中心"),
]


def get_monitor_size() -> tuple[int, int, int, int]:
    """返回 (width, height, offset_left, offset_top)。"""
    if mss:
        with mss.mss() as sct:
            mon = sct.monitors[1]
            return (
                mon["width"],
                mon["height"],
                mon.get("left", 0),
                mon.get("top", 0),
            )
    size = pyautogui.size()
    return size.width, size.height, 0, 0


def to_normalized(x: int, y: int, width: int, height: int, ox: int, oy: int) -> tuple[float, float]:
    nx = (x - ox) / width
    ny = (y - oy) / height
    return round(nx, 6), round(ny, 6)


def format_point(name: str, nx: float, ny: float) -> str:
    return f'{name}: tuple[float, float] = ({nx}, {ny})'


def copy_text(text: str) -> None:
    if pyperclip is None:
        return
    try:
        pyperclip.copy(text)
    except Exception:
        pass


def run_guide(guide_name: str) -> None:
    if guide_name != "step_size":
        print(f"未知 guide: {guide_name}，可选: step_size")
        sys.exit(1)

    width, height, ox, oy = get_monitor_size()
    print("=" * 60)
    print("Step Size 标定向导")
    print("=" * 60)
    print(f"主显示器: {width}x{height}, offset=({ox},{oy})")
    print()
    print("界面位置说明（Motion Controller 页，从上往下看）:")
    print("  每行格式: [轴名称] [当前值] [step size 小框] [◀ ▶ 左/右按钮]")
    print("  请点击 step size 数字框的正中心，不要点箭头按钮。")
    print()
    for idx, (const, desc) in enumerate(STEP_SIZE_GUIDE, start=1):
        print(f"--- [{idx}/{len(STEP_SIZE_GUIDE)}] {const} ---")
        print(f"  {desc}")
        input("  对准目标后按 Enter，然后用鼠标左键点击 step size 输入框...")
        print("  等待点击（Esc 取消）...")
        clicked = wait_single_click(width, height, ox, oy)
        if clicked is None:
            print("已取消。")
            sys.exit(0)
        nx, ny = clicked
        line = format_point(const, nx, ny)
        print(f"  >> {line}")
        copy_text(f"({nx}, {ny})")
        if pyperclip:
            print("  （坐标已复制到剪贴板）")
        print()
    print("全部完成。请将上述坐标粘贴到 ZEISSpowder_step17czy.py 对应常量。")


def wait_single_click(
    width: int, height: int, ox: int, oy: int
) -> tuple[float, float] | None:
    result: dict[str, tuple[float, float] | None] = {"value": None}
    stop = {"flag": False}

    def on_click(x, y, button, pressed):
        if not pressed or stop["flag"]:
            return
        if button == mouse.Button.left:
            result["value"] = to_normalized(x, y, width, height, ox, oy)
            stop["flag"] = True
            return False

    def on_key(key):
        if key == keyboard.Key.esc:
            stop["flag"] = True
            return False

    listener = mouse.Listener(on_click=on_click)
    key_listener = keyboard.Listener(on_press=on_key)
    listener.start()
    key_listener.start()
    while not stop["flag"]:
        time.sleep(0.05)
    listener.stop()
    key_listener.stop()
    return result["value"]


def run_free_mode() -> None:
    width, height, ox, oy = get_monitor_size()
    print("=" * 60)
    print("自由标定模式")
    print("=" * 60)
    print(f"主显示器: {width}x{height}, offset=({ox},{oy})")
    print("左键: 输出 (x, y) 归一化坐标")
    print("右键: 记录矩形角点（点两次得到 left,top,right,bottom）")
    print("Esc: 退出")
    print()

    rect_start: tuple[float, float] | None = None
    stop = {"flag": False}

    def on_click(x, y, button, pressed):
        nonlocal rect_start
        if not pressed or stop["flag"]:
            return
        nx, ny = to_normalized(x, y, width, height, ox, oy)
        if button == mouse.Button.left:
            line = f"({nx}, {ny})"
            print(f"[左键] {line}  |  py: STEP_XXX: tuple[float, float] = {line}")
            copy_text(line)
            if pyperclip:
                print("       已复制到剪贴板")
        elif button == mouse.Button.right:
            if rect_start is None:
                rect_start = (nx, ny)
                print(f"[右键 1/2] 左上角 {rect_start}")
            else:
                x1, y1 = rect_start
                x2, y2 = nx, ny
                left, right = sorted([x1, x2])
                top, bottom = sorted([y1, y2])
                region = (round(left, 6), round(top, 6), round(right, 6), round(bottom, 6))
                print(f"[右键 2/2] OCR 区域: {region}")
                copy_text(str(region))
                rect_start = None

    def on_key(key):
        if key == keyboard.Key.esc:
            stop["flag"] = True
            return False

    with mouse.Listener(on_click=on_click) as ml, keyboard.Listener(on_press=on_key) as kl:
        while not stop["flag"]:
            time.sleep(0.05)


def main() -> None:
    parser = argparse.ArgumentParser(description="点击屏幕获取归一化坐标")
    parser.add_argument(
        "--guide",
        choices=["step_size"],
        help="分步向导，逐步标定所有 step size 输入框",
    )
    args = parser.parse_args()
    if args.guide:
        run_guide(args.guide)
    else:
        run_free_mode()


if __name__ == "__main__":
    main()
