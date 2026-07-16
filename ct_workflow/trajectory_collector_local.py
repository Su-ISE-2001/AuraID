"""
本地轨迹采集器 - 直接在本机执行操作，无需启动 desktop_backend 服务。
"""

import time
import pyautogui
import pyperclip
from PIL import Image

try:
    import mss
except ImportError:
    mss = None

from trajectory_collector import TrajectoryCollector, check_stop_flag
from constants import POSITION_ACTIONS, CONTENT_ACTIONS
from cv_utils.general_utils import parse_json_string


def _get_screenshot() -> Image.Image:
    """使用 mss 或 pyautogui 获取本机截图"""
    if mss:
        with mss.mss() as sct:
            monitor = sct.monitors[1]  # 主显示器
            sct_img = sct.grab(monitor)
            return Image.frombytes("RGB", sct_img.size, sct_img.bgra, "raw", "BGRX")
    return pyautogui.screenshot()


def _get_screen_offset() -> tuple[int, int]:
    """获取主显示器相对屏幕的偏移 (left, top)，用于将归一化坐标转为屏幕坐标"""
    if mss:
        with mss.mss() as sct:
            m1 = sct.monitors[1]
            return m1.get("left", 0), m1.get("top", 0)
    return 0, 0


def _execute_action_local(
    action_details: dict, width: int, height: int, offset_left: int = 0, offset_top: int = 0
) -> None:
    """在本机直接执行动作，offset 为主显示器相对屏幕的偏移"""
    name = action_details.get("name", "")
    params = action_details.get("parameters", {})

    def to_screen(x_key: str, y_key: str = None):
        if y_key:
            x = params.get(x_key)
            y = params.get(y_key)
            if x is not None and y is not None:
                if isinstance(x, float) and 0 <= x <= 1:
                    px = int(x * width) + offset_left
                    py = int(y * height) + offset_top
                    return px, py
                return int(x) + offset_left, int(y) + offset_top
            return None, None
        v = params.get(x_key)
        if v is not None and isinstance(v, float) and 0 <= v <= 1:
            return int(v * (width if x_key in ("x", "start_x", "end_x") else height))
        return int(v) if v is not None else None

    if name == "click":
        x, y = to_screen("x", "y")
        if x is not None and y is not None:
            clicks = params.get("clicks", 1)
            button = params.get("button", "left")
            pyautogui.moveTo(x, y, duration=0.2)
            time.sleep(0.15)
            pyautogui.click(x=x, y=y, button=button, clicks=clicks)
    elif name == "doubleClick":
        x, y = to_screen("x", "y")
        if x is not None and y is not None:
            pyautogui.moveTo(x, y, duration=0.1)
            time.sleep(0.05)
            pyautogui.doubleClick(x=x, y=y)
        else:
            pyautogui.doubleClick()
    elif name == "rightClick":
        x, y = to_screen("x", "y")
        if x is not None and y is not None:
            pyautogui.moveTo(x, y, duration=0.1)
            time.sleep(0.05)
            pyautogui.rightClick(x=x, y=y)
        else:
            pyautogui.rightClick()
    elif name == "moveTo":
        x, y = to_screen("x", "y")
        if x is not None and y is not None:
            pyautogui.moveTo(x, y)
    elif name == "dragTo":
        sx, sy = to_screen("start_x", "start_y")
        ex, ey = to_screen("end_x", "end_y")
        if ex is not None and ey is not None:
            if sx is not None and sy is not None:
                pyautogui.moveTo(sx, sy)
                time.sleep(0.2)
            pyautogui.dragTo(ex, ey, duration=params.get("duration", 1.0), button=params.get("button", "left"))
    elif name == "scroll":
        x, y = to_screen("x", "y")
        clicks = params.get("clicks", 1)
        if x is not None and y is not None:
            pyautogui.scroll(clicks, x=x, y=y)
        else:
            pyautogui.scroll(clicks)
    elif name == "press":
        key = params.get("key")
        if key is not None:
            key_str = str(key).strip('"\'')
            if " + " in key_str or isinstance(key, list):
                parts = key_str.split(" + ") if isinstance(key, str) else [str(k).strip('"\'') for k in key]
                pyautogui.hotkey(*[p.strip() for p in parts if p.strip()])
            else:
                pyautogui.press(key_str, presses=params.get("presses", 1))
    elif name == "hotkey":
        args = params.get("args", [])
        if isinstance(args, str):
            args = [args]
        pyautogui.hotkey(*[str(a).strip('"') for a in args])
    elif name == "write":
        msg = params.get("message", "")
        if msg:
            pyperclip.copy(msg)
            time.sleep(0.1)
            pyautogui.hotkey("ctrl", "v")
    else:
        raise ValueError(f"未知动作: {name}")


class LocalTrajectoryCollector(TrajectoryCollector):
    """本地轨迹采集器：直接在本机执行操作，无需 desktop_backend 服务"""

    def __init__(self, root_dir, server_path=None, application="chrome", query="", username="auto"):
        # server_path 在本地模式下可忽略，传 "local" 占位
        super().__init__(root_dir, server_path or "local", application, query, username)

    def _get_server_info(self):
        return {"url": "local", "ip": "127.0.0.1", "port": 0, "port_effective": 0}

    def get_observation(self):
        """从本机获取截图"""
        try:
            return _get_screenshot()
        except Exception as e:
            raise Exception(f"本机截图失败: {str(e)}")

    def step(self, action_dict, timeout=15):
        """在本机直接执行操作，不发送 HTTP 请求"""
        check_stop_flag()
        action_details = action_dict
        name = action_details.get("name", "")
        if name == "terminate":
            return None
        screenshot = self.get_observation()
        self.last_screenshot = screenshot
        width, height = screenshot.size
        ox, oy = _get_screen_offset()
        _execute_action_local(action_details, width, height, ox, oy)
        time.sleep(0.1)
        return None


def create_local_collector(root_dir, application="chrome", query="", username="auto"):
    """创建本地轨迹采集器（无需启动 desktop_backend）"""
    return LocalTrajectoryCollector(
        root_dir=root_dir,
        server_path="local",
        application=application,
        query=query,
        username=username,
    )
