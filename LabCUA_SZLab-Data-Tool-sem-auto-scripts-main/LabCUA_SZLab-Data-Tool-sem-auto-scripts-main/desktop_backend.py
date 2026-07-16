import time
import pyperclip
import logging
import pynput.mouse as pynput_mouse
import pynput.keyboard as pynput_keyboard
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Dict, Any, Callable
from functools import wraps
from io import BytesIO
import inspect
import enum
import fire
import platform
import base64
from PIL import Image
from logging.handlers import RotatingFileHandler
import socket, os
import argparse
import mss  # 新增: 用于多屏幕处理
with mss.mss() as sct:
    g_monitor_bboxes = sct.monitors
import pyautogui
import numpy as np # 新增: 用于图像转换

# Create logs directory if it doesn't exist
os.makedirs('logs', exist_ok=True)

# Configure logging
log_format = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')

# File handler with rotation
file_handler = RotatingFileHandler(
    'logs/desktop_api.log',
    maxBytes=10*1024*1024,  # 10MB
    backupCount=5
)
file_handler.setFormatter(log_format)

# Console handler
console_handler = logging.StreamHandler()
console_handler.setFormatter(log_format)

# Setup root logger
logger = logging.getLogger()
logger.setLevel(logging.INFO)
logger.addHandler(file_handler)
logger.addHandler(console_handler)

class Platform(enum.Enum):
    Windows = 1
    MacOS = 2
    Linux = 3

class Action(BaseModel):
    name: str
    parameters: Dict[str, Any]

class ActionRegistry:
    def __init__(self):
        self._handlers = {}

    def register(self, name: str):
        def decorator(f: Callable):
            sig = inspect.signature(f)
            params = []
            for param_name, param_value in sig.parameters.items():
                if param_name != "self" and param_name != "params":
                    param_type = (
                        param_value.annotation.__name__
                        if type(param_value.annotation) is type
                        else str(param_value.annotation)
                    )
                    params.append(
                        {
                            "name": param_name,
                            "type": (
                                param_type
                                if param_value.annotation != inspect.Parameter.empty
                                else "Any"
                            ),
                            "default": (
                                param_value.default
                                if param_value.default != inspect.Parameter.empty
                                else None
                            ),
                            "required": param_value.default == inspect.Parameter.empty
                            and param_value.annotation != inspect.Parameter.empty,
                        }
                    )

            self._handlers[name] = {
                "handler": f,
                "params": params,
                "doc": inspect.getdoc(f) or "",
            }

            @wraps(f)
            def wrapper(*args, **kwargs):
                return f(*args, **kwargs)

            return wrapper

        return decorator

    def get_handler(self, name: str) -> Callable:
        handler_info = self._handlers.get(name)
        if not handler_info:
            raise ValueError(f"No handler registered for action: {name}")
        return handler_info["handler"]

    def get_action_info(self, name: str) -> Dict[str, Any]:
        return self._handlers.get(name, {})

    def list_actions(self) -> Dict[str, Any]:
        return {
            name: {"parameters": info["params"], "description": info["doc"]}
            for name, info in self._handlers.items()
        }

action_registry = ActionRegistry()

class Base:
    def __init__(
        self, 
        platform: str, 
        require_a11y_tree: bool = False, 
        with_som: bool = False, 
        coord_norm: bool = True,
        monitor_index: int = 0  # 新增: 屏幕索引
    ):
        self.platform = platform
        self.require_a11y_tree = require_a11y_tree
        self.with_som = with_som
        self.coord_norm = coord_norm
        self.monitor_index = monitor_index

        # Initialize pyautogui settings
        pyautogui.FAILSAFE = True
        pyautogui.PAUSE = 0.1

        # Initialize controllers
        self.pynput_mouse = pynput_mouse.Controller()
        self.pynput_keyboard = pynput_keyboard.Controller()
        
        # 初始化屏幕信息
        self._init_screen_geometry()

    def _init_screen_geometry(self):
        """初始化特定屏幕的几何信息"""
        with mss.mss() as sct:
            # sct.monitors[0] 是所有屏幕的组合
            # sct.monitors[1] 是第一个屏幕，以此类推
            target_index = self.monitor_index + 1
            if target_index >= len(sct.monitors):
                logger.warning(f"Monitor index {self.monitor_index} out of range, using primary (0).")
                target_index = 1
            
            self.monitor_bbox = g_monitor_bboxes[target_index]
            self.offset_left = sct.monitors[target_index]["left"]
            self.offset_top = sct.monitors[target_index]["top"]
            self.monitor_width = sct.monitors[target_index]["width"]
            self.monitor_height = sct.monitors[target_index]["height"]
            
            logger.info(f"Initialized Monitor {self.monitor_index}: {self.monitor_bbox} sct.monitors:{sct.monitors}")

    def _to_global(self, x: int | None, y: int | None) -> tuple[int | None, int | None]:
        """将相对于当前屏幕的坐标转换为系统的绝对坐标"""
        gx, gy = x, y
        if x is not None:
            gx = x + self.offset_left
        if y is not None:
            gy = y + self.offset_top
        return gx, gy

    def get_screenshot(self) -> Image.Image:
        """只截取当前绑定的屏幕"""
        with mss.mss() as sct:
            sct_img = sct.grab(self.monitor_bbox)
            # Convert to PIL Image
            img = Image.frombytes("RGB", sct_img.size, sct_img.bgra, "raw", "BGRX")
            return img

    def get_screenshot_size(self) -> tuple[int, int]:
        """返回当前屏幕的大小"""
        return (self.monitor_width, self.monitor_height)
    
    def normalize_coordinates(self, coord: tuple[int | float, int | float]) -> tuple[int, int]:
        """Normalize coordinates based on the screenshot size."""
        assert isinstance(coord, tuple) and len(coord) == 2, "Coordinates must be a tuple of (x, y)"
        if isinstance(coord[0], int) and isinstance(coord[1], int):
            return coord  # Already in pixel coordinates
        
        # Assuming coord is in normalized form (0 to 1)
        if 0 <= coord[0] <= 1 and 0 <= coord[1] <= 1: 
            size = self.get_screenshot_size()
            x, y = int(coord[0] * size[0]), int(coord[1] * size[1])
            return x, y
        
        return int(coord[0]), int(coord[1])

    def get_observation(self, require_a11y_tree=None, with_som=False):
        require_a11y_tree = (
            require_a11y_tree
            if require_a11y_tree is not None
            else self.require_a11y_tree
        )
        with_som = with_som if with_som is not None else self.with_som
        return {
            "screenshot": self.get_screenshot(),
        }
    
    def get_mouse_position(self) -> tuple[int, int]:
        """返回相对于当前屏幕左上角的鼠标位置"""
        abs_x, abs_y = pyautogui.position()
        rel_x = abs_x - self.offset_left
        rel_y = abs_y - self.offset_top
        return rel_x, rel_y

    def execute_action(self, action: Action):
        logging.info(
            f"Executing action: {action.name} with parameters: {action.parameters}"
        )
        try:
            # 注意：这里的 normalize 已经在 endpoint 层做了一部分 (int * width)，
            # 但如果直接调用 execute_action，这里确保安全
            if self.coord_norm and "x" in action.parameters and "y" in action.parameters:
                # check types
                if isinstance(action.parameters["x"], float) or isinstance(action.parameters["y"], float):
                     action.parameters["x"], action.parameters["y"] = self.normalize_coordinates(
                        (action.parameters["x"], action.parameters["y"])
                    )
                
            handler = action_registry.get_handler(action.name)
            result = handler(self, **action.parameters)
            logging.info(f"Action result: {action.name}")
            time.sleep(0.8)
            return result
        except ValueError as e:
            import traceback
            traceback.print_exc()
            raise HTTPException(status_code=400, detail=str(e))
        except Exception as e:
            import traceback
            traceback.print_exc()
            raise HTTPException(status_code=500, detail=str(e))

    @action_registry.register("click")
    def handle_click(
        self,
        x: int | None = None,
        y: int | None = None,
        button: str = "left",
        clicks: int = 1,
    ) -> Dict[str, str]:
        gx, gy = self._to_global(x, y)
        if gx is not None and gy is not None:
            pyautogui.click(x=gx, y=gy, button=button, clicks=clicks)
        else:
            pyautogui.click(button=button, clicks=clicks)

        return {"status": "success", "message": f"Clicked at ({x} -> global {gx}, {y} -> global {gy})"}

    @action_registry.register("doubleClick")
    def handle_doubleClick(
        self, x: int | None = None, y: int | None = None, button: str = "left"
    ) -> Dict[str, str]:
        gx, gy = self._to_global(x, y)
        if gx is not None and gy is not None:
            pyautogui.doubleClick(x=gx, y=gy, button=button)
        else:
            pyautogui.doubleClick(button=button)

        return {"status": "success", "message": f"Double clicked at ({x}, {y})"}

    @action_registry.register("rightClick")
    def handle_rightClick(
        self, x: int | None = None, y: int | None = None
    ) -> Dict[str, str]:
        gx, gy = self._to_global(x, y)
        if gx is not None and gy is not None:
            pyautogui.rightClick(x=gx, y=gy)
        else:
            pyautogui.rightClick()

        return {"status": "success", "message": f"Right clicked at ({x}, {y})"}

    @action_registry.register("moveTo")
    def handle_moveTo(
        self,
        x: int | None = None,
        y: int | None = None,
    ) -> Dict[str, str]:
        gx, gy = self._to_global(x, y)
        pyautogui.moveTo(gx, gy)
        return {
            "status": "success",
            "message": f"Moved to ({x}, {y})",
        }

    @action_registry.register("dragTo")
    def handle_dragTo(
        self, 
        start_x: int | None = None, 
        start_y: int | None = None,
        end_x: int | None = None, 
        end_y: int | None = None,
        button: str = "left",
        duration: float = 1.0
    ) -> Dict[str, str]:
        if end_x is None or end_y is None:
            raise ValueError("拖拽操作必须提供结束坐标 (end_x, end_y)")
        
        # 转换坐标为全局
        g_start_x, g_start_y = self._to_global(start_x, start_y)
        g_end_x, g_end_y = self._to_global(end_x, end_y)

        logging.info(f"Drag: Local({start_x},{start_y})->({end_x},{end_y}) | Global({g_start_x},{g_start_y})->({g_end_x},{g_end_y})")
        
        if g_start_x is not None and g_start_y is not None:
            pyautogui.moveTo(g_start_x, g_start_y)
            time.sleep(0.2)
            pyautogui.dragTo(g_end_x, g_end_y, duration=duration, button=button)
        else:
            # 如果没有start，从当前鼠标位置开始拖
            pyautogui.dragTo(g_end_x, g_end_y, duration=duration, button=button)
        
        return {
            "status": "success",
            "message": f"Dragged",
        }

    @action_registry.register("scroll")
    def handle_scroll(
        self, x: int | None = None, y: int | None = None, clicks: int = 1
    ) -> Dict[str, str]:
        gx, gy = self._to_global(x, y)
        pyautogui.scroll(clicks, x=gx, y=gy)
        return {
            "status": "success",
            "message": f"Scrolled {clicks} clicks at ({x}, {y})",
        }

    @action_registry.register("press")
    def handle_press(self, key: str, presses: int = 1) -> Dict[str, str]:
        pyautogui.press(key, presses=presses)
        return {"status": "success", "message": f"Pressed key: {key} {presses} times"}

    @action_registry.register("hotkey")
    def handle_hotkey(self, args: str | list[str]) -> Dict[str, str]:
        if isinstance(args, str):
            args = [args]
        pyautogui.hotkey(*args)
        return {"status": "success", "message": f"Pressed hotkey: {'+'.join(args)}"}

    @action_registry.register("keyDown")
    def handle_keyDown(self, key: str) -> Dict[str, str]:
        pyautogui.keyDown(key)
        return {"status": "success", "message": f"Key down: {key}"}

    @action_registry.register("keyUp")
    def handle_keyUp(self, key: str) -> Dict[str, str]:
        pyautogui.keyUp(key)
        return {"status": "success", "message": f"Key up: {key}"}

    @action_registry.register("write")
    def handle_write(self, message: str, on_terminal=False) -> Dict[str, str]:
        pyperclip.copy(message) 
        time.sleep(1)
        if on_terminal:
            pyautogui.hotkey("ctrl", "shift", "v")
        else:
            pyautogui.hotkey("ctrl", "v")
        return {"status": "success", "message": f"Typed: {message}"}

class MacOS(Base):
    def __init__(self, require_a11y_tree: bool = False, with_som: bool = False, coord_norm: bool = True, monitor_index: int = 0):
        super().__init__(Platform.MacOS, require_a11y_tree, with_som, coord_norm, monitor_index)

    def handle_click(
        self,
        x: int | None = None,
        y: int | None = None,
        button: str = "left",
        clicks: int = 1,
    ) -> Dict[str, str]:
        if button == "left":
            btn = pynput_mouse.Button.left
        elif button == "right":
            btn = pynput_mouse.Button.right
        elif button == "middle":
            btn = pynput_mouse.Button.middle
        else:
            raise ValueError(f"Unsupported button: {button}")

        gx, gy = self._to_global(x, y)

        if gx is not None and gy is not None:
            self.pynput_mouse.position = (gx, gy)
            self.pynput_mouse.click(btn, clicks)
        else:
            self.pynput_mouse.click(btn, clicks)

        return {"status": "success", "message": f"Clicked at ({x}, {y})"}

    def handle_doubleClick(
        self, x: int | None = None, y: int | None = None, button: str = "left"
    ) -> Dict[str, str]:
        return self.handle_click(x=x, y=y, button=button, clicks=2)

    def handle_rightClick(
        self, x: int | None = None, y: int | None = None
    ) -> Dict[str, str]:
        return self.handle_click(x=x, y=y, button="right", clicks=1)
    
    # 注意：dragTo 在 MacOS 类中未覆盖，会继承 Base 的实现 (使用 pyautogui)
    # Base 的实现已经加上了 global 转换，所以这里是安全的

    def handle_scroll(
        self, x: int | None = None, y: int | None = None, clicks: int = 1
    ) -> Dict[str, str]:
        # Mac scroll usually doesn't need mouse move, but if we want to be safe:
        gx, gy = self._to_global(x, y)
        if gx is not None and gy is not None:
            self.pynput_mouse.position = (gx, gy)
        self.pynput_mouse.scroll(0, clicks)
        return {
            "status": "success",
            "message": f"Scrolled {clicks} clicks",
        }
    
    # 键盘相关的无需坐标转换，直接继承或保持原样即可
    def key_mapping(self, key: str) -> str:
        for k in pynput_keyboard.Key:
            new_k = str(k).split(".")[1].lower()
            if new_k == key.lower():
                return getattr(pynput_keyboard.Key, str(k).split(".")[1])
        return key

    def handle_press(self, key: str, presses: int = 1) -> Dict[str, str]:
        key = self.key_mapping(key)
        for _ in range(presses):
            self.pynput_keyboard.press(key)
            self.pynput_keyboard.release(key)
        return {"status": "success", "message": f"Pressed key: {key} {presses} times"}

    def handle_hotkey(self, args: str | list[str]) -> Dict[str, str]:
        if isinstance(args, str):
            args = [args]
        args = [self.key_mapping(arg) for arg in args]
        with self.pynput_keyboard.pressed(*args):
            pass
        return {"status": "success", "message": f"Pressed hotkey: {args}"}

    def handle_write(self, message: str) -> Dict[str, str]:
        pyperclip.copy(message)
        time.sleep(1)
        with self.pynput_keyboard.pressed(pynput_keyboard.Key.cmd, "v"):
            pass
        return {"status": "success", "message": f"Typed: {message}"}

class Windows(Base):
    def __init__(self, require_a11y_tree: bool = False, with_som: bool = False, coord_norm: bool = True, monitor_index: int = 0):
        super().__init__(Platform.Windows, require_a11y_tree, with_som, coord_norm, monitor_index)

class Linux(Base):
    def __init__(self, require_a11y_tree: bool = False, with_som: bool = False, coord_norm: bool = True, monitor_index: int = 0):
        super().__init__(Platform.Linux, require_a11y_tree, with_som, coord_norm, monitor_index)

def get_local_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        local_ip = s.getsockname()[0]
        s.close()
        return local_ip
    except Exception as e:
        return "127.0.0.1"

# Create FastAPI app and register the service
app = FastAPI()
service = None

@app.post("/execute_action")
async def execute_action(action: Action):
    # 处理逻辑：
    # 1. 前端传来的 action.parameters['x'] 如果是 0.5 (归一化)
    # 2. 这里根据 'service.get_screenshot_size()' (即当前 Monitor 的宽高) 转换为本地像素坐标
    # 3. 'service.execute_action' 内部会再次加上 Monitor 的 Global Offset
    
    parameters = action.parameters
    width, height = service.get_screenshot_size() 
    
    for key, value in parameters.items():
        if key in ['x','y']:
            if key == 'x': parameters[key] = int(value * width)
            if key == 'y': parameters[key] = int(value * height)
        elif key in ['start_x', 'end_x']:
            parameters[key] = int(value * width) if value is not None else None
        elif key in ['start_y', 'end_y']:
            parameters[key] = int(value * height) if value is not None else None
            
    action.parameters = parameters
    return service.execute_action(action)

def image2base64(img) -> str:
    if isinstance(img, str):
        img = Image.open(img).convert("RGB")
    assert isinstance(img, Image.Image), f"Invalid image type: {type(img)}"
    buffered = BytesIO()
    img.save(buffered, format="PNG")
    return base64.b64encode(buffered.getvalue()).decode()

@app.post("/get_observation")
async def get_observation(require_a11y_tree: bool = None, with_som: bool = False):
    observation = service.get_observation(require_a11y_tree, with_som)
    if "screenshot" in observation:
        observation["screenshot"] = image2base64(observation["screenshot"])
    return observation

@app.post("/screenshot")
async def screenshot():
    return await get_observation(require_a11y_tree=False, with_som=False)

@app.post("/list_actions")
async def list_actions():
    return action_registry.list_actions()

@app.post("/get_system")
async def get_system():
    return platform.system()

@app.post("/mouse_position")
async def mouse_position():
    x, y = service.get_mouse_position()
    width, height = service.get_screenshot_size()
    return {
        "x": x,
        "y": y,
        "x_norm": x / width if width > 0 else 0,
        "y_norm": y / height if height > 0 else 0,
        "monitor_index": service.monitor_index
    }

def main(port=8002, require_a11y_tree: bool = False, with_som: bool = False, coord_norm: bool = True, monitor: int = 0, ip: str = "local"):
    import uvicorn

    global service
    system = platform.system()
    
    # 实例化时传入 monitor 参数
    if system == "Darwin":
        service = MacOS(require_a11y_tree, with_som, coord_norm, monitor_index=monitor)
    elif system == "Windows":
        service = Windows(require_a11y_tree, with_som, coord_norm, monitor_index=monitor)
    elif system == "Linux":
        print("Linux detected, initializing Linux service")
        service = Linux(require_a11y_tree, with_som, coord_norm, monitor_index=monitor)
    else:
        raise ValueError(f"Unsupported platform: {platform}")

    print(f"Starting server on port {port} controlling Monitor {monitor}")
    if ip == "local":
        uvicorn.run(app, host=get_local_ip(), port=port)
    else:
        uvicorn.run(app, host=ip, port=port)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8001, help="Port to run the server on")
    # 添加 monitor 参数，默认 0
    parser.add_argument("--monitor", type=int, default=-1, help="Monitor index to control (0 for primary, 1 for secondary, -1 for all)")
    parser.add_argument("--ip", type=str, default='127.0.0.1', help="IP address of service listening (local for local IP)")
    
    args = parser.parse_args()

    # 使用 fire 可能会和 argparse 冲突，这里稍微改一下直接调用 main
    # 或者只用 fire, 但为了兼容性保持原有的 fire 结构并传入 args
    fire.Fire(lambda: main(port=args.port, monitor=args.monitor, ip=args.ip))