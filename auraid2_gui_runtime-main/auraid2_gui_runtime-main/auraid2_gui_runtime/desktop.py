from __future__ import annotations

import base64
import io
import os
import time
from dataclasses import dataclass
from typing import Any
import mss  # 新增: 用于多屏幕处理
with mss.mss() as sct:
    g_monitor_bboxes = sct.monitors


@dataclass(frozen=True)
class ScreenSize:
    width: int
    height: int


class DesktopController:
    """Thin deterministic desktop primitive layer.

    The runtime deliberately has no GUI agent and no semantic UI logic. It only
    resolves coordinates and executes low-level actions.
    """

    def __init__(self, dry_run: bool | None = None) -> None:
        self.dry_run = dry_run if dry_run is not None else os.getenv("AURAID2_DRY_RUN") == "1"
        self._pyautogui = None
        self._pyperclip = None
        self.monitor_bbox = g_monitor_bboxes[0]

    def _load_pyautogui(self):
        if self._pyautogui is None:
            import pyautogui

            pyautogui.FAILSAFE = True
            pyautogui.PAUSE = 0.05
            self._pyautogui = pyautogui
        return self._pyautogui

    def _load_pyperclip(self):
        if self._pyperclip is None:
            import pyperclip

            self._pyperclip = pyperclip
        return self._pyperclip

    def size(self) -> ScreenSize:
        if self.dry_run:
            return ScreenSize(1920, 1080)
        width, height = self._load_pyautogui().size()
        width = self.monitor_bbox['width']
        height = self.monitor_bbox['height']
        return ScreenSize(int(width), int(height))

    def screenshot_png(self) -> tuple[bytes, int, int]:
        if self.dry_run:
            from PIL import Image

            size = self.size()
            image = Image.new("RGB", (size.width, size.height), (32, 34, 38))
        else:
            # image = self._load_pyautogui().screenshot()
            with mss.mss() as sct:
                from PIL import Image
                sct_img = sct.grab(self.monitor_bbox)
                image = Image.frombytes("RGB", sct_img.size, sct_img.bgra, "raw", "BGRX")
        buffer = io.BytesIO()
        image.save(buffer, format="PNG")
        return buffer.getvalue(), image.width, image.height

    def screenshot_payload(self, crops: dict[str, list[float]] | None = None) -> dict[str, Any]:
        png, width, height = self.screenshot_png()
        crops = crops or {}
        payload: dict[str, Any] = {
            "status": "ok",
            "width": width,
            "height": height,
            "screenshot_png_base64": base64.b64encode(png).decode("ascii"),
            "crops": {},
        }
        if crops:
            from PIL import Image

            image = Image.open(io.BytesIO(png)).convert("RGB")
            for name, rect in crops.items():
                x1, y1, x2, y2 = self.resolve_rect(rect, width, height)
                cropped = image.crop((x1, y1, x2, y2))
                buffer = io.BytesIO()
                cropped.save(buffer, format="PNG")
                payload["crops"][name] = {
                    "rect_px": [x1, y1, x2, y2],
                    "png_base64": base64.b64encode(buffer.getvalue()).decode("ascii"),
                    "width": cropped.width,
                    "height": cropped.height,
                }
        return payload

    def resolve_point(self, point: dict[str, Any], width: int | None = None, height: int | None = None) -> tuple[int, int]:
        size = self.size()
        width = width or size.width
        height = height or size.height
        space = point.get("space", "screen_norm")
        if space == "screen_px":
            return int(point["x"]), int(point["y"])
        if space == "screen_norm":
            return int(float(point["x"]) * width), int(float(point["y"]) * height)
        raise ValueError(f"Unsupported point space: {space}")

    def resolve_rect(self, rect: list[float], width: int | None = None, height: int | None = None) -> tuple[int, int, int, int]:
        if len(rect) != 4:
            raise ValueError("rect must be [left, top, right, bottom]")
        size = self.size()
        width = width or size.width
        height = height or size.height
        left, top, right, bottom = [float(v) for v in rect]
        return (
            int(left * width),
            int(top * height),
            int(right * width),
            int(bottom * height),
        )

    def execute_action(self, action: dict[str, Any]) -> dict[str, Any]:
        action_type = action.get("type")
        size = self.size()
        resolved: dict[str, Any] = {"type": action_type}

        if action_type == "wait":
            seconds = float(action.get("seconds", 1.0))
            if not self.dry_run:
                time.sleep(seconds)
            resolved["seconds"] = seconds
            return {"status": "ok", "resolved_action": resolved}

        if action_type in {"click", "double_click", "move"}:
            x, y = self.resolve_point(action["at"], size.width, size.height)
            resolved["screen_px"] = [x, y]
            if not self.dry_run:
                gui = self._load_pyautogui()
                if action_type == "click":
                    gui.click(x=x, y=y, button=action.get("button", "left"), clicks=int(action.get("clicks", 1)))
                elif action_type == "double_click":
                    gui.doubleClick(x=x, y=y, button=action.get("button", "left"))
                else:
                    gui.moveTo(x, y)
            return {"status": "ok", "resolved_action": resolved}

        if action_type == "drag":
            start_x, start_y = self.resolve_point(action["start"], size.width, size.height)
            end_x, end_y = self.resolve_point(action["end"], size.width, size.height)
            resolved["start_screen_px"] = [start_x, start_y]
            resolved["end_screen_px"] = [end_x, end_y]
            if not self.dry_run:
                gui = self._load_pyautogui()
                gui.moveTo(start_x, start_y)
                gui.dragTo(end_x, end_y, duration=float(action.get("duration", 1.0)), button=action.get("button", "left"))
            return {"status": "ok", "resolved_action": resolved}

        if action_type == "scroll":
            x, y = self.resolve_point(action["at"], size.width, size.height)
            clicks = int(action.get("clicks", 1))
            resolved["screen_px"] = [x, y]
            resolved["clicks"] = clicks
            if not self.dry_run:
                self._load_pyautogui().scroll(clicks, x=x, y=y)
            return {"status": "ok", "resolved_action": resolved}

        if action_type == "type_text":
            text = str(action.get("text", ""))
            resolved["chars"] = len(text)
            if not self.dry_run:
                self._load_pyperclip().copy(text)
                self._load_pyautogui().hotkey("ctrl", "v")
            return {"status": "ok", "resolved_action": resolved}

        if action_type == "press":
            key = str(action["key"])
            resolved["key"] = key
            if not self.dry_run:
                self._load_pyautogui().press(key, presses=int(action.get("presses", 1)))
            return {"status": "ok", "resolved_action": resolved}

        if action_type == "hotkey":
            keys = action.get("keys", [])
            if isinstance(keys, str):
                keys = [keys]
            resolved["keys"] = keys
            if not self.dry_run:
                self._load_pyautogui().hotkey(*keys)
            return {"status": "ok", "resolved_action": resolved}

        raise ValueError(f"Unsupported action type: {action_type}")
