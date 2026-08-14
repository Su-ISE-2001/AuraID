from __future__ import annotations

import ctypes
import json
import time
from ctypes import wintypes
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import ImageGrab


def load_component_profile(
    detector_components_path: str | Path,
    full_components_path: str | Path,
) -> dict[str, Any]:
    """Load the Full button and CCD crop from the supplied labeler JSON files."""

    detector = json.loads(Path(detector_components_path).read_text(encoding="utf-8"))
    full = json.loads(Path(full_components_path).read_text(encoding="utf-8"))
    full_button = _component_by_name(detector, "Move to Full Inserted Position")
    ccd = _component_by_name(full, "CCD Camera - Move to Full Inserted Position Indicator")
    detector_size = _image_size(detector)
    full_size = _image_size(full)
    if detector_size != full_size:
        raise ValueError(
            f"Component profiles use different image sizes: {detector_size} != {full_size}"
        )
    return {
        "reference_size_px": detector_size,
        "full_button_center_norm": tuple(float(value) for value in full_button["center_norm"]),
        # Use interaction bbox to exclude the component-labeler's green preview
        # border in annotated evidence. Live screenshots do not contain it.
        "ccd_bbox_norm": tuple(float(value) for value in ccd["interaction_bbox_norm"]),
        "source_sha256": {
            "detector": detector.get("source_sha256"),
            "full_preview": full.get("source_sha256"),
        },
    }


def scale_point(
    point_norm: tuple[float, float],
    size_px: tuple[int, int],
) -> tuple[int, int]:
    width, height = size_px
    return int(round(point_norm[0] * width)), int(round(point_norm[1] * height))


def scale_bbox(
    bbox_norm: tuple[float, float, float, float],
    size_px: tuple[int, int],
) -> tuple[int, int, int, int]:
    width, height = size_px
    left, top, right, bottom = bbox_norm
    return (
        int(round(left * width)),
        int(round(top * height)),
        int(round(right * width)),
        int(round(bottom * height)),
    )


def read_bgr(path: str | Path) -> np.ndarray:
    source = Path(path)
    encoded = np.fromfile(source, dtype=np.uint8)
    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if image is None:
        raise OSError(f"Unable to read image: {source}")
    return image


def capture_desktop_bgr() -> np.ndarray:
    image = ImageGrab.grab(all_screens=False)
    return cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2BGR)


def primary_screen_size() -> tuple[int, int]:
    if not hasattr(ctypes, "windll"):
        raise RuntimeError("Screen inspection requires Windows")
    user32 = ctypes.windll.user32
    return int(user32.GetSystemMetrics(0)), int(user32.GetSystemMetrics(1))


def find_and_focus_window(title_contains: str) -> dict[str, Any]:
    """Find and foreground a visible Windows top-level window by title."""

    if not hasattr(ctypes, "windll"):
        raise RuntimeError("Live xTALView mode requires Windows")
    user32 = ctypes.windll.user32
    # Keep cursor, window rectangle, and screenshot coordinates in physical
    # pixels on displays using Windows scaling.
    try:
        user32.SetProcessDPIAware()
    except (AttributeError, OSError):
        pass
    matches: list[tuple[int, str]] = []
    callback_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def enumerate_window(hwnd, _lparam):
        if not user32.IsWindowVisible(hwnd):
            return True
        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return True
        buffer = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buffer, length + 1)
        title = buffer.value
        if title_contains.casefold() in title.casefold():
            matches.append((int(hwnd), title))
        return True

    callback = callback_type(enumerate_window)
    user32.EnumWindows(callback, 0)
    if len(matches) != 1:
        raise RuntimeError(
            f"Expected exactly one visible window containing {title_contains!r}; found {matches!r}"
        )
    hwnd, title = matches[0]
    SW_RESTORE = 9
    user32.ShowWindow(hwnd, SW_RESTORE)
    if not user32.SetForegroundWindow(hwnd):
        raise RuntimeError(f"Unable to foreground xTALView window: {title}")
    time.sleep(0.4)
    foreground = int(user32.GetForegroundWindow())
    if foreground != hwnd:
        raise RuntimeError(f"Foreground verification failed: expected {hwnd}, got {foreground}")
    rect = wintypes.RECT()
    if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
        raise RuntimeError("Unable to read xTALView window rectangle")
    return {
        "hwnd": hwnd,
        "title": title,
        "window_bbox_px": (int(rect.left), int(rect.top), int(rect.right), int(rect.bottom)),
    }


def hover_desktop_point(x: int, y: int) -> None:
    if not hasattr(ctypes, "windll"):
        raise RuntimeError("Mouse hover requires Windows")
    if not ctypes.windll.user32.SetCursorPos(int(x), int(y)):
        raise RuntimeError(f"Unable to move mouse to ({x}, {y})")


def click_desktop_point(x: int, y: int) -> None:
    """Move to one calibrated desktop point and issue one left click."""

    if not hasattr(ctypes, "windll"):
        raise RuntimeError("Mouse clicking requires Windows")
    hover_desktop_point(int(x), int(y))
    user32 = ctypes.windll.user32
    mouse_event_left_down = 0x0002
    mouse_event_left_up = 0x0004
    user32.mouse_event(mouse_event_left_down, 0, 0, 0, 0)
    time.sleep(0.05)
    user32.mouse_event(mouse_event_left_up, 0, 0, 0, 0)


def right_click_desktop_point(x: int, y: int) -> None:
    """Move to one calibrated desktop point and issue one right click."""

    if not hasattr(ctypes, "windll"):
        raise RuntimeError("Mouse clicking requires Windows")
    hover_desktop_point(int(x), int(y))
    user32 = ctypes.windll.user32
    mouse_event_right_down = 0x0008
    mouse_event_right_up = 0x0010
    user32.mouse_event(mouse_event_right_down, 0, 0, 0, 0)
    time.sleep(0.05)
    user32.mouse_event(mouse_event_right_up, 0, 0, 0, 0)


def ctrl_click_desktop_point(x: int, y: int) -> None:
    """Issue one Ctrl+left-click at a calibrated desktop point."""

    if not hasattr(ctypes, "windll"):
        raise RuntimeError("Mouse clicking requires Windows")
    user32 = ctypes.windll.user32
    vk_control = 0x11
    keyeventf_keyup = 0x0002
    user32.keybd_event(vk_control, 0, 0, 0)
    try:
        click_desktop_point(x, y)
    finally:
        user32.keybd_event(vk_control, 0, keyeventf_keyup, 0)


def scroll_desktop_point(x: int, y: int, delta: int) -> None:
    """Move to a calibrated point and issue one mouse-wheel event."""

    if not hasattr(ctypes, "windll"):
        raise RuntimeError("Mouse scrolling requires Windows")
    hover_desktop_point(int(x), int(y))
    mouseeventf_wheel = 0x0800
    wheel_data = ctypes.c_uint32(int(delta)).value
    ctypes.windll.user32.mouse_event(mouseeventf_wheel, 0, 0, wheel_data, 0)


def replace_numeric_text_desktop_point(x: int, y: int, value: str) -> None:
    """Replace one numeric text field using Ctrl+A, digits/decimal, and Enter."""

    text = str(value).strip()
    if not text or any(character not in "0123456789." for character in text) or text.count(".") > 1:
        raise ValueError(f"Only a positive decimal value can be entered, got {value!r}")
    if not hasattr(ctypes, "windll"):
        raise RuntimeError("Keyboard input requires Windows")

    click_desktop_point(int(x), int(y))
    user32 = ctypes.windll.user32
    keyeventf_keyup = 0x0002
    vk_control = 0x11
    vk_a = 0x41
    vk_return = 0x0D
    vk_oem_period = 0xBE

    user32.keybd_event(vk_control, 0, 0, 0)
    user32.keybd_event(vk_a, 0, 0, 0)
    user32.keybd_event(vk_a, 0, keyeventf_keyup, 0)
    user32.keybd_event(vk_control, 0, keyeventf_keyup, 0)
    time.sleep(0.05)
    for character in text:
        key = vk_oem_period if character == "." else ord(character)
        user32.keybd_event(key, 0, 0, 0)
        user32.keybd_event(key, 0, keyeventf_keyup, 0)
        time.sleep(0.02)
    user32.keybd_event(vk_return, 0, 0, 0)
    user32.keybd_event(vk_return, 0, keyeventf_keyup, 0)


def set_clipboard_text(value: str) -> None:
    """Replace the Windows clipboard with one Unicode text value."""

    text = str(value)
    if not text or "\x00" in text:
        raise ValueError("Clipboard text must be non-empty and cannot contain NUL")
    if not hasattr(ctypes, "windll"):
        raise RuntimeError("Clipboard access requires Windows")
    user32 = ctypes.windll.user32
    kernel32 = ctypes.windll.kernel32
    kernel32.GlobalAlloc.argtypes = (wintypes.UINT, ctypes.c_size_t)
    kernel32.GlobalAlloc.restype = wintypes.HGLOBAL
    kernel32.GlobalLock.argtypes = (wintypes.HGLOBAL,)
    kernel32.GlobalLock.restype = ctypes.c_void_p
    kernel32.GlobalUnlock.argtypes = (wintypes.HGLOBAL,)
    kernel32.GlobalFree.argtypes = (wintypes.HGLOBAL,)
    user32.SetClipboardData.argtypes = (wintypes.UINT, wintypes.HANDLE)
    user32.SetClipboardData.restype = wintypes.HANDLE

    encoded = text.encode("utf-16-le") + b"\x00\x00"
    gmem_moveable = 0x0002
    cf_unicode_text = 13
    handle = kernel32.GlobalAlloc(gmem_moveable, len(encoded))
    if not handle:
        raise RuntimeError("GlobalAlloc failed while preparing clipboard text")
    ownership_transferred = False
    opened = False
    try:
        pointer = kernel32.GlobalLock(handle)
        if not pointer:
            raise RuntimeError("GlobalLock failed while preparing clipboard text")
        try:
            ctypes.memmove(pointer, encoded, len(encoded))
        finally:
            kernel32.GlobalUnlock(handle)
        for _attempt in range(5):
            if user32.OpenClipboard(None):
                opened = True
                break
            time.sleep(0.05)
        if not opened:
            raise RuntimeError("Unable to open Windows clipboard")
        if not user32.EmptyClipboard():
            raise RuntimeError("Unable to clear Windows clipboard")
        if not user32.SetClipboardData(cf_unicode_text, handle):
            raise RuntimeError("Unable to set Windows clipboard text")
        ownership_transferred = True
    finally:
        if opened:
            user32.CloseClipboard()
        if not ownership_transferred:
            kernel32.GlobalFree(handle)


def paste_text_desktop_point(x: int, y: int, value: str) -> None:
    """Replace a text field with clipboard text using Ctrl+A then Ctrl+V."""

    text = str(value)
    if not text or any(character in text for character in "\r\n\x00"):
        raise ValueError("Pasted text must be one non-empty line")
    if not hasattr(ctypes, "windll"):
        raise RuntimeError("Keyboard input requires Windows")
    set_clipboard_text(text)
    click_desktop_point(int(x), int(y))
    user32 = ctypes.windll.user32
    keyeventf_keyup = 0x0002
    vk_control = 0x11
    for key in (0x41, 0x56):  # A, then V
        user32.keybd_event(vk_control, 0, 0, 0)
        user32.keybd_event(key, 0, 0, 0)
        user32.keybd_event(key, 0, keyeventf_keyup, 0)
        user32.keybd_event(vk_control, 0, keyeventf_keyup, 0)
        time.sleep(0.05)


def _component_by_name(payload: dict[str, Any], name: str) -> dict[str, Any]:
    matches = [item for item in payload.get("components", []) if item.get("name") == name]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one component named {name!r}; found {len(matches)}")
    return matches[0]


def _image_size(payload: dict[str, Any]) -> tuple[int, int]:
    size = payload.get("image_size") or {}
    width, height = int(size.get("width_px", 0)), int(size.get("height_px", 0))
    if width <= 0 or height <= 0:
        raise ValueError("Component JSON has no valid image_size")
    return width, height
