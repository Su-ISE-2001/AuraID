import time
import json
from pathlib import Path
from itertools import count

import cv2
import numpy as np
import mss

from pynput import mouse, keyboard


# =========================
# Configuration
# =========================
OUTPUT_DIR = Path("output")


# =========================
# Global State
# =========================
start_time = time.time()
recording = True
mouse_pressed = False
event_counter = count(1)

screen_width = None
screen_height = None

IMAGE_DIR = None
LOG_NAME = None


def now():
    return round(time.time() - start_time, 4)


# =========================
# Screenshot
# =========================
def capture_screen(event_id):
    with mss.mss() as sct:
        monitor = sct.monitors[0]  # virtual desktop
        img = np.array(sct.grab(monitor))
        frame = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

        filename = IMAGE_DIR / f"{event_id:06d}.png"
        cv2.imwrite(str(filename), frame)

    return str(filename)


# =========================
# Coordinate Normalization
# =========================
def normalize_xy(x, y):
    if screen_width is None or screen_height is None:
        return None, None
    return (
        round(x / screen_width, 6),
        round(y / screen_height, 6),
    )


# =========================
# Event Logger
# =========================
def log_event(event):
    event["time"] = now()
    event["date"] = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
    with open(OUTPUT_DIR / LOG_NAME, "a", encoding="utf-8") as f:
        f.write(json.dumps(event, ensure_ascii=False) + "\n")


def record_event(event):
    event_id = next(event_counter)
    image_path = capture_screen(event_id)

    event["id"] = event_id
    event["screenshot"] = image_path

    log_event(event)


# =========================
# Mouse Callbacks
# =========================
def on_move(x, y):
    if not mouse_pressed:
        return

    x_n, y_n = normalize_xy(x, y)

    record_event({
        "type": "mouse_move",
        "x": int(x),
        "y": int(y),
        "x_norm": x_n,
        "y_norm": y_n,
    })


def on_click(x, y, button, pressed):
    global mouse_pressed
    mouse_pressed = pressed

    x_n, y_n = normalize_xy(x, y)

    record_event({
        "type": "mouse_click",
        "button": str(button),
        "pressed": pressed,
        "x": int(x),
        "y": int(y),
        "x_norm": x_n,
        "y_norm": y_n,
    })


def on_scroll(x, y, dx, dy):
    x_n, y_n = normalize_xy(x, y)

    record_event({
        "type": "mouse_scroll",
        "x": int(x),
        "y": int(y),
        "x_norm": x_n,
        "y_norm": y_n,
        "dx": dx,
        "dy": dy,
    })


# =========================
# Keyboard Callbacks
# =========================
def on_press(key):
    try:
        k = key.char
    except AttributeError:
        k = str(key)

    record_event({
        "type": "key_press",
        "key": k,
    })

    # ESC to stop recording
    if key == keyboard.Key.esc:
        global recording
        recording = False
        return False

    return None


def on_release(key):
    try:
        k = key.char
    except AttributeError:
        k = str(key)

    record_event({
        "type": "key_release",
        "key": k,
    })


# =========================
# Main
# =========================
def main():
    global IMAGE_DIR, LOG_NAME, screen_width, screen_height

    OUTPUT_DIR.mkdir(exist_ok=True)

    timestamp = time.strftime("%Y%m%d%H%M")
    IMAGE_DIR = OUTPUT_DIR / f"frames_{timestamp}"
    LOG_NAME = f"events_{timestamp}.jsonl"

    IMAGE_DIR.mkdir(exist_ok=True)

    # Initialize virtual desktop resolution
    with mss.mss() as sct:
        monitor = sct.monitors[0]
        screen_width = monitor["width"]
        screen_height = monitor["height"]

    print("===================================")
    print(" Event-driven Screenshot Recorder")
    print(" Virtual Desktop (Multi-screen)")
    print(" Screenshot on each input event")
    print(" Mouse move only when pressed")
    print(" Press ESC to stop")
    print("===================================")
    print(f"Resolution: {screen_width} x {screen_height}")

    with mouse.Listener(
        on_move=on_move,
        on_click=on_click,
        on_scroll=on_scroll
    ) as mouse_listener, keyboard.Listener(
        on_press=on_press,
        on_release=on_release
    ) as keyboard_listener:

        keyboard_listener.join()
        mouse_listener.stop()

    print("Recording stopped.")
    print(f"Saved to: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
