"""
轨迹采集系统的常量定义
"""

TRAJECTORY_TEMPLATE = {
    "query": None,
    "application": None,
    "platform_type": "ubuntu",
    "url": None,
    "trajectory": []
}

STEP_TEMPLATE = {
    "observation": None,
    "screenshot_caption": None,
    "rationale": None,
    "step_instruction": None,
    "action": [],  # 格式为{"name":"xxx", "parameters":{"x":"xxx"}}
    "width": None,
    "height": None,
    "elapsed_time": None,  # 当前步骤的相对运行时间（秒）
    "objects": None,
    "reference_idx": None
}

OBJECT_TEMPLATE = {
    "id": 0,
    "bbox": None,
    "deperated": False,
    "active": True,
    "focusable": True,
    "clickable": True,
}

POSITION_ACTIONS = [
    "click", "doubleClick", "rightClick", "scroll", "moveTo", "dragTo"
]

CONTENT_ACTIONS = {
    "click": "clicks",
    "scroll": "clicks",
    "dragTo": "button",
    "press": "key",
    "hotkey": "args",
    "success": "info",
    "fail": "info",
    "wait": "seconds",
    "write": "message",
    "keyUp": "key",
    "keyDown": "key",
    "response": "answer",
}

MUST_POSITION = ["click", "doubleClick", "rightClick", "moveTo", "dragTo"]

SCROLL_UNIT = 120
