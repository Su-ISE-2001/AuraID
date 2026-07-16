"""
工具函数模块
"""

import json
import base64
from PIL import Image
from io import BytesIO


def load_image_from_base64(image):
    """从base64字符串加载图像"""
    return Image.open(BytesIO(base64.b64decode(image))).convert("RGB")


def parse_json_string(json_str):
    """解析JSON字符串"""
    try:
        parsed_data = json.loads(json_str.replace("'", '"'))
        return parsed_data
    except json.JSONDecodeError:
        return json_str

