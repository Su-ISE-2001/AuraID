"""
选定区域图像变化判定模块

提供简单的函数，用于判断两张图像在指定区域内是否发生变化。

设计思路：
- 输入为两帧图像（PIL Image 或 numpy 数组）；
- 区域使用归一化坐标 (left, top, right, bottom)，与现有代码保持一致；
- 返回布尔值（是否变化）以及一些辅助指标，方面后续调参或记录日志。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image


ImageLike = Union[Image.Image, np.ndarray]


@dataclass
class RegionChangeResult:
    """区域变化检测结果"""

    changed: bool  # True 表示区域发生了明显变化
    diff_ratio: float  # 像素差异占比（0-1）
    mse: float  # 均方误差
    similarity: float  # 简单相似度指标（1 - mse / 255^2）


def _to_bgr_array(img: ImageLike) -> np.ndarray:
    """
    将输入统一转换为 OpenCV 使用的 BGR numpy 数组。
    支持：
    - PIL.Image.Image（RGB）
    - 已经是 numpy 数组（BGR 或 RGB，不强制校验通道顺序）
    """
    if isinstance(img, Image.Image):
        arr = np.array(img)
        # PIL 默认是 RGB，这里统一转为 BGR，方便后续处理
        return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    elif isinstance(img, np.ndarray):
        # 默认认为已是 BGR 或灰度，直接返回
        return img
    else:
        raise TypeError(f"Unsupported image type: {type(img)}")


def detect_region_change(
    prev_img: ImageLike,
    curr_img: ImageLike,
    region: Optional[Tuple[float, float, float, float]] = None,
    diff_pixel_threshold: int = 10,
    change_ratio_threshold: float = 0.01,
    similarity_threshold: float = 0.99,
) -> RegionChangeResult:
    """
    判定两张图像在选定区域内是否发生变化。

    参数:
        prev_img: 前一帧图像（PIL Image 或 numpy 数组）
        curr_img: 当前帧图像（PIL Image 或 numpy 数组）
        region: 检测区域 (left, top, right, bottom) 归一化坐标，None 表示全图
        diff_pixel_threshold: 单像素灰度差异阈值，大于此值认为该像素发生变化
        change_ratio_threshold: 像素变化占比阈值，小于此值认为图像“基本无变化”
        similarity_threshold: 相似度阈值，大于此值也认为“基本无变化”

    返回:
        RegionChangeResult:
            - changed: True 表示区域内发生明显变化
            - diff_ratio: 差异像素占比
            - mse: 均方误差
            - similarity: 相似度（1 - mse / 255^2）
    """
    prev_cv = _to_bgr_array(prev_img)
    curr_cv = _to_bgr_array(curr_img)

    if prev_cv.shape != curr_cv.shape:
        raise ValueError(
            f"Image shape mismatch: prev={prev_cv.shape}, curr={curr_cv.shape}"
        )

    height, width = curr_cv.shape[:2]

    # 裁剪检测区域
    if region is not None:
        left, top, right, bottom = region
        x1, y1 = int(left * width), int(top * height)
        x2, y2 = int(right * width), int(bottom * height)
        curr_region = curr_cv[y1:y2, x1:x2]
        prev_region = prev_cv[y1:y2, x1:x2]
    else:
        curr_region = curr_cv
        prev_region = prev_cv

    if curr_region.size == 0 or prev_region.size == 0:
        raise ValueError("Selected region is empty, please check region coordinates.")

    # 转灰度
    curr_gray = cv2.cvtColor(curr_region, cv2.COLOR_BGR2GRAY)
    prev_gray = cv2.cvtColor(prev_region, cv2.COLOR_BGR2GRAY)

    # 计算绝对差分
    diff = cv2.absdiff(curr_gray, prev_gray)
    diff_pixels = np.sum(diff > diff_pixel_threshold)
    total_pixels = diff.shape[0] * diff.shape[1]
    diff_ratio = diff_pixels / float(total_pixels)

    # 计算均方误差与简化相似度
    mse = float(np.mean((curr_gray.astype(np.float32) - prev_gray.astype(np.float32)) ** 2))
    max_pixel_value = 255.0
    similarity = 1.0 - (mse / (max_pixel_value ** 2))

    # 判定是否“变化明显”
    # 这里与现有 is_capture_complete 的逻辑保持反向一致：
    # - 差异很小 或 相似度很高 -> 认为“未变化”
    # - 否则 -> 认为“发生变化”
    if diff_ratio < change_ratio_threshold or similarity > similarity_threshold:
        changed = False
    else:
        changed = True

    return RegionChangeResult(
        changed=changed,
        diff_ratio=diff_ratio,
        mse=mse,
        similarity=similarity,
    )

