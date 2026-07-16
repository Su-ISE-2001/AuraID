"""
样品与红线对齐检测模块

用于判断 SEM 图像中样品是否与红色竖线重合，若不重合则返回移动方向与距离。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple, Union

import cv2
import numpy as np
from PIL import Image
import os


ImageLike = Union[Image.Image, np.ndarray]


@dataclass
class SampleLocation:
    """Detected ZEISS visual-camera sample location in full-image pixels."""

    center_x: float
    center_y: float
    target_x: float
    target_y: float
    bbox: Tuple[int, int, int, int]
    method: str
    confidence: float
    roi_bbox: Tuple[int, int, int, int]


@dataclass
class AlignmentResult:
    """水平对齐检测结果（样品 vs 红色竖线）"""

    side: str  # "aligned" | "left" | "right"
    move_amount_px: float

    def move_instruction(self) -> str:
        if self.side == "aligned":
            return "已对齐"
        if self.side == "left":
            return f"样品在红线左侧，需向右移动约 {self.move_amount_px:.0f}px"
        return f"样品在红线右侧，需向左移动约 {self.move_amount_px:.0f}px"


@dataclass
class VerticalAlignmentResult:
    """垂直对齐检测结果（样品 vs 红色横线）"""

    side: str  # "aligned" | "up" | "down"
    move_amount_px: float

    def move_instruction(self) -> str:
        if self.side == "aligned":
            return "已对齐"
        if self.side == "up":
            return f"样品在横线下方，需向上移动约 {self.move_amount_px:.0f}px"
        return f"样品在横线上方，需向下移动约 {self.move_amount_px:.0f}px"


@dataclass
class ProjectionSampleLocation:
    """ZEISS X 射线 scout 投影图中的竖直样品位置（全图像素坐标）。"""

    center_x: float
    center_y: float
    bbox: Tuple[int, int, int, int]
    confidence: float
    method: str


# 参考点：第四步上下对中使用“热熔胶上方样品段”的中部，避免把顶端顶到十字横线。
ROD_REFERENCE_OFFSET_UP = 0.0  # 从几何中心往上偏移比例；0 表示使用几何中心

# 上下贯穿的白色区域（如仪器边框/反光）不作为样品：高度占图像超此比例且细长
ROD_SKIP_FULLHEIGHT_RATIO = 0.85  # 轮廓高度 > 85% 图像高度 且 高宽比 > 5 则跳过

# 样品通常较小，排除过大的轮廓（如背景、大面积暗区）
ROD_MAX_AREA_RATIO = 0.35  # 轮廓面积 > 35% 图像则跳过
ROD_MAX_WIDTH_RATIO = 0.65  # 轮廓宽度 > 65% 图像则跳过

# 触及左/右/上边缘的轮廓（边框、文字、右侧长条）不作为样品；底边不排除（样品常在底部）
ROD_EDGE_MARGIN = 5  # 边界框距边缘小于此像素则跳过

# 二值化阈值：暗于此值的像素视为样品
ROD_THRESHOLD = 80
TOP_SAMPLE_POINT_Y_OFFSET_PX = 0  # 第六步点击顶部样品时使用；第四步不再使用顶端点对中。
STEP4_ABOVE_GLUE_TARGET_RATIO = 0.50  # 第四步目标：顶部样品点到热熔胶上边缘之间的中段
# 色带检测参数（HSV，用于定位胶块/色带参考区域）
YELLOW_TAPE_H_MIN = 12
YELLOW_TAPE_H_MAX = 40
YELLOW_TAPE_S_MIN = 70
YELLOW_TAPE_V_MIN = 70
YELLOW_TAPE_MIN_AREA_RATIO = 0.0008
YELLOW_TAPE_MAX_AREA_RATIO = 0.18
YELLOW_TAPE_SAMPLE_UP_PX = 82  # 以色带上边缘为基准，向上取样品区参考点
YELLOW_ABOVE_BAND_HALF_WIDTH_RATIO = 0.70  # 上方检测带宽 = 色带宽 * 比例
YELLOW_ABOVE_MIN_HEIGHT_PX = 12
YELLOW_POINT_PATCH_SIZE = 5  # 参考点局部窗口尺寸（像素，5x5）
# 红线可能把色带区域切成两块：增加横向桥接，尽量恢复单一连通域
YELLOW_SPLIT_BRIDGE_WIDTH_PX = 13
YELLOW_SPLIT_BRIDGE_HEIGHT_PX = 3
# 与上一帧色带中心的连续性加权（用于抑制左右块跳变）
YELLOW_TRACK_MIN_REF_PX = 20.0
YELLOW_TRACK_REF_RATIO = 0.22
YELLOW_TRACK_WEIGHT = 0.60

# 跨帧记忆：记录上一次检测到的色带中心（ROI 内像素坐标）
_YELLOW_TAPE_LAST_CENTER: Optional[Tuple[float, float]] = None


def _region_to_pixels(
    img_h: int,
    img_w: int,
    region: Tuple[float, float, float, float],
) -> Tuple[int, int, int, int]:
    left, top, right, bottom = region
    x1 = int(np.clip(left, 0.0, 1.0) * img_w)
    y1 = int(np.clip(top, 0.0, 1.0) * img_h)
    x2 = int(np.clip(right, 0.0, 1.0) * img_w)
    y2 = int(np.clip(bottom, 0.0, 1.0) * img_h)
    return x1, y1, x2, y2


def _debug_prefix_from_path(debug_path: Optional[str]) -> Optional[str]:
    if not debug_path:
        return None
    root, ext = os.path.splitext(debug_path)
    prefix = root if ext else debug_path
    parent = os.path.dirname(prefix)
    if parent:
        os.makedirs(parent, exist_ok=True)
    return prefix


def _snap_to_mask_near_point(
    mask: np.ndarray,
    x: float,
    y: float,
    radius: int,
    x_half_band: int,
) -> Tuple[float, float]:
    h, w = mask.shape[:2]
    xi = int(round(np.clip(x, 0, w - 1)))
    yi = int(round(np.clip(y, 0, h - 1)))
    y0 = max(0, yi - radius)
    y1 = min(h, yi + radius + 1)
    x0 = max(0, xi - radius)
    x1 = min(w, xi + radius + 1)
    patch = mask[y0:y1, x0:x1]
    ys, xs = np.where(patch > 0)
    if len(xs) == 0:
        return float(xi), float(yi)
    gx = x0 + xs
    gy = y0 + ys
    keep = np.abs(gx - xi) <= max(2, x_half_band)
    if not np.any(keep):
        return float(xi), float(yi)
    gx = gx[keep]
    gy = gy[keep]
    d2 = (gx - xi) ** 2 + (gy - yi) ** 2
    idx = int(np.argmin(d2))
    return float(gx[idx]), float(gy[idx])


def _find_top_sample_point_above_band(
    dark_mask: np.ndarray,
    red_x: Optional[float],
    band_cx: float,
    band_top_y: int,
    band_width: int,
) -> Tuple[float, float, Tuple[int, int, int, int]]:
    """Find the uppermost dark sample point above the orange glue band."""
    h, w = dark_mask.shape[:2]
    axis_x = float(red_x) if red_x is not None else float(band_cx)
    half_width = max(8, int(band_width * 0.55))
    x0 = max(0, int(round(axis_x - half_width)))
    x1 = min(w, int(round(axis_x + half_width + 1)))
    # 向上搜索范围扩大，确保能覆盖“最上方尖端样品”
    y0 = max(0, int(round(band_top_y - h * 0.40)))
    y1 = max(y0 + 1, int(round(band_top_y)))
    search = dark_mask[y0:y1, x0:x1]
    if search.size == 0:
        return float(axis_x), float(band_top_y), (x0, max(0, band_top_y - 1), max(1, x1 - x0), 1)

    # Close tiny gaps in the thin wire/needle and ignore red crosshair pixels.
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 7))
    search = cv2.morphologyEx(search, cv2.MORPH_CLOSE, kernel, iterations=1)
    contours, _ = cv2.findContours(search, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = None
    best_key = None
    for c in contours:
        area = float(cv2.contourArea(c))
        if area < 2.0:
            continue
        bx, by, bw, bh = cv2.boundingRect(c)
        if bh < 3:
            continue
        cx = x0 + bx + bw / 2.0
        top_y = y0 + by
        x_dist = abs(cx - axis_x)
        if x_dist > max(half_width, 12):
            continue

        # 以“最高(top_y 最小)”为第一优先级；再看轴线接近度；最后看面积
        key = (top_y, x_dist, -area)
        if best_key is None or key < best_key:
            best_key = key
            best = (bx, by, bw, bh)

    if best is None:
        ys, xs = np.where(search > 0)
        if len(xs) == 0:
            return float(axis_x), float(band_top_y), (x0, max(0, band_top_y - 1), max(1, x1 - x0), 1)
        keep = np.abs((x0 + xs).astype(np.float32) - axis_x) <= half_width
        if not np.any(keep):
            keep = np.ones_like(xs, dtype=bool)
        xs_k = xs[keep]
        ys_k = ys[keep]
        min_y = int(np.min(ys_k))
        row_xs = xs_k[ys_k == min_y]
        tx = float(x0 + np.mean(row_xs))
        ty = float(y0 + min_y)
        return tx, ty, (int(tx) - 2, int(ty) - 2, 5, 5)

    bx, by, bw, bh = best
    component = search[by : by + bh, bx : bx + bw]
    ys, xs = np.where(component > 0)
    min_y = int(np.min(ys)) if len(ys) else 0
    row_xs = xs[ys == min_y] if len(ys) else np.array([bw / 2.0])
    tx = float(x0 + bx + np.mean(row_xs))
    ty = float(y0 + by + min_y)
    return tx, ty, (x0 + bx, y0 + by, bw, bh)


def _cluster_red_indices(indices: np.ndarray, gap: int = 8) -> list[Tuple[int, int]]:
    """将相邻红色行/列索引聚成若干段，返回 (start, end) 列表。"""
    if len(indices) == 0:
        return []
    rows = np.unique(indices.astype(int))
    clusters: list[Tuple[int, int]] = []
    start = int(rows[0])
    prev = int(rows[0])
    for value in rows[1:]:
        value = int(value)
        if value - prev > gap:
            clusters.append((start, prev))
            start = value
        prev = value
    clusters.append((start, prev))
    return clusters


def _red_line_span_threshold(roi_len: int) -> int:
    """细十字线在全屏 ROI 中可能只有几十像素连续红色，阈值需自适应。"""
    return max(6, min(int(roi_len * 0.18), int(roi_len * 0.04) + 14))


def _build_red_crosshair_masks(roi: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """构建红色十字线掩膜（原始 + 轻微膨胀，便于细线检测）。"""
    red_lower = np.array([0, 0, 160], dtype=np.uint8)
    red_upper = np.array([110, 110, 255], dtype=np.uint8)
    mask1 = cv2.inRange(roi, red_lower, red_upper)

    b = roi[:, :, 0].astype(np.int16)
    g = roi[:, :, 1].astype(np.int16)
    r = roi[:, :, 2].astype(np.int16)
    mask2 = ((r >= 120) & (r - g >= 28) & (r - b >= 28)).astype(np.uint8) * 255

    combined = cv2.bitwise_or(mask1, mask2)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    dilated = cv2.dilate(combined, kernel, iterations=1)
    return combined, dilated


def _detect_probe_ball_cap_center(
    roi: np.ndarray,
    axis_x: Optional[float],
) -> Optional[Tuple[float, float]]:
    """从竖直探针顶端暗色圆帽估算球心（ROI 内像素坐标）。"""
    roi_h, roi_w = roi.shape[:2]
    if roi_h < 24 or roi_w < 24:
        return None

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY).astype(np.float32)
    ax = float(axis_x if axis_x is not None else roi_w / 2.0)
    half_w = max(10, int(roi_w * 0.11))
    x0 = max(0, int(round(ax - half_w)))
    x1 = min(roi_w, int(round(ax + half_w + 1)))
    if x1 <= x0:
        return None

    bg = cv2.GaussianBlur(gray, (0, 0), sigmaX=max(12.0, roi_w * 0.08), sigmaY=max(8.0, roi_h * 0.02))
    band = gray[:, x0:x1]
    band_bg = bg[:, x0:x1]
    contrast = band_bg - band
    search_h = int(roi_h * 0.44)
    row_score = contrast[:search_h].max(axis=1)
    if row_score.size < 8:
        return None

    thresh = max(6.0, float(np.percentile(row_score, 70)) * 0.32)
    dark_rows = np.where(row_score > thresh)[0]
    if len(dark_rows) == 0:
        return None

    clusters = _cluster_red_indices(dark_rows, gap=4)
    if not clusters:
        return None

    start, end = clusters[0]
    cap_rows = dark_rows[dark_rows <= end]
    if len(cap_rows) < 3:
        return None
    cap_top = int(cap_rows[0])
    cap_bottom = int(cap_rows[-1])
    cap_h = cap_bottom - cap_top + 1
    if cap_h < 4 or cap_h > max(20, int(roi_h * 0.22)):
        cap_bottom = min(search_h - 1, cap_top + max(6, int(roi_h * 0.10)))
        cap_h = cap_bottom - cap_top + 1

    cap_contrast = contrast[cap_top : cap_bottom + 1, :]
    if cap_contrast.size == 0:
        return None
    peak = float(cap_contrast.max())
    if peak <= 0:
        return None
    ys, xs = np.where(cap_contrast > max(4.0, peak * 0.42))
    if len(xs) == 0:
        cap_cx = x0 + (x1 - x0) / 2.0
    else:
        cap_cx = x0 + float(np.mean(xs))
    cap_cy = cap_top + cap_h * 0.50
    if cap_cy > roi_h * 0.62:
        return None
    return cap_cx, cap_cy


def _detect_probe_sphere_center(
    roi: np.ndarray,
    red_x: Optional[float],
    red_y: Optional[float],
) -> Optional[Tuple[float, float]]:
    """探针/测头：在 ROI 上部检测顶部圆球的球心（ROI 内像素坐标）。"""
    roi_h, roi_w = roi.shape[:2]
    if roi_h < 24 or roi_w < 24:
        return None

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    red_cols, red_rows = _detect_red_cols_rows(roi)
    red_mask = np.zeros((roi_h, roi_w), dtype=np.uint8)
    if len(red_cols) > 0:
        red_mask[:, np.clip(red_cols, 0, roi_w - 1)] = 255
    if len(red_rows) > 0:
        red_mask[np.clip(red_rows, 0, roi_h - 1), :] = 255

    axis_x = float(red_x) if red_x is not None else roi_w / 2.0
    max_axis_dx = max(20.0, roi_w * 0.14)
    max_ball_y = roi_h * 0.58
    search_bottom = int(roi_h * 0.62)
    x0 = max(0, int(round(axis_x - max_axis_dx * 1.2)))
    x1 = min(roi_w, int(round(axis_x + max_axis_dx * 1.2 + 1)))

    dark_threshold = min(105, max(35, int(np.quantile(gray, 0.28))))
    _, dark_mask = cv2.threshold(gray, dark_threshold, 255, cv2.THRESH_BINARY_INV)
    dark_mask = cv2.bitwise_and(dark_mask, cv2.bitwise_not(red_mask))
    dark_mask = cv2.morphologyEx(dark_mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=1)
    dark_mask = cv2.morphologyEx(
        dark_mask,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
        iterations=2,
    )

    search = dark_mask[:search_bottom, x0:x1]
    if search.size == 0:
        return _detect_probe_ball_cap_center(roi, axis_x)

    contours, _ = cv2.findContours(search, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates: list[Tuple[float, float, float, float]] = []
    roi_area = float(max(1, roi_h * roi_w))
    for c in contours:
        area = float(cv2.contourArea(c))
        if area < 12.0 or area > roi_area * 0.08:
            continue
        bx, by, bw, bh = cv2.boundingRect(c)
        if bw < 4 or bh < 4 or bw > roi_w * 0.28:
            continue
        aspect = max(float(bw), float(bh)) / max(1.0, min(float(bw), float(bh)))
        if aspect > 2.2:
            continue
        perimeter = float(cv2.arcLength(c, True))
        if perimeter <= 0:
            continue
        circularity = float(4.0 * np.pi * area / (perimeter * perimeter))
        if circularity < 0.32:
            continue
        (circle_x, circle_y), radius = cv2.minEnclosingCircle(c)
        # Use the enclosing circle / bbox center, not contour moments. Highlights and
        # the red crosshair can split the black ball and bias moments toward the top.
        cx = x0 + float((circle_x + bx + bw / 2.0) / 2.0)
        cy = float((circle_y + by + bh / 2.0) / 2.0)
        if cy > max_ball_y:
            continue
        axis_dx = abs(cx - axis_x)
        if axis_dx > max_axis_dx:
            continue
        compactness = area / max(1.0, float(bw * bh))
        height_bonus = 1.0 - min(1.0, cy / max(1.0, float(search_bottom)))
        size_bonus = min(1.0, radius / max(4.0, roi_w * 0.035))
        score = (
            circularity * 2.4
            + compactness * 1.6
            + size_bonus * 1.4
            + height_bonus * 0.8
            - axis_dx / max_axis_dx
        )
        candidates.append((score, cx, cy, area))

    if candidates:
        candidates.sort(key=lambda item: (item[0], item[3]), reverse=True)
        _, cx, cy, _area = candidates[0]
        return cx, cy

    blur = cv2.GaussianBlur(gray[:search_bottom, x0:x1], (7, 7), 1.4)
    min_r = max(3, int(min(roi_w, roi_h) * 0.012))
    max_r = max(min_r + 2, int(min(roi_w, roi_h) * 0.055))
    circles = cv2.HoughCircles(
        blur,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=max(12, min_r * 2),
        param1=90,
        param2=16,
        minRadius=min_r,
        maxRadius=max_r,
    )
    if circles is not None:
        circle_candidates: list[Tuple[float, float, float]] = []
        for cx, cy, radius in np.round(circles[0]).astype(float):
            gx = x0 + cx
            gy = cy
            if gy > max_ball_y:
                continue
            axis_dx = abs(gx - axis_x)
            if axis_dx > max_axis_dx:
                continue
            height_bonus = 1.0 - min(1.0, gy / max(1.0, float(search_bottom)))
            score = height_bonus * 2.2 + float(radius) * 0.15 - axis_dx / max_axis_dx
            circle_candidates.append((score, gx, gy))
        if circle_candidates:
            circle_candidates.sort(key=lambda item: (item[0], -item[2]), reverse=True)
            _, gx, gy = circle_candidates[0]
            return gx, gy

    return _detect_probe_ball_cap_center(roi, axis_x)


def _detect_ball_tip_at_top(
    roi: np.ndarray,
    red_x: Optional[float],
    red_y: Optional[float],
) -> Optional[Tuple[float, float]]:
    """兼容旧名：优先返回探针顶部圆球球心。"""
    return _detect_probe_sphere_center(roi, red_x, red_y)


def _resolve_vertical_sample_cy(
    sample_location: SampleLocation,
    *,
    alignment_center: str,
    roi_y1: int,
) -> float:
    """根据对中模式选择 Y 轴参考点（ROI 内像素坐标）。"""
    ix, iy, iw, ih = sample_location.bbox

    if alignment_center == "ball_top":
        if sample_location.method == "above_glue_middle":
            return float(sample_location.center_y - roi_y1)
        if sample_location.method == "dark_vertical_sample":
            # 竖直探针：球在 bbox 顶端，球心 ≈ 顶边 + 半宽（直径约等于上部宽度）
            ball_radius = max(8.0, float(iw) * 0.46)
            return float(iy - roi_y1 + ball_radius)
        return float(sample_location.center_y - roi_y1)

    if sample_location.method == "above_glue_middle":
        # 粉末细杆样品：仍用热熔胶/色带几何中心，避免误判一直下移
        return float(iy + ih / 2.0 - roi_y1)
    return float(sample_location.center_y - roi_y1)


def locate_zeiss_visual_sample(
    img: ImageLike,
    region: Tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
    debug_path: Optional[str] = None,
) -> Optional[SampleLocation]:
    """
    Locate the powder sample in the ZEISS visual-light camera region.

    Preferred signal is a colored glue/band region when present, because it can
    anchor sample localization while dark margins and metal reflections dominate the ROI.
    """
    bgr = _to_bgr(img)
    img_h, img_w = bgr.shape[:2]
    x1, y1, x2, y2 = _region_to_pixels(img_h, img_w, region)
    if x2 <= x1 or y2 <= y1:
        return None

    roi = bgr[y1:y2, x1:x2].copy()
    roi_h, roi_w = roi.shape[:2]
    if roi_h == 0 or roi_w == 0:
        return None

    prefix = _debug_prefix_from_path(debug_path)
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)

    red_cols, red_rows = _detect_red_cols_rows(roi)
    red_x = float(np.median(red_cols)) if len(red_cols) > 0 else None
    red_y = float(np.median(red_rows)) if len(red_rows) > 0 else None
    red_mask = np.zeros((roi_h, roi_w), dtype=np.uint8)
    if len(red_cols) > 0:
        red_mask[:, np.clip(red_cols, 0, roi_w - 1)] = 255
    if len(red_rows) > 0:
        red_mask[np.clip(red_rows, 0, roi_h - 1), :] = 255

    yellow_mask = cv2.inRange(
        hsv,
        np.array([6, 45, 45], dtype=np.uint8),
        np.array([42, 255, 255], dtype=np.uint8),
    )
    yellow_mask = cv2.bitwise_and(yellow_mask, cv2.bitwise_not(red_mask))
    yellow_mask = cv2.morphologyEx(yellow_mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=1)
    yellow_mask = cv2.morphologyEx(
        yellow_mask,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (7, 5)),
        iterations=1,
    )

    dark_threshold = min(135, max(55, int(np.quantile(gray, 0.32))))
    _, dark_mask = cv2.threshold(gray, dark_threshold, 255, cv2.THRESH_BINARY_INV)
    dark_mask = cv2.bitwise_and(dark_mask, cv2.bitwise_not(red_mask))
    dark_mask = cv2.medianBlur(dark_mask, 3)
    dark_mask = cv2.morphologyEx(dark_mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=1)

    roi_area = float(max(1, roi_h * roi_w))
    yellow_best = None
    yellow_best_score = -1.0
    contours, _ = cv2.findContours(yellow_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in contours:
        area = float(cv2.contourArea(c))
        if area < max(12.0, roi_area * 0.00005) or area > roi_area * 0.06:
            continue
        bx, by, bw, bh = cv2.boundingRect(c)
        if bx <= 1 or bx + bw >= roi_w - 1 or by <= 1 or by + bh >= roi_h - 1:
            continue
        aspect = bw / max(1.0, float(bh))
        # The real glue band can look like a very flat horizontal strip
        # when the crosshair cuts through it. Keep wide strips only if the
        # red-line proximity checks below also agree.
        if aspect < 0.20 or aspect > 12.0:
            continue
        cx = bx + bw / 2.0
        cy = by + bh / 2.0
        if red_x is not None:
            max_red_dx = max(18.0, roi_w * 0.12)
            red_dx = abs(cx - red_x)
            if red_dx > max_red_dx:
                continue
            x_bonus = 1.0 - min(1.0, red_dx / max_red_dx)
        else:
            x_bonus = 1.0 - min(1.0, abs(cx - roi_w / 2.0) / max(1.0, roi_w / 2.0))
        if red_y is not None and cy < red_y - max(8.0, roi_h * 0.03):
            continue

        below_y0 = min(roi_h - 1, by + bh)
        below_y1 = min(roi_h, by + bh + max(30, int(roi_h * 0.22)))
        x_band0 = max(0, int(round(cx - max(4, bw * 0.7))))
        x_band1 = min(roi_w, int(round(cx + max(4, bw * 0.7) + 1)))
        below_band = dark_mask[below_y0:below_y1, x_band0:x_band1]
        below_support = float(np.count_nonzero(below_band)) / max(1.0, float(below_band.size))

        saturation = float(np.mean(hsv[by : by + bh, bx : bx + bw, 1])) / 255.0
        y_bonus = 1.0
        if red_y is not None:
            y_bonus = 1.0 - min(1.0, max(0.0, abs(cy - (red_y + roi_h * 0.16))) / max(1.0, roi_h * 0.35))
        score = area * (1.0 + 2.4 * x_bonus + 0.8 * y_bonus + 1.2 * below_support + 0.4 * saturation)
        if score > yellow_best_score:
            yellow_best_score = score
            yellow_best = (bx, by, bw, bh, area)

    ann = roi.copy()
    location: Optional[SampleLocation] = None
    if yellow_best is not None:
        bx, by, bw, bh, area = yellow_best
        cx = bx + bw / 2.0
        cy = by + bh / 2.0
        top_x, top_y, local_bbox = _find_top_sample_point_above_band(
            dark_mask=dark_mask,
            red_x=red_x,
            band_cx=cx,
            band_top_y=by,
            band_width=bw,
        )
        top_y = float(np.clip(top_y + TOP_SAMPLE_POINT_Y_OFFSET_PX, 0, roi_h - 1))
        above_glue_y = float(np.clip(top_y + (by - top_y) * STEP4_ABOVE_GLUE_TARGET_RATIO, 0, roi_h - 1))
        lbx, lby, lbw, lbh = local_bbox
        # 绿色框标注“最上方样品局部框”
        bbox = (x1 + lbx, y1 + lby, lbw, lbh)
        confidence = min(1.0, 0.55 + area / max(1.0, roi_area * 0.01))
        location = SampleLocation(
            center_x=x1 + top_x,
            center_y=y1 + top_y,
            target_x=x1 + cx,
            target_y=y1 + above_glue_y,
            bbox=(x1 + bx, y1 + by, bw, bh),
            method="above_glue_middle",
            confidence=confidence,
            roi_bbox=(x1, y1, x2 - x1, y2 - y1),
        )
        cv2.rectangle(ann, (bx, by), (bx + bw, by + bh), (0, 255, 255), 2)
        cv2.rectangle(ann, (lbx, lby), (lbx + lbw, lby + lbh), (0, 255, 0), 1)
        cv2.circle(ann, (int(round(cx)), int(round(cy))), 4, (255, 0, 0), -1)
        cv2.drawMarker(ann, (int(round(cx)), int(round(above_glue_y))), (0, 0, 255), cv2.MARKER_CROSS, 18, 2)
        cv2.drawMarker(ann, (int(round(top_x)), int(round(top_y))), (0, 255, 0), cv2.MARKER_TRIANGLE_UP, 14, 2)

    if location is None:
        dark_mask2 = cv2.morphologyEx(
            dark_mask,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_RECT, (5, 15)),
            iterations=1,
        )
        contours, _ = cv2.findContours(dark_mask2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best = None
        best_score = -1.0
        axis_x = red_x if red_x is not None else roi_w / 2.0
        max_axis_dx = max(18.0, roi_w * 0.18)
        for c in contours:
            area = float(cv2.contourArea(c))
            if area < max(20.0, roi_area * 0.00008) or area > roi_area * 0.18:
                continue
            bx, by, bw, bh = cv2.boundingRect(c)
            if bx <= 1 or bx + bw >= roi_w - 1:
                continue
            if bh < max(15, roi_h * 0.04) or bw > roi_w * 0.22:
                continue
            aspect = bh / max(1.0, float(bw))
            if aspect < 1.2:
                continue
            cx = bx + bw / 2.0
            axis_dx = abs(cx - axis_x)
            if axis_dx > max_axis_dx:
                continue
            axis_bonus = 1.0 - min(1.0, axis_dx / max(1.0, max_axis_dx))
            score = area * (1.0 + 1.8 * axis_bonus + 0.25 * min(6.0, aspect))
            if score > best_score:
                best_score = score
                best = (bx, by, bw, bh, area)
        if best is not None:
            bx, by, bw, bh, area = best
            cx = bx + bw / 2.0
            cy = by + bh / 2.0
            target_y = by + bh * ROD_REFERENCE_OFFSET_UP
            confidence = min(0.78, 0.35 + area / max(1.0, roi_area * 0.02))
            location = SampleLocation(
                center_x=x1 + cx,
                center_y=y1 + cy,
                target_x=x1 + cx,
                target_y=y1 + target_y,
                bbox=(x1 + bx, y1 + by, bw, bh),
                method="dark_vertical_sample",
                confidence=confidence,
                roi_bbox=(x1, y1, x2 - x1, y2 - y1),
            )
            cv2.rectangle(ann, (bx, by), (bx + bw, by + bh), (0, 180, 255), 2)
            cv2.drawMarker(ann, (int(round(cx)), int(round(target_y))), (0, 0, 255), cv2.MARKER_CROSS, 18, 2)

    if prefix:
        try:
            cv2.imwrite(f"{prefix}_sample_roi.png", roi)
            cv2.imwrite(f"{prefix}_yellow_mask.png", yellow_mask)
            cv2.imwrite(f"{prefix}_dark_mask.png", dark_mask)
            if location is not None:
                rx, ry, rw, rh = location.bbox
                cv2.putText(
                    ann,
                    f"{location.method} conf={location.confidence:.2f}",
                    (6, 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.52,
                    (0, 255, 0),
                    1,
                )
                cv2.rectangle(ann, (rx - x1, ry - y1), (rx - x1 + rw, ry - y1 + rh), (0, 255, 0), 1)
            else:
                cv2.putText(ann, "sample: none", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 1)
            cv2.imwrite(f"{prefix}_sample_selected.png", ann)
        except Exception:
            pass

    return location


def _detect_faint_red_crosshair(roi: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """极淡红十字线兜底：单像素级红线在截图中很常见。"""
    roi_h, roi_w = roi.shape[:2]
    b = roi[:, :, 0].astype(np.int16)
    g = roi[:, :, 1].astype(np.int16)
    r = roi[:, :, 2].astype(np.int16)
    cx_lo = int(roi_w * 0.18)
    cx_hi = int(roi_w * 0.82)
    y_lo = int(roi_h * 0.08)
    y_hi = int(roi_h * 0.92)

    faint = (r - np.maximum(g, b)) >= 1
    faint[:, :cx_lo] = False
    faint[:, cx_hi:] = False
    faint[:y_lo, :] = False
    faint[y_hi:, :] = False

    min_row = max(3, int(roi_w * 0.02))
    min_col = max(3, int(roi_h * 0.02))
    red_rows = np.where(np.count_nonzero(faint, axis=1) >= min_row)[0]
    red_cols = np.where(np.count_nonzero(faint, axis=0) >= min_col)[0]
    return red_cols, red_rows


def _detect_red_cols_rows(roi: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    检测 ROI 内红色十字线像素，返回 (red_cols, red_rows)。
    先走固定 BGR 阈值；若失败，走通道差值兜底，提升不同亮度下的鲁棒性。
    行/列必须有足够投影覆盖才算十字线，避免竖线让每一行都被误判为红色横线。
    """
    _, dilated = _build_red_crosshair_masks(roi)
    roi_h, roi_w = roi.shape[:2]
    min_col_pixels = _red_line_span_threshold(roi_h)
    min_row_pixels = _red_line_span_threshold(roi_w)

    red_cols = np.where(np.count_nonzero(dilated > 0, axis=0) >= min_col_pixels)[0]
    red_rows = np.where(np.count_nonzero(dilated > 0, axis=1) >= min_row_pixels)[0]
    if len(red_cols) > 0 or len(red_rows) > 0:
        return red_cols, red_rows

    raw, _ = _build_red_crosshair_masks(roi)
    red_cols = np.where(np.count_nonzero(raw > 0, axis=0) >= min_col_pixels)[0]
    red_rows = np.where(np.count_nonzero(raw > 0, axis=1) >= min_row_pixels)[0]
    if len(red_cols) > 0 or len(red_rows) > 0:
        return red_cols, red_rows

    faint_cols, faint_rows = _detect_faint_red_crosshair(roi)
    return faint_cols, faint_rows


def _pick_crosshair_red_row(red_rows: np.ndarray, roi_h: int) -> float:
    """
    在多条红色水平线中选取十字线横线（靠近 ROI 垂直中心、线宽较细）。
    避免底部 UI 红条被 median 误选为参考线。
    """
    clusters = _cluster_red_indices(red_rows)
    if not clusters:
        return float(np.median(red_rows))
    center = roi_h / 2.0
    best_mid = float(np.median(red_rows))
    best_score = -1e18
    for start, end in clusters:
        mid = (start + end) / 2.0
        thickness = end - start + 1
        dist = abs(mid - center)
        score = -dist - 0.35 * max(0, thickness - 4)
        if score > best_score:
            best_score = score
            best_mid = mid
    return float(best_mid)


def _pick_crosshair_red_col(red_cols: np.ndarray, roi_w: int) -> float:
    """在多条红色竖线中选取十字线竖线（靠近 ROI 水平中心）。"""
    clusters = _cluster_red_indices(red_cols)
    if not clusters:
        return float(np.median(red_cols))
    center = roi_w / 2.0
    best_mid = float(np.median(red_cols))
    best_score = -1e18
    for start, end in clusters:
        mid = (start + end) / 2.0
        thickness = end - start + 1
        dist = abs(mid - center)
        score = -dist - 0.35 * max(0, thickness - 4)
        if score > best_score:
            best_score = score
            best_mid = mid
    return float(best_mid)


def _save_vertical_align_debug(
    roi: np.ndarray,
    save_debug_path: str,
    red_y: float,
    sample_cx: Optional[float],
    sample_cy: float,
    diff_px: float,
    side: str,
    detect_method: str,
    red_rows: np.ndarray,
) -> None:
    """保存第四步 Y 轴对中的 ROI 过程图（含十字线、样品参考点、判定结果）。"""
    try:
        root, ext = os.path.splitext(save_debug_path)
        os.makedirs(os.path.dirname(save_debug_path) or ".", exist_ok=True)
        cv2.imwrite(f"{root}_roi{ext or '.png'}", roi)

        ann = roi.copy()
        roi_h, roi_w = roi.shape[:2]
        for start, end in _cluster_red_indices(red_rows):
            mid = int(round((start + end) / 2.0))
            cv2.line(ann, (0, mid), (roi_w - 1, mid), (180, 80, 255), 1)
        ry = int(round(red_y))
        cv2.line(ann, (0, ry), (roi_w - 1, ry), (0, 0, 255), 2)
        sx = int(round(sample_cx if sample_cx is not None else roi_w / 2.0))
        sy = int(round(sample_cy))
        cv2.drawMarker(ann, (sx, sy), (0, 255, 0), cv2.MARKER_CROSS, 18, 2)
        cv2.arrowedLine(
            ann,
            (max(8, sx - 40), sy),
            (min(roi_w - 8, sx + 40), sy),
            (0, 255, 255),
            2,
            tipLength=0.25,
        )
        lines = [
            f"method={detect_method}",
            f"red_y={ry} sample_y={sy} diff={diff_px:.1f}px",
            f"side={side}",
        ]
        for i, text in enumerate(lines):
            cv2.putText(
                ann,
                text,
                (6, 22 + i * 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (0, 255, 0),
                1,
                cv2.LINE_AA,
            )
        cv2.imwrite(save_debug_path, ann)
    except Exception:
        pass


def _touches_edge(x: int, y: int, w: int, h: int, roi_h: int, roi_w: int, margin: int) -> bool:
    """轮廓边界框是否触及左/右边缘（左右有边框/长条，上下不排除）"""
    return x < margin or x + w > roi_w - margin


def _is_vertical_fullheight_strip(h: int, w: int, roi_h: int, roi_w: int) -> bool:
    """是否为上下贯穿的细长条（非样品）"""
    if h < 5 or w < 2:
        return False
    return h >= roi_h * ROD_SKIP_FULLHEIGHT_RATIO and h / w >= 5


def _detect_yellow_tape_bbox(
    roi: np.ndarray,
    roi_h: int,
    roi_w: int,
    debug_prefix: Optional[str] = None,
) -> Optional[Tuple[int, int, int, int]]:
    """
    检测 ROI 内色带/胶块参考区域，返回边界框 (x, y, w, h)（ROI 坐标）。
    """
    global _YELLOW_TAPE_LAST_CENTER
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    lower = np.array([YELLOW_TAPE_H_MIN, YELLOW_TAPE_S_MIN, YELLOW_TAPE_V_MIN], dtype=np.uint8)
    upper = np.array([YELLOW_TAPE_H_MAX, 255, 255], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower, upper)
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
    # 横向桥接：当红线把黄区切成左右两半时，优先把裂缝补上
    bridge_w = max(3, min(roi_w // 3, YELLOW_SPLIT_BRIDGE_WIDTH_PX))
    bridge_h = max(1, min(roi_h // 12, YELLOW_SPLIT_BRIDGE_HEIGHT_PX))
    bridge_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (bridge_w, bridge_h))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, bridge_kernel, iterations=1)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        _YELLOW_TAPE_LAST_CENTER = None
        if debug_prefix:
            try:
                cv2.imwrite(f"{debug_prefix}_yellow_roi.png", roi)
                cv2.imwrite(f"{debug_prefix}_yellow_mask.png", mask)
                ann = roi.copy()
                cv2.putText(ann, "yellow_tape: none", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 1)
                cv2.imwrite(f"{debug_prefix}_yellow_selected.png", ann)
            except Exception:
                pass
        return None

    roi_area = float(max(1, roi_h * roi_w))
    best = None
    best_score = -1.0
    last_center = _YELLOW_TAPE_LAST_CENTER
    for c in contours:
        area = float(cv2.contourArea(c))
        if area < roi_area * YELLOW_TAPE_MIN_AREA_RATIO:
            continue
        if area > roi_area * YELLOW_TAPE_MAX_AREA_RATIO:
            continue
        x, y, w, h = cv2.boundingRect(c)
        if _touches_edge(x, y, w, h, roi_h, roi_w, 2):
            continue
        # 色带通常比高更宽，并处于样品中上部
        aspect = w / max(1.0, float(h))
        if aspect < 0.5:
            continue
        center_x = x + w / 2.0
        center_y = y + h / 2.0
        pos_bonus = 1.0 - min(1.0, center_y / max(1.0, roi_h))  # 越靠上越加分
        score = area * (1.0 + 0.35 * pos_bonus)
        # 连续性加权：优先选择靠近上一帧色带中心的候选，减少左右跳选
        if last_center is not None:
            lx, ly = last_center
            dist = float(np.hypot(center_x - lx, center_y - ly))
            ref = max(YELLOW_TRACK_MIN_REF_PX, roi_w * YELLOW_TRACK_REF_RATIO)
            continuity_bonus = 1.0 - min(1.0, dist / max(1.0, ref))
            score *= (1.0 + YELLOW_TRACK_WEIGHT * continuity_bonus)
        if score > best_score:
            best_score = score
            best = (x, y, w, h)
    if best is not None:
        bx, by, bw, bh = best
        _YELLOW_TAPE_LAST_CENTER = (bx + bw / 2.0, by + bh / 2.0)
    else:
        _YELLOW_TAPE_LAST_CENTER = None
    if debug_prefix:
        try:
            cv2.imwrite(f"{debug_prefix}_yellow_roi.png", roi)
            cv2.imwrite(f"{debug_prefix}_yellow_mask.png", mask)
            ann = roi.copy()
            if best is not None:
                bx, by, bw, bh = best
                cv2.rectangle(ann, (bx, by), (bx + bw, by + bh), (0, 255, 255), 2)
                cv2.circle(ann, (int(round(bx + bw / 2.0)), int(round(by + bh / 2.0))), 4, (0, 255, 255), -1)
                cv2.putText(
                    ann,
                    f"yellow_tape bbox=({bx},{by},{bw},{bh})",
                    (6, 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.50,
                    (0, 255, 255),
                    1,
                )
            else:
                cv2.putText(ann, "yellow_tape: none", (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 1)
            cv2.imwrite(f"{debug_prefix}_yellow_selected.png", ann)
        except Exception:
            pass
    return best


def _detect_point_above_yellow_tape(
    roi: np.ndarray,
    roi_h: int,
    roi_w: int,
    tape_bbox: Tuple[int, int, int, int],
) -> Tuple[float, float]:
    """
    先取色带中心，再在其上方带状区域内找暗色样品点。
    返回 (sample_cx, sample_cy)；若上方未检出则退化为色带正上方固定偏移点。
    """
    tx, ty, tw, th = tape_bbox
    cx = tx + tw / 2.0
    base_y = float(max(0, ty - YELLOW_TAPE_SAMPLE_UP_PX))

    # 参考点采用色带中心正上方，再在 5x5 小窗口内细化到局部最暗位置（减小抖动）
    gray_full = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    half = max(1, YELLOW_POINT_PATCH_SIZE // 2)
    cx_i = int(round(cx))
    cy_i = int(round(base_y))
    x0 = max(0, cx_i - half)
    x1 = min(roi_w, cx_i + half + 1)
    y0 = max(0, cy_i - half)
    y1 = min(roi_h, cy_i + half + 1)
    if x1 <= x0 or y1 <= y0:
        return float(cx), float(base_y)

    patch = gray_full[y0:y1, x0:x1]
    # 取局部最暗像素中心（而不是单点），避免噪声跳变
    min_v = int(np.min(patch))
    ys, xs = np.where(patch <= min_v + 2)
    if len(xs) == 0:
        return float(cx), float(base_y)
    rx = float(x0 + np.mean(xs))
    ry = float(y0 + np.mean(ys))
    return rx, ry


def _detect_rod_sample(
    roi: np.ndarray, roi_h: int, roi_w: int
) -> Tuple[Optional[float], Optional[float], Optional[float], Optional[float]]:
    """
    检测细长杆状样品（深色毛细管/杆+金属底座）。

    流程：1) 提取封闭区域（轮廓） 2) 去除上下贯穿的部分 3) 选择面积最大的作为样品

    返回: (center_x, center_y, top_y, rod_height)
    - center_x: 杆的水平中心，用于与红色竖线对齐
    - top_y: 杆顶部 y 坐标
    - rod_height: 杆高度
    - 参考点 y = center_y - rod_height * ROD_REFERENCE_OFFSET_UP（几何中心往上偏 1/4）
    """
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    roi_area = roi_h * roi_w

    def _pick_best_bbox(mask: np.ndarray, edge_margin: int, min_area_ratio: float, max_area_ratio: float, max_width_ratio: float):
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best = None
        best_area = 0.0
        for c in contours:
            area = cv2.contourArea(c)
            if area < roi_area * min_area_ratio:
                continue
            if area > roi_area * max_area_ratio:
                continue
            x, y, w, h = cv2.boundingRect(c)
            if w > roi_w * max_width_ratio:
                continue
            if _is_vertical_fullheight_strip(h, w, roi_h, roi_w):
                continue
            if _touches_edge(x, y, w, h, roi_h, roi_w, edge_margin):
                continue
            if area > best_area:
                best_area = area
                best = (x, y, w, h)
        return best

    # 第一轮：严格阈值，优先命中典型暗色杆
    _, dark_mask = cv2.threshold(gray, ROD_THRESHOLD, 255, cv2.THRESH_BINARY_INV)
    best = _pick_best_bbox(
        mask=dark_mask,
        edge_margin=ROD_EDGE_MARGIN,
        min_area_ratio=0.005,
        max_area_ratio=ROD_MAX_AREA_RATIO,
        max_width_ratio=ROD_MAX_WIDTH_RATIO,
    )
    # 第二轮：放宽阈值与约束，处理曝光变化/对比度偏低时的漏检
    if best is None:
        _, dark_mask2 = cv2.threshold(gray, 120, 255, cv2.THRESH_BINARY_INV)
        best = _pick_best_bbox(
            mask=dark_mask2,
            edge_margin=2,
            min_area_ratio=0.003,
            max_area_ratio=0.50,
            max_width_ratio=0.80,
        )
    if best is None:
        return None, None, None, None

    x, y, w, h = best
    center_x = x + w / 2.0
    center_y = y + h / 2.0
    top_y = float(y)
    rod_height = float(h)
    return center_x, center_y, top_y, rod_height


def detect_rod_sample_contour(
    img: ImageLike,
    region: Tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
    is_binary: bool = False,
) -> Optional[Tuple[np.ndarray, Tuple[int, int, int, int]]]:
    """
    检测样品轮廓，用于绘制。返回 (contour, (x,y,w,h)) 或 None。
    contour 为像素坐标，需加上 (x1,y1) 偏移。
    """
    bgr = _to_bgr(img)
    img_h, img_w = bgr.shape[:2]
    left, top, right, bottom = region
    x1, y1 = int(left * img_w), int(top * img_h)
    x2, y2 = int(right * img_w), int(bottom * img_h)
    roi = bgr[y1:y2, x1:x2]
    roi_h, roi_w = roi.shape[:2]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    if is_binary:
        _, dark_mask = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
    else:
        _, dark_mask = cv2.threshold(gray, ROD_THRESHOLD, 255, cv2.THRESH_BINARY_INV)
    contours, _ = cv2.findContours(dark_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best_c = None
    best_area = 0
    roi_area = roi_h * roi_w
    for c in contours:
        area = cv2.contourArea(c)
        if area < roi_area * 0.005:
            continue
        if area > roi_area * ROD_MAX_AREA_RATIO:
            continue
        bx, by, bw, bh = cv2.boundingRect(c)
        if bw > roi_w * ROD_MAX_WIDTH_RATIO:
            continue
        if _is_vertical_fullheight_strip(bh, bw, roi_h, roi_w):
            continue
        if _touches_edge(bx, by, bw, bh, roi_h, roi_w, ROD_EDGE_MARGIN):
            continue
        if area > best_area:
            best_area = area
            best_c = c
    # 若未检测到，放宽条件再试一次（阈值 140、边缘 2）
    if best_c is None and not is_binary:
        _, dark_mask = cv2.threshold(gray, 140, 255, cv2.THRESH_BINARY_INV)
        contours2, _ = cv2.findContours(dark_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best_area2 = 0
        for c in contours2:
            area = cv2.contourArea(c)
            if area < roi_area * 0.003:
                continue
            if area > roi_area * 0.5:
                continue
            bx, by, bw, bh = cv2.boundingRect(c)
            if bw > roi_w * 0.8:
                continue
            if _is_vertical_fullheight_strip(bh, bw, roi_h, roi_w):
                continue
            if _touches_edge(bx, by, bw, bh, roi_h, roi_w, 2):
                continue
            if area > best_area2:
                best_area2 = area
                best_c = c
    if best_c is None:
        return None
    bx, by, bw, bh = cv2.boundingRect(best_c)
    # 将轮廓坐标转换到全图
    contour_global = (best_c + np.array([x1, y1])).astype(np.int32)
    return (contour_global, (x1 + bx, y1 + by, bw, bh))


def detect_rod_sample_bbox(
    img: ImageLike,
    region: Tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
    is_binary: bool = False,
) -> Optional[Tuple[int, int, int, int]]:
    """
    检测样品边界框，用于调试/可视化。返回 (x, y, w, h) 像素坐标，None 表示未检测到。
    is_binary: True 表示输入已是二值图（白=样品），否则为原图（暗=样品）
    """
    bgr = _to_bgr(img)
    img_h, img_w = bgr.shape[:2]
    left, top, right, bottom = region
    x1, y1 = int(left * img_w), int(top * img_h)
    x2, y2 = int(right * img_w), int(bottom * img_h)
    roi = bgr[y1:y2, x1:x2]
    roi_h, roi_w = roi.shape[:2]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    if is_binary:
        _, dark_mask = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)  # 白=样品
    else:
        _, dark_mask = cv2.threshold(gray, 100, 255, cv2.THRESH_BINARY_INV)  # 暗=样品
    contours, _ = cv2.findContours(dark_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = None
    best_area = 0
    roi_area = roi_h * roi_w
    for c in contours:
        area = cv2.contourArea(c)
        if area < roi_area * 0.005:
            continue
        if area > roi_area * ROD_MAX_AREA_RATIO:
            continue
        bx, by, bw, bh = cv2.boundingRect(c)
        if bw > roi_w * ROD_MAX_WIDTH_RATIO:
            continue
        if _is_vertical_fullheight_strip(bh, bw, roi_h, roi_w):
            continue
        if _touches_edge(bx, by, bw, bh, roi_h, roi_w, ROD_EDGE_MARGIN):
            continue
        if area > best_area:
            best_area = area
            best = (bx, by, bw, bh)
    if best is None:
        return None
    bx, by, bw, bh = best
    return (x1 + bx, y1 + by, bw, bh)


def _mask_zeiss_projection_ui(bgr: np.ndarray) -> np.ndarray:
    """Mask red/blue scout UI overlays; return boolean mask (True = UI pixel)."""
    b, g, r = cv2.split(bgr)
    red_ui = (r > 180) & (r > g + 40) & (r > b + 40)
    blue_ui = (b > 150) & (b > r + 30) & (b > g + 10)
    ui = (red_ui | blue_ui).astype(np.uint8) * 255
    ui = cv2.dilate(ui, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)), iterations=2)
    return ui > 0


def _preprocess_projection_gray(
    bgr: np.ndarray, ui_mask: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (gray_with_ui_filled, CLAHE-enhanced flattened gray)."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    valid = ~ui_mask
    bg = float(np.median(gray[valid])) if np.any(valid) else float(np.median(gray))
    gray = gray.copy()
    gray[ui_mask] = bg
    gray_u8 = np.clip(gray, 0, 255).astype(np.uint8)
    blur_bg = cv2.GaussianBlur(gray_u8, (0, 0), sigmaX=35, sigmaY=35)
    flat = cv2.normalize(cv2.subtract(gray_u8, blur_bg), None, 0, 255, cv2.NORM_MINMAX)
    enh = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8)).apply(flat)
    return gray_u8, enh


def _projection_x_bounds(
    enh: np.ndarray,
    ui_mask: np.ndarray,
    img_w: int,
    center_x: float,
) -> Tuple[int, int]:
    """Estimate horizontal bounds of the vertical rod via column dark-valley search."""
    h, w = enh.shape[:2]
    y0, y1 = int(h * 0.12), int(h * 0.92)
    band = enh[y0:y1, :].astype(np.float32)
    ui_band = ui_mask[y0:y1, :]
    band_work = band.copy()
    band_work[ui_band] = np.nan
    fallback_col = enh.mean(axis=0).astype(np.float32)
    col_count = np.sum(~np.isnan(band_work), axis=0)
    col_sum = np.nansum(band_work, axis=0)
    col_mean = np.divide(col_sum, col_count, out=fallback_col.copy(), where=col_count > 0)
    col_s = np.convolve(col_mean, np.ones(21, dtype=np.float32) / 21.0, mode="same")

    win = int(w * 0.28)
    lo = max(0, int(center_x) - win)
    hi = min(w, int(center_x) + win)
    sub = col_s[lo:hi]
    center_rel = int(center_x) - lo
    patch_lo = max(0, center_rel - 80)
    patch_hi = min(len(sub), center_rel + 80)
    patch = sub[patch_lo:patch_hi]
    x_min_rel = patch_lo + int(np.argmin(patch))
    x_center = lo + x_min_rel
    dark_val = sub[x_min_rel]
    thresh = dark_val + 0.42 * (float(np.percentile(sub, 75)) - dark_val)

    left = x_center
    while left > lo and col_s[left] < thresh:
        left -= 1
    right = x_center
    while right < hi - 1 and col_s[right] < thresh:
        right += 1
    return max(0, left - 4), min(img_w - 1, right + 4)


def _projection_y_bounds(
    gray: np.ndarray,
    enh: np.ndarray,
    ui_mask: np.ndarray,
    x_left: int,
    x_right: int,
) -> Tuple[int, int]:
    """Estimate vertical extent: top from adaptive contour, bottom from gray row valley."""
    h = gray.shape[0]
    roi_enh = enh[:, x_left : x_right + 1]
    roi_ui = ui_mask[:, x_left : x_right + 1]
    roi_gray = gray[:, x_left : x_right + 1].astype(np.float32)

    ad = cv2.adaptiveThreshold(
        roi_enh, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 41, 2
    )
    ad[roi_ui] = 0
    vk = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 15))
    ad = cv2.morphologyEx(ad, cv2.MORPH_CLOSE, vk, iterations=1)

    y_top: Optional[int] = None
    contours, _ = cv2.findContours(ad, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in contours:
        area = cv2.contourArea(c)
        if area < 250:
            continue
        _x, y, bw, bh = cv2.boundingRect(c)
        if bh < 40 or bw < 8:
            continue
        if bh / max(bw, 1) < 1.2:
            continue
        if y < int(h * 0.10):
            continue
        if y_top is None or y < y_top:
            y_top = int(y)

    roi_gray_work = roi_gray.copy()
    roi_gray_work[roi_ui] = np.nan
    row_count = np.sum(~np.isnan(roi_gray_work), axis=1)
    row_sum = np.nansum(roi_gray_work, axis=1)
    row_fallback = roi_gray.mean(axis=1)
    row_med = np.divide(row_sum, row_count, out=row_fallback.copy(), where=row_count > 0)
    row_s = np.convolve(row_med, np.ones(9) / 9.0, mode="same")
    bg_est = float(np.percentile(row_s[int(h * 0.05) : int(h * 0.25)], 75))
    rod = row_s < (bg_est - 8.0)
    rod[: int(h * 0.08)] = False
    idx = np.where(rod)[0]
    y_bot = int(h * 0.95)
    if len(idx) >= 20:
        merged: list[Tuple[int, int]] = []
        start = int(idx[0])
        prev = start
        for i in idx[1:]:
            i = int(i)
            if i - prev <= 25:
                prev = i
            else:
                merged.append((start, prev))
                start = prev = i
        merged.append((start, prev))
        bottom = [m for m in merged if m[1] >= h * 0.88 and (m[1] - m[0]) >= 40]
        if bottom:
            y_bot = max(e for _, e in bottom)

    if y_top is None:
        y_top = int(h * 0.15)
    if y_bot <= y_top:
        y_bot = min(h - 1, y_top + max(40, int(h * 0.5)))
    return y_top, y_bot


def detect_zeiss_projection_sample(
    img: ImageLike,
    region: Tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
) -> Optional[ProjectionSampleLocation]:
    """
    在 ZEISS X 射线 scout 投影图中检测居中竖直样品（毛细管/杆）。

    流程：掩膜红蓝 UI → 背景展平 + CLAHE → 列投影定宽 → 自适应阈值 + 行中值定高。
    返回全图像素坐标，未检出时返回 None。
    """
    bgr = _to_bgr(img)
    img_h, img_w = bgr.shape[:2]
    x1, y1, x2, y2 = _region_to_pixels(img_h, img_w, region)
    roi = bgr[y1:y2, x1:x2]
    roi_h, roi_w = roi.shape[:2]
    if roi_h < 20 or roi_w < 20:
        return None

    ui_mask = _mask_zeiss_projection_ui(roi)
    gray, enh = _preprocess_projection_gray(roi, ui_mask)
    center_x = roi_w / 2.0
    x_left, x_right = _projection_x_bounds(enh, ui_mask, roi_w, center_x)
    y_top, y_bot = _projection_y_bounds(gray, enh, ui_mask, x_left, x_right)

    bw = x_right - x_left + 1
    bh = y_bot - y_top + 1
    if bw < 8 or bh < 40:
        return None
    if bw > roi_w * 0.45:
        return None

    gx = x1 + x_left
    gy = y_top + y1
    center_x_g = gx + bw / 2.0
    center_y_g = gy + bh / 2.0
    aspect = bh / max(bw, 1)
    area_ratio = (bw * bh) / max(1, roi_h * roi_w)
    dist = abs(center_x_g - (x1 + roi_w / 2.0))
    confidence = float(
        min(aspect, 8.0) * min(area_ratio * 20.0, 1.0) / (1.0 + dist * 0.02)
    )
    confidence = float(np.clip(confidence, 0.0, 1.0))

    return ProjectionSampleLocation(
        center_x=center_x_g,
        center_y=center_y_g,
        bbox=(gx, gy, bw, bh),
        confidence=confidence,
        method="projection_column_adaptive",
    )


def detect_projection_sphere_top(
    img: ImageLike,
    region: Tuple[float, float, float, float],
) -> Optional[ProjectionSampleLocation]:
    """
    Side View X 射线投影：检测上部探针/样品圆球球心（全图像素坐标）。

    探针在投影中表现为 ROI 上部的紧凑暗圆斑；夹具/底座在下方且更细长，
    不应作为点击目标。
    """
    bgr = _to_bgr(img)
    img_h, img_w = bgr.shape[:2]
    x1, y1, x2, y2 = _region_to_pixels(img_h, img_w, region)
    roi = bgr[y1:y2, x1:x2]
    roi_h, roi_w = roi.shape[:2]
    if roi_h < 24 or roi_w < 24:
        return None

    axis_x = roi_w / 2.0
    ui_mask = _mask_zeiss_projection_ui(roi)
    _, enh = _preprocess_projection_gray(roi, ui_mask)
    enh_bgr = cv2.cvtColor(enh, cv2.COLOR_GRAY2BGR)

    best_center: Optional[Tuple[float, float]] = None
    for probe_img in (roi, enh_bgr):
        center = _detect_probe_sphere_center(probe_img, axis_x, None)
        if center is None:
            continue
        cx_roi, cy_roi = center
        if cy_roi <= roi_h * 0.50:
            best_center = center
            break

    if best_center is None:
        return None

    cx_roi, cy_roi = best_center
    radius = max(10, int(min(roi_w, roi_h) * 0.028))
    bx = int(np.clip(cx_roi - radius, 0, roi_w - 1))
    by = int(np.clip(cy_roi - radius, 0, roi_h - 1))
    bw = int(min(radius * 2, roi_w - bx))
    bh = int(min(radius * 2, roi_h - by))

    rel_y = cy_roi / max(1.0, float(roi_h))
    confidence = float(np.clip(0.55 + (0.50 - rel_y) * 0.6, 0.45, 0.95))

    return ProjectionSampleLocation(
        center_x=x1 + cx_roi,
        center_y=y1 + cy_roi,
        bbox=(x1 + bx, y1 + by, bw, bh),
        confidence=confidence,
        method="projection_sphere_top",
    )


def draw_projection_sample_detection(
    img: ImageLike,
    location: ProjectionSampleLocation,
) -> np.ndarray:
    """Draw bbox and center on a copy of the image."""
    bgr = _to_bgr(img).copy()
    x, y, w, h = location.bbox
    cv2.rectangle(bgr, (x, y), (x + w, y + h), (0, 255, 0), 2)
    cv2.circle(bgr, (int(location.center_x), int(location.center_y)), 5, (0, 255, 255), -1)
    label = f"sample ({location.confidence:.2f})"
    cv2.putText(
        bgr, label, (x, max(20, y - 8)),
        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2,
    )
    return bgr


def _detect_stage_center(roi: np.ndarray, roi_h: int, roi_w: int) -> Tuple[Optional[float], Optional[float]]:
    """
    取物品台中心：在靠下的水平行上找连成一片的黑色区域，取其中心。

    策略：取图像下方（黑色底座处）若干行，每行找连续黑色像素段，
    取最长段的中心；多行取中位数以提高鲁棒性。
    """
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    _, dark_mask = cv2.threshold(gray, 80, 255, cv2.THRESH_BINARY_INV)

    # 取靠下的行：从 70% 高度到底部
    row_start = int(roi_h * 0.70)
    row_end = roi_h
    centers = []

    for y in range(row_start, row_end, max(1, (row_end - row_start) // 5)):
        row = dark_mask[y, :]
        dark_cols = np.where(row > 0)[0]
        if len(dark_cols) < 3:
            continue

        # 找最长连续黑色段
        gaps = np.diff(dark_cols) > 1
        run_starts = np.concatenate(([0], np.where(gaps)[0] + 1))
        run_ends = np.concatenate((np.where(gaps)[0] + 1, [len(dark_cols)]))

        best_left, best_right = dark_cols[0], dark_cols[-1]
        best_len = 0
        for s, e in zip(run_starts, run_ends):
            seg = dark_cols[s:e]
            if len(seg) > best_len:
                best_len = len(seg)
                best_left, best_right = seg[0], seg[-1]

        cx = (best_left + best_right) / 2.0
        centers.append((cx, float(y)))

    if not centers:
        return None, None

    cx = float(np.median([c[0] for c in centers]))
    cy = float(np.median([c[1] for c in centers]))
    return cx, cy


def _detect_anchor_by_template(
    roi: np.ndarray,
    template_path: str,
    match_threshold: float = 0.65,
) -> Tuple[Optional[float], Optional[float]]:
    """
    在 ROI 内做模板匹配，返回模板中心点 (x, y)（ROI 坐标）。
    若模板不存在/匹配失败则返回 (None, None)。
    """
    if not template_path or not os.path.exists(template_path):
        return None, None
    tmpl = cv2.imread(template_path, cv2.IMREAD_COLOR)
    if tmpl is None:
        return None, None

    roi_h, roi_w = roi.shape[:2]
    roi_gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    tmpl_gray_raw = cv2.cvtColor(tmpl, cv2.COLOR_BGR2GRAY)

    # 多尺度匹配：适配不同放大倍率/分辨率
    scales = [0.35, 0.45, 0.55, 0.70, 0.85, 1.00, 1.20, 1.40]
    best_score = -1.0
    best_loc = None
    best_wh = None

    for s in scales:
        tw = max(2, int(tmpl_gray_raw.shape[1] * s))
        th = max(2, int(tmpl_gray_raw.shape[0] * s))
        if th > roi_h or tw > roi_w:
            continue
        tmpl_gray = cv2.resize(tmpl_gray_raw, (tw, th), interpolation=cv2.INTER_AREA if s < 1.0 else cv2.INTER_LINEAR)
        score_map = cv2.matchTemplate(roi_gray, tmpl_gray, cv2.TM_CCOEFF_NORMED)
        _, max_val, _, max_loc = cv2.minMaxLoc(score_map)
        if max_val > best_score:
            best_score = float(max_val)
            best_loc = max_loc
            best_wh = (tw, th)

    if best_loc is None or best_wh is None:
        return None, None

    # 兜底策略：首轮未达阈值时，自动降低阈值重试（避免轻微亮度/尺度变化导致漏检）
    fallback_threshold = max(0.45, match_threshold - 0.10)
    if best_score < match_threshold and best_score < fallback_threshold:
        return None, None

    x, y = best_loc
    tw, th = best_wh
    return x + tw / 2.0, y + th / 2.0


def _to_bgr(img: ImageLike) -> np.ndarray:
    if isinstance(img, Image.Image):
        arr = np.array(img)
        return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    if isinstance(img, np.ndarray):
        return img if len(img.shape) == 3 else cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    raise TypeError(f"Unsupported image type: {type(img)}")


def get_red_crosshair_position(
    img: ImageLike,
    region: Tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
) -> Optional[Tuple[float, float]]:
    """
    检测红色十字线交汇处位置。返回 (red_x, red_y) 像素坐标（相对于 region 裁剪后的 roi），
    或 None（未检测到红线时）。
    """
    bgr = _to_bgr(img)
    h, w = bgr.shape[:2]
    left, top, right, bottom = region
    x1, y1 = int(left * w), int(top * h)
    x2, y2 = int(right * w), int(bottom * h)
    roi = bgr[y1:y2, x1:x2]
    roi_h, roi_w = roi.shape[:2]
    if roi_h == 0 or roi_w == 0:
        return None
    red_cols, red_rows = _detect_red_cols_rows(roi)
    if len(red_cols) == 0 or len(red_rows) == 0:
        return None
    red_x = float(np.median(red_cols))
    red_y = float(np.median(red_rows))
    return (red_x, red_y)


def get_sample_center_position(
    img: ImageLike,
    region: Tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
    sample_type: str = "rod",
    is_binary: bool = False,
) -> Optional[Tuple[float, float]]:
    """
    检测样品几何中心位置。返回 (center_x, center_y) 全图像素坐标，或 None（未检测到样品时）。
    使用与 detect_rod_sample_contour 相同的算法（与 image2_sample_bbox 绿色轮廓一致）。
    sample_type: "rod" 细长杆状样品
    is_binary: True 表示输入已是二值图（白=样品）
    """
    if sample_type == "rod":
        result = detect_rod_sample_contour(img, region=region, is_binary=is_binary)
        if result is None:
            return None
        _, (x, y, w, h) = result
        return (x + w / 2.0, y + h / 2.0)
    return None


def check_sample_vs_red_line(
    img: ImageLike,
    region: Tuple[float, float, float, float],
    tolerance_px: float = 8.0,
    save_debug_path: Optional[str] = None,
    sample_type: str = "rod",
) -> Optional[AlignmentResult]:
    """
    判断样品是否与红色竖线重合。

    参数:
        img: PIL Image 或 numpy 数组
        region: 检测区域 (left, top, right, bottom) 归一化坐标
        tolerance_px: 对齐容差（像素）
        save_debug_path: 调试图保存路径，None 则不保存
        sample_type: "rod" 细长杆状样品（深色毛细管），"stage" 物品台底座

    返回:
        AlignmentResult 或 None（未检测到红线/样品时）
    """
    bgr = _to_bgr(img)
    h, w = bgr.shape[:2]
    left, top, right, bottom = region
    x1, y1 = int(left * w), int(top * h)
    x2, y2 = int(right * w), int(bottom * h)
    roi = bgr[y1:y2, x1:x2]
    roi_h, roi_w = roi.shape[:2]
    if roi_h == 0 or roi_w == 0:
        return None

    # 检测红色竖线：BGR 中红色为 [0,0,200]~[80,80,255]
    red_cols, _ = _detect_red_cols_rows(roi)
    if len(red_cols) == 0:
        if save_debug_path:
            cv2.imwrite(save_debug_path, roi)
        return None
    red_x = float(np.median(red_cols))
    if sample_type == "rod":
        yellow_debug_prefix = save_debug_path.replace(".png", "") if save_debug_path else None
        tape_bbox = _detect_yellow_tape_bbox(roi, roi_h, roi_w, debug_prefix=yellow_debug_prefix)
        if tape_bbox is not None:
            tx, _, tw, _ = tape_bbox
            # 水平对中只用色带中心 x，避免“上方区域”噪声导致左右来回调
            sample_cx = tx + tw / 2.0
        else:
            sample_location = locate_zeiss_visual_sample(img, region=region, debug_path=save_debug_path)
            if sample_location is not None and sample_location.confidence >= 0.45:
                sample_cx = sample_location.center_x - x1
            else:
                sample_cx, _, _, _ = _detect_rod_sample(roi, roi_h, roi_w)
    else:
        sample_cx, _ = _detect_stage_center(roi, roi_h, roi_w)
    if sample_cx is None:
        if save_debug_path:
            cv2.imwrite(save_debug_path, roi)
        return None

    diff_px = sample_cx - red_x
    if abs(diff_px) <= tolerance_px:
        return AlignmentResult(side="aligned", move_amount_px=0.0)
    if diff_px < 0:
        return AlignmentResult(side="left", move_amount_px=abs(diff_px))
    return AlignmentResult(side="right", move_amount_px=abs(diff_px))


def check_sample_vs_red_line_vertical(
    img: ImageLike,
    region: Tuple[float, float, float, float],
    tolerance_px: float = 8.0,
    sample_type: str = "rod",
    anchor_template_path: Optional[str] = None,
    sample_offset_up_px: Optional[float] = None,
    template_match_threshold: float = 0.65,
    save_debug_path: Optional[str] = None,
    alignment_center: str = "auto",
) -> Optional[VerticalAlignmentResult]:
    """
    判断样品是否与红色横线（十字线水平线）重合。

    参数:
        img: PIL Image 或 numpy 数组
        region: 检测区域 (left, top, right, bottom) 归一化坐标
        tolerance_px: 对齐容差（像素）
        sample_type: "rod" 细长杆状样品，参考点为几何中心往上偏移；"stage" 物品台中心
        anchor_template_path: 可选，模板图路径。提供后优先使用模板匹配得到基准物中心。
        sample_offset_up_px: 可选，样品目标点相对于模板中心向上偏移的像素距离。
        template_match_threshold: 模板匹配阈值（0~1）

    返回:
        VerticalAlignmentResult 或 None（未检测到红线/样品时）
    """
    bgr = _to_bgr(img)
    h, w = bgr.shape[:2]
    left, top, right, bottom = region
    x1, y1 = int(left * w), int(top * h)
    x2, y2 = int(right * w), int(bottom * h)
    roi = bgr[y1:y2, x1:x2]
    roi_h, roi_w = roi.shape[:2]
    if roi_h == 0 or roi_w == 0:
        return None

    red_cols, red_rows = _detect_red_cols_rows(roi)
    if len(red_rows) == 0:
        if save_debug_path:
            os.makedirs(os.path.dirname(save_debug_path), exist_ok=True)
            cv2.imwrite(save_debug_path, roi)
        return None
    red_y = _pick_crosshair_red_row(red_rows, roi_h)
    red_x = _pick_crosshair_red_col(red_cols, roi_w) if len(red_cols) > 0 else None

    detect_method = sample_type
    sample_cx: Optional[float] = None
    sample_cy: Optional[float] = None
    if sample_type == "rod":
        debug_prefix = None
        if save_debug_path:
            debug_prefix, _ = os.path.splitext(save_debug_path)

        # 探针/球头：优先用顶部圆球球心，避免误用杆身中段或球杆连接处
        if alignment_center in {"ball_top", "auto"}:
            sphere = _detect_probe_sphere_center(roi, red_x, red_y)
            if sphere is not None:
                sample_cx, sample_cy = sphere
                if sample_cy <= roi_h * 0.62:
                    detect_method = "probe_sphere_center"
                    if alignment_center == "auto":
                        detect_method = "probe_sphere_center_auto"
                else:
                    sample_cx, sample_cy = None, None

        if sample_cy is None and alignment_center in {"ball_top", "auto"}:
            cap = _detect_probe_ball_cap_center(roi, red_x)
            if cap is not None:
                sample_cx, sample_cy = cap
                detect_method = "probe_ball_cap"

        if sample_cy is None:
            sample_location = locate_zeiss_visual_sample(img, region=region, debug_path=debug_prefix)
            if sample_location is not None and sample_location.confidence >= 0.45:
                sample_cx = sample_location.target_x - x1
                effective_center = alignment_center
                if alignment_center == "auto" and sample_location.method == "dark_vertical_sample":
                    _, _, _, ih = sample_location.bbox
                    ih = max(1, int(ih))
                    if ih >= max(40, int(roi_h * 0.18)):
                        effective_center = "ball_top"
                sample_cy = _resolve_vertical_sample_cy(
                    sample_location,
                    alignment_center=effective_center,
                    roi_y1=y1,
                )
                detect_method = sample_location.method
                if effective_center == "ball_top":
                    detect_method = (
                        "probe_ball_top"
                        if sample_location.method == "above_glue_middle"
                        else "probe_vertical_top"
                    )
        if sample_cy is None and alignment_center == "ball_top":
            ball = _detect_ball_tip_at_top(roi, red_x, red_y)
            if ball is not None:
                sample_cx, sample_cy = ball
                detect_method = "probe_ball_tip"
        if sample_cy is None and alignment_center == "ball_top":
            if save_debug_path:
                os.makedirs(os.path.dirname(save_debug_path), exist_ok=True)
                cv2.imwrite(save_debug_path, roi)
            return None
        if sample_cy is None and anchor_template_path and sample_offset_up_px is not None:
            anchor_x, anchor_y = _detect_anchor_by_template(
                roi=roi,
                template_path=anchor_template_path,
                match_threshold=template_match_threshold,
            )
            if anchor_x is not None and anchor_y is not None:
                sample_cx = anchor_x
                sample_cy = anchor_y - float(sample_offset_up_px)
            else:
                sample_cx, center_y, rod_top_y, rod_height = _detect_rod_sample(roi, roi_h, roi_w)
                if rod_top_y is None or rod_height is None or rod_height < 5:
                    return None
                sample_cy = center_y - rod_height * ROD_REFERENCE_OFFSET_UP
        elif sample_cy is None:
            sample_cx, center_y, rod_top_y, rod_height = _detect_rod_sample(roi, roi_h, roi_w)
            if rod_top_y is None or rod_height is None or rod_height < 5:
                return None
            sample_cy = center_y - rod_height * ROD_REFERENCE_OFFSET_UP
    else:
        sample_cx, sample_cy = _detect_stage_center(roi, roi_h, roi_w)
    if sample_cy is None:
        if save_debug_path:
            os.makedirs(os.path.dirname(save_debug_path), exist_ok=True)
            cv2.imwrite(save_debug_path, roi)
        return None

    diff_px = sample_cy - red_y
    if abs(diff_px) <= tolerance_px:
        side = "aligned"
    elif diff_px > 0:
        side = "up"
    else:
        side = "down"

    if save_debug_path:
        _save_vertical_align_debug(
            roi=roi,
            save_debug_path=save_debug_path,
            red_y=red_y,
            sample_cx=sample_cx,
            sample_cy=sample_cy,
            diff_px=diff_px,
            side=side,
            detect_method=detect_method,
            red_rows=red_rows,
        )

    if side == "aligned":
        return VerticalAlignmentResult(side="aligned", move_amount_px=0.0)
    if side == "up":
        return VerticalAlignmentResult(side="up", move_amount_px=abs(diff_px))
    return VerticalAlignmentResult(side="down", move_amount_px=abs(diff_px))


def process_alignment_image(
    img: ImageLike,
    region: Tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
    tolerance_px: float = 8.0,
    output_path: Optional[str] = None,
    sample_type: str = "rod",
) -> Tuple[Optional[AlignmentResult], np.ndarray]:
    """
    对单张图像进行对齐检测，并在图像上绘制检测结果（红线、样品中心、标注）。

    参数:
        img: PIL Image 或 numpy 数组
        region: 检测区域 (left, top, right, bottom) 归一化坐标
        tolerance_px: 对齐容差（像素）
        output_path: 标注图保存路径，None 则不保存
        sample_type: "rod" 细长杆状样品，"stage" 物品台底座

    返回:
        (AlignmentResult 或 None, 标注后的 BGR 图像)
    """
    bgr = _to_bgr(img)
    h, w = bgr.shape[:2]
    left, top, right, bottom = region
    x1, y1 = int(left * w), int(top * h)
    x2, y2 = int(right * w), int(bottom * h)
    roi = bgr[y1:y2, x1:x2].copy()
    roi_h, roi_w = roi.shape[:2]
    if roi_h == 0 or roi_w == 0:
        return None, bgr

    # 检测红色竖线
    red_lower = np.array([0, 0, 180])
    red_upper = np.array([100, 100, 255])
    red_mask = cv2.inRange(roi, red_lower, red_upper)
    red_cols = np.where(np.any(red_mask > 0, axis=0))[0]
    red_x = float(np.median(red_cols)) if len(red_cols) > 0 else None

    if sample_type == "rod":
        tape_bbox = _detect_yellow_tape_bbox(roi, roi_h, roi_w)
        if tape_bbox is not None:
            tx, ty, tw, th = tape_bbox
            sample_cx = tx + tw / 2.0
            sample_cy = ty + th / 2.0
            cv2.rectangle(roi, (tx, ty), (tx + tw, ty + th), (0, 255, 255), 2)
        else:
            sample_cx, center_y, rod_top_y, rod_height = _detect_rod_sample(roi, roi_h, roi_w)
            if sample_cx is not None and center_y is not None:
                sample_cy = center_y
            else:
                sample_cx, sample_cy = None, None
    else:
        sample_cx, sample_cy = _detect_stage_center(roi, roi_h, roi_w)

    # 绘制标注
    # 红线位置（青色竖线）
    if red_x is not None:
        rx = int(red_x)
        cv2.line(roi, (rx, 0), (rx, roi_h), (255, 255, 0), 2)
        cv2.putText(
            roi, "red_line", (rx + 5, 25),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1
        )
    # 物品台中心：画一条竖线穿过中心，便于判断在红线哪侧
    if sample_cx is not None and sample_cy is not None:
        scx = int(sample_cx)
        cv2.line(roi, (scx, 0), (scx, roi_h), (0, 255, 0), 2)
        cv2.putText(
            roi, f"yellow_center x={scx}", (scx + 5, 45),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1
        )

    # 计算对齐结果
    result = None
    if red_x is not None and sample_cx is not None:
        diff_px = sample_cx - red_x
        if abs(diff_px) <= tolerance_px:
            result = AlignmentResult(side="aligned", move_amount_px=0.0)
        elif diff_px < 0:
            result = AlignmentResult(side="left", move_amount_px=abs(diff_px))
        else:
            result = AlignmentResult(side="right", move_amount_px=abs(diff_px))

    # 在 ROI 上写结果文本（用 ASCII 避免 cv2 中文乱码）
    if result:
        if result.side == "aligned":
            txt = "aligned"
        elif result.side == "left":
            txt = f"left, move right ~{result.move_amount_px:.0f}px"
        else:
            txt = f"right, move left ~{result.move_amount_px:.0f}px"
        cv2.putText(
            roi, txt, (10, roi_h - 15),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2
        )
    else:
        cv2.putText(
            roi, "detection failed", (10, roi_h - 15),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2
        )

    # 将 ROI 标注结果贴回原图
    annotated = bgr.copy()
    annotated[y1:y2, x1:x2] = roi

    if output_path:
        cv2.imwrite(output_path, annotated)

    return result, annotated
