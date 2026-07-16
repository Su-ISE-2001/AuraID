"""
图像处理相关函数模块
"""

import os
import time
import random
import cv2
import numpy as np
from PIL import Image


def has_red_box(screenshot, search_region=(0.106, 0.079, 0.585, 0.841), min_box_area=100):
    """
    检测图像中是否有红色框（使用RGB直接检测）
    
    参数:
        screenshot: PIL Image对象
        search_region: 搜索区域 (left, top, right, bottom) 归一化坐标，None表示全图
        min_box_area: 红色框最小面积（像素）
    
    返回:
        bool: True表示有红色框（需要等待），False表示无红色框（对焦完成）
    """
    # PIL转OpenCV格式
    img_array = np.array(screenshot)
    img_cv = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
    height, width = img_cv.shape[:2]
    
    # 裁剪搜索区域
    if search_region:
        left, top, right, bottom = search_region
        x1, y1 = int(left * width), int(top * height)
        x2, y2 = int(right * width), int(bottom * height)
        img_cv = img_cv[y1:y2, x1:x2]
    
    # RGB直接检测（BGR格式中红色是 [0, 0, 200] 到 [50, 50, 255]）
    red_mask = cv2.inRange(img_cv, np.array([0, 0, 200]), np.array([50, 50, 255]))
    
    # 去噪
    kernel = np.ones((3, 3), np.uint8)
    red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_CLOSE, kernel)
    
    # 找轮廓
    contours, _ = cv2.findContours(red_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # 检查是否有足够大的矩形框
    for contour in contours:
        area = cv2.contourArea(contour)
        if area >= min_box_area:
            approx = cv2.approxPolyDP(contour, 0.02 * cv2.arcLength(contour, True), True)
            if len(approx) >= 4:  # 是矩形
                return True
    
    return False


def wait_for_auto_focus(collector, search_region=(0.106, 0.079, 0.585, 0.841), check_interval=2.0, max_wait=300.0, min_box_area=100):
    """
    等待自动对焦完成
    
    参数:
        collector: TrajectoryCollector实例
        search_region: 搜索区域 (left, top, right, bottom) 归一化坐标
        check_interval: 检测间隔（秒）
        max_wait: 最大等待时间（秒）
        min_box_area: 红色框最小面积
    
    返回:
        bool: True表示完成，False表示超时
    """
    start_time = time.time()
    
    while True:
        # 检查超时
        if time.time() - start_time > max_wait:
            print("等待超时")
            return False
        
        # 检测红色框
        screenshot = collector.get_observation()
        if has_red_box(screenshot, search_region, min_box_area):
            # 有红框，继续等待
            collector.execute_action(action="wait", content=str(check_interval), step_instruction="自动对焦进行中")
            time.sleep(check_interval)
        else:
            # 无红框，对焦完成
            print("自动对焦完成")
            return True


def select_sample_from_sem(screenshot, crop_region=(0.106, 0.079, 0.585, 0.841), 
                          threshold_value=127, min_contour_area=100, top_n=5,
                          output_dir=r"C:\Users\JXZ\Desktop\zcy\hetao\LabCUA-Data-Tool-main\LabCUA-Data-Tool-main\image"):
    """
    从SEM图像中选择一个样品区域（用于实际采集）
    
    参数:
        screenshot: PIL Image对象
        crop_region: 裁剪区域 (left, top, right, bottom) 归一化坐标
        threshold_value: 固定阈值（0-255），默认127
        min_contour_area: 最小轮廓面积（像素）
        top_n: 选择面积最大的前N个轮廓，然后从中随机选择一个，默认5
        output_dir: 输出图像保存目录
    
    返回:
        tuple: (center_x, center_y) 归一化坐标，如果未找到则返回 (None, None)
    """
    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)
    
    # PIL转OpenCV格式
    img_array = np.array(screenshot)
    img_cv = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
    height, width = img_cv.shape[:2]
    print(f"原始图像尺寸: {width}x{height}")
    
    # 保存原始图像
    original_path = os.path.join(output_dir, "step0_original.png")
    cv2.imwrite(original_path, img_cv)
    print(f"已保存: {original_path}")
    
    # 裁剪图像
    left, top, right, bottom = crop_region
    x1, y1 = int(left * width), int(top * height)
    x2, y2 = int(right * width), int(bottom * height)
    cropped_img = img_cv[y1:y2, x1:x2]
    print(f"裁剪区域: ({x1}, {y1}) 到 ({x2}, {y2})")
    print(f"裁剪后尺寸: {cropped_img.shape[1]}x{cropped_img.shape[0]}")
    
    # 保存裁剪后的图像
    cropped_path = os.path.join(output_dir, "step1_cropped.png")
    cv2.imwrite(cropped_path, cropped_img)
    print(f"已保存: {cropped_path}")
    
    # 转换为灰度图
    gray = cv2.cvtColor(cropped_img, cv2.COLOR_BGR2GRAY)
    
    # 保存灰度图
    gray_path = os.path.join(output_dir, "step2_gray.png")
    cv2.imwrite(gray_path, gray)
    print(f"已保存: {gray_path}")
    
    # 固定阈值分割
    _, binary = cv2.threshold(gray, threshold_value, 255, cv2.THRESH_BINARY)
    
    # 保存二值化图像
    binary_path = os.path.join(output_dir, "step3_binary.png")
    cv2.imwrite(binary_path, binary)
    print(f"已保存: {binary_path}")
    
    # 形态学操作
    kernel_open = np.ones((3, 3), np.uint8)
    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_open, iterations=2)
    
    # 保存开运算后的图像
    opened_path = os.path.join(output_dir, "step4_opened.png")
    cv2.imwrite(opened_path, opened)
    print(f"已保存: {opened_path}")
    
    kernel_close = np.ones((5, 5), np.uint8)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel_close, iterations=2)
    
    # 保存闭运算后的图像
    closed_path = os.path.join(output_dir, "step5_closed.png")
    cv2.imwrite(closed_path, closed)
    print(f"已保存: {closed_path}")
    
    # 查找轮廓
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    print(f"找到 {len(contours)} 个轮廓")
    
    # 过滤轮廓
    valid_contours = []
    for i, contour in enumerate(contours):
        area = cv2.contourArea(contour)
        if area >= min_contour_area:
            valid_contours.append(contour)
            print(f"轮廓 {i}: 面积={area:.0f} 像素²")
    
    print(f"有效轮廓数量: {len(valid_contours)}")
    
    if len(valid_contours) == 0:
        print("未找到有效的样品区域")
        return None, None
    
    # 在图像上绘制所有有效轮廓
    contour_img = cropped_img.copy()
    cv2.drawContours(contour_img, valid_contours, -1, (0, 255, 0), 2)
    contour_path = os.path.join(output_dir, "step6_all_contours.png")
    cv2.imwrite(contour_path, contour_img)
    print(f"已保存: {contour_path}")
    
    # 按面积排序，选择最大的几个，然后随机选择一个
    contour_areas = [(cv2.contourArea(c), c) for c in valid_contours]
    contour_areas.sort(reverse=True, key=lambda x: x[0])  # 按面积从大到小排序
    
    # 选择前N个最大的轮廓
    top_n_selected = min(top_n, len(contour_areas))
    top_contours = [c for _, c in contour_areas[:top_n_selected]]
    
    print(f"面积最大的 {top_n_selected} 个轮廓:")
    for i, (area, _) in enumerate(contour_areas[:top_n_selected]):
        print(f"  第 {i+1} 大: 面积={area:.0f} 像素²")
    
    # 从最大的几个中随机选择一个
    selected_contour = random.choice(top_contours)
    
    # 计算几何中心（边界框中心）
    x, y, w, h = cv2.boundingRect(selected_contour)
    center_x_cropped = x + w // 2
    center_y_cropped = y + h // 2
    
    # 转换为归一化坐标
    center_x_norm = (x1 + center_x_cropped) / width
    center_y_norm = (y1 + center_y_cropped) / height
    
    print(f"选中的样品中心（裁剪图像坐标）: ({center_x_cropped}, {center_y_cropped})")
    print(f"选中的样品中心（归一化坐标）: ({center_x_norm:.3f}, {center_y_norm:.3f})")
    
    # 在裁剪图像上标记选中的样品
    selected_img = cropped_img.copy()
    cv2.drawContours(selected_img, [selected_contour], -1, (0, 0, 255), 3)
    cv2.circle(selected_img, (center_x_cropped, center_y_cropped), 10, (255, 0, 0), -1)
    cv2.circle(selected_img, (center_x_cropped, center_y_cropped), 15, (255, 0, 0), 2)
    selected_path = os.path.join(output_dir, "step7_selected_sample.png")
    cv2.imwrite(selected_path, selected_img)
    print(f"已保存: {selected_path}")
    
    # 在原图上标记选中的位置
    original_marked = img_cv.copy()
    center_x_original = int(center_x_norm * width)
    center_y_original = int(center_y_norm * height)
    cv2.rectangle(original_marked, (x1, y1), (x2, y2), (0, 255, 0), 2)  # 绿色矩形表示裁剪区域
    cv2.circle(original_marked, (center_x_original, center_y_original), 10, (0, 0, 255), -1)  # 红色圆点表示选中位置
    cv2.circle(original_marked, (center_x_original, center_y_original), 15, (0, 0, 255), 2)  # 红色圆圈
    final_path = os.path.join(output_dir, "step8_final_marked.png")
    cv2.imwrite(final_path, original_marked)
    print(f"已保存: {final_path}")
    
    return center_x_norm, center_y_norm

def is_image_over_exposed(screenshot, check_region=(0.106, 0.079, 0.585, 0.841), 
                          over_threshold=240, over_exposed_ratio=0.3,
                          under_threshold=20, under_exposed_ratio=0.3):
    """
    判断图像曝光是否合适（检测过曝和欠曝）
    
    参数:
        screenshot: PIL Image对象
        check_region: 检测区域 (left, top, right, bottom) 归一化坐标，None表示全图
        over_threshold: 过曝亮度阈值（0-255），默认240
        over_exposed_ratio: 过曝像素占比阈值，默认0.3（30%）
        under_threshold: 欠曝亮度阈值（0-255），默认20
        under_exposed_ratio: 欠曝像素占比阈值，默认0.3（30%）
    
    返回:
        dict: {
            'is_over_exposed': bool,  # 是否过曝
            'is_under_exposed': bool,  # 是否欠曝
            'is_ok': bool,  # 曝光是否正常
            'over_ratio': float,  # 过曝像素占比
            'under_ratio': float,  # 欠曝像素占比
            'message': str  # 状态描述
        }
    """
    # PIL转OpenCV格式
    img_array = np.array(screenshot)
    img_cv = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
    height, width = img_cv.shape[:2]
    
    # 裁剪检测区域
    if check_region:
        left, top, right, bottom = check_region
        x1, y1 = int(left * width), int(top * height)
        x2, y2 = int(right * width), int(bottom * height)
        img_cv = img_cv[y1:y2, x1:x2]
        print(f"检测区域: ({x1}, {y1}) 到 ({x2}, {y2})")
    
    # 转换为灰度图
    gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)
    
    # 统计过曝像素数量（亮度大于over_threshold的像素）
    over_exposed_pixels = np.sum(gray > over_threshold)
    # 统计欠曝像素数量（亮度小于under_threshold的像素）
    under_exposed_pixels = np.sum(gray < under_threshold)
    total_pixels = gray.shape[0] * gray.shape[1]
    
    over_ratio = over_exposed_pixels / total_pixels
    under_ratio = under_exposed_pixels / total_pixels
    
    is_over = over_ratio > over_exposed_ratio
    is_under = under_ratio > under_exposed_ratio
    is_ok = not is_over and not is_under
    
    # 生成状态描述
    if is_over:
        message = f"图像过曝（过曝像素占比: {over_ratio:.2%}）"
    elif is_under:
        message = f"图像欠曝（欠曝像素占比: {under_ratio:.2%}）"
    else:
        message = f"图像曝光正常（过曝: {over_ratio:.2%}, 欠曝: {under_ratio:.2%}）"
    
    print(f"曝光检测结果: {message}")
    print(f"  过曝像素占比: {over_ratio:.2%} (阈值: {over_exposed_ratio:.2%})")
    print(f"  欠曝像素占比: {under_ratio:.2%} (阈值: {under_exposed_ratio:.2%})")
    
    return {
        'is_over_exposed': is_over,
        'is_under_exposed': is_under,
        'is_ok': is_ok,
        'over_ratio': over_ratio,
        'under_ratio': under_ratio,
        'message': message
    }


def is_capture_complete(current_screenshot, previous_screenshot, check_region=(0.106, 0.079, 0.585, 0.841), 
                        similarity_threshold=0.99, change_threshold=0.01):
    """
    判断拍摄是否完成（通过比较当前图像和前一张图像的指定区域）
    
    参数:
        current_screenshot: PIL Image对象，当前截图
        previous_screenshot: PIL Image对象，前一张截图，None表示没有前一张图像
        check_region: 检测区域 (left, top, right, bottom) 归一化坐标
        similarity_threshold: 相似度阈值（0-1），超过此值认为图像相同，默认0.99
        change_threshold: 变化阈值（0-1），低于此值认为图像无变化，默认0.01
    
    返回:
        bool: True表示拍摄完成（图像无变化），False表示拍摄未完成（图像有变化）
             如果previous_screenshot为None，返回False（无法判断）
    """
    if previous_screenshot is None:
        print("警告：没有前一张图像，无法判断拍摄是否完成")
        return False
    
    # PIL转OpenCV格式
    current_array = np.array(current_screenshot)
    current_cv = cv2.cvtColor(current_array, cv2.COLOR_RGB2BGR)
    previous_array = np.array(previous_screenshot)
    previous_cv = cv2.cvtColor(previous_array, cv2.COLOR_RGB2BGR)
    
    height, width = current_cv.shape[:2]
    
    # 裁剪检测区域
    if check_region:
        left, top, right, bottom = check_region
        x1, y1 = int(left * width), int(top * height)
        x2, y2 = int(right * width), int(bottom * height)
        current_region = current_cv[y1:y2, x1:x2]
        previous_region = previous_cv[y1:y2, x1:x2]
    else:
        current_region = current_cv
        previous_region = previous_cv
    
    # 确保两张图像尺寸相同
    if current_region.shape != previous_region.shape:
        print("警告：当前图像和前一张图像尺寸不同，无法比较")
        return False
    
    # 转换为灰度图进行比较
    current_gray = cv2.cvtColor(current_region, cv2.COLOR_BGR2GRAY)
    previous_gray = cv2.cvtColor(previous_region, cv2.COLOR_BGR2GRAY)
    
    # 计算图像差异
    diff = cv2.absdiff(current_gray, previous_gray)
    diff_ratio = np.sum(diff > 10) / (current_gray.shape[0] * current_gray.shape[1])  # 差异像素占比
    
    # 计算结构相似性（使用均方误差的简化版本）
    mse = np.mean((current_gray.astype(float) - previous_gray.astype(float)) ** 2)
    max_pixel_value = 255.0
    similarity = 1 - (mse / (max_pixel_value ** 2))
    
    print(f"图像差异检测: 差异像素占比={diff_ratio:.4f}, 相似度={similarity:.4f}")
    
    # 如果差异很小（相似度很高），认为图像无变化，拍摄完成
    if diff_ratio < change_threshold or similarity > similarity_threshold:
        print("✓ 图像无变化，拍摄完成")
        return True
    else:
        print("⚠ 图像有变化，拍摄未完成")
        return False