import cv2
import numpy as np
import random
from PIL import Image

# ==================== SEM图像处理函数 ====================
def process_sem_image_and_select_sample(image_path, crop_region=(0.106, 0.079, 0.585, 0.841), 
                                       threshold_value=127, min_contour_area=100, top_n=5):
    """
    处理SEM图像并随机选择一个样品区域
    
    参数:
        image_path: 图像路径
        crop_region: 裁剪区域 (left, top, right, bottom) 归一化坐标
        threshold_value: 固定阈值（0-255），默认127
        min_contour_area: 最小轮廓面积（像素），用于过滤小噪点
        top_n: 选择面积最大的前N个轮廓，然后从中随机选择一个，默认5
    
    返回:
        tuple: (selected_center_x, selected_center_y, cropped_image)
               selected_center_x, selected_center_y: 选中样品的中心坐标（归一化）
               cropped_image: 裁剪后的图像（PIL Image）
    """
    # 1. 读取图像
    img = Image.open(image_path)
    img_array = np.array(img)
    img_cv = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
    height, width = img_cv.shape[:2]
    print(f"原始图像尺寸: {width}x{height}")
    cv2.imwrite("step0_original.png", img_cv)
    print("已保存: step0_original.png")
    
    # 2. 裁剪图像
    left, top, right, bottom = crop_region
    x1, y1 = int(left * width), int(top * height)
    x2, y2 = int(right * width), int(bottom * height)
    cropped_img = img_cv[y1:y2, x1:x2]
    print(f"裁剪区域: ({x1}, {y1}) 到 ({x2}, {y2})")
    print(f"裁剪后尺寸: {cropped_img.shape[1]}x{cropped_img.shape[0]}")
    cv2.imwrite("step1_cropped.png", cropped_img)
    print("已保存: step1_cropped.png")
    
    # 3. 转换为灰度图
    gray = cv2.cvtColor(cropped_img, cv2.COLOR_BGR2GRAY)
    cv2.imwrite("step2_gray.png", gray)
    print("已保存: step2_gray.png")
    
    # 4. 固定阈值分割
    _, binary = cv2.threshold(gray, 110, 255, cv2.THRESH_BINARY)
    cv2.imwrite("step3_binary.png", binary)
    print("已保存: step3_binary.png")
    
    # 5. 形态学操作 - 去除噪声，连接断开的区域
    # 先进行开运算（去除小噪点）
    kernel_open = np.ones((3, 3), np.uint8)
    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_open, iterations=2)
    cv2.imwrite("step4_opened.png", opened)
    print("已保存: step4_opened.png")
    
    # 再进行闭运算（连接断开的区域）
    kernel_close = np.ones((5, 5), np.uint8)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel_close, iterations=2)
    cv2.imwrite("step5_closed.png", closed)
    print("已保存: step5_closed.png")
    
    # 6. 查找轮廓（选择封闭的图像）
    contours, hierarchy = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    print(f"找到 {len(contours)} 个轮廓")
    
    # 过滤轮廓：只保留面积足够大的封闭区域
    valid_contours = []
    for i, contour in enumerate(contours):
        area = cv2.contourArea(contour)
        if area >= min_contour_area:
            valid_contours.append(contour)
            print(f"轮廓 {i}: 面积={area:.0f} 像素")
    
    print(f"有效轮廓数量: {len(valid_contours)}")
    
    if len(valid_contours) == 0:
        print("未找到有效的样品区域")
        return None, None, Image.fromarray(cv2.cvtColor(cropped_img, cv2.COLOR_BGR2RGB))
    
    # 7. 在图像上绘制所有轮廓
    contour_img = cropped_img.copy()
    cv2.drawContours(contour_img, valid_contours, -1, (0, 255, 0), 2)
    cv2.imwrite("step6_all_contours.png", contour_img)
    print("已保存: step6_all_contours.png")
    
    # 8. 按面积排序，选择最大的几个，然后随机选择一个
    # 计算每个轮廓的面积并排序
    contour_areas = [(cv2.contourArea(c), c) for c in valid_contours]
    contour_areas.sort(reverse=True, key=lambda x: x[0])  # 按面积从大到小排序
    
    # 选择前N个最大的轮廓
    top_n_selected = min(top_n, len(contour_areas))
    top_contours = [c for _, c in contour_areas[:top_n_selected]]
    
    print(f"面积最大的 {top_n_selected} 个轮廓:")
    for i, (area, _) in enumerate(contour_areas[:top_n_selected]):
        print(f"  第 {i+1} 大: 面积={area:.0f} 像素")
    
    # 从最大的几个中随机选择一个
    selected_contour = random.choice(top_contours)
    
    # 计算选中样品的几何中心（边界框中心）
    x, y, w, h = cv2.boundingRect(selected_contour)
    center_x_cropped = x + w // 2
    center_y_cropped = y + h // 2
    
    # 转换为原图的归一化坐标
    cropped_height, cropped_width = cropped_img.shape[:2]
    center_x_norm = (x1 + center_x_cropped) / width
    center_y_norm = (y1 + center_y_cropped) / height
    
    print(f"选中的样品中心（裁剪图像坐标）: ({center_x_cropped}, {center_y_cropped})")
    print(f"选中的样品中心（归一化坐标）: ({center_x_norm:.3f}, {center_y_norm:.3f})")
    
    # 9. 在图像上标记选中的样品
    selected_img = cropped_img.copy()
    cv2.drawContours(selected_img, [selected_contour], -1, (0, 0, 255), 3)
    cv2.circle(selected_img, (center_x_cropped, center_y_cropped), 10, (255, 0, 0), -1)
    cv2.circle(selected_img, (center_x_cropped, center_y_cropped), 15, (255, 0, 0), 2)
    cv2.imwrite("step7_selected_sample.png", selected_img)
    print("已保存: step7_selected_sample.png")
    
    # 10. 在原图上标记选中的位置
    original_marked = img_cv.copy()
    center_x_original = int(center_x_norm * width)
    center_y_original = int(center_y_norm * height)
    cv2.rectangle(original_marked, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.circle(original_marked, (center_x_original, center_y_original), 10, (0, 0, 255), -1)
    cv2.circle(original_marked, (center_x_original, center_y_original), 15, (0, 0, 255), 2)
    cv2.imwrite("step8_final_marked.png", original_marked)
    print("已保存: step8_final_marked.png")
    
    # 转换为PIL Image返回
    cropped_pil = Image.fromarray(cv2.cvtColor(cropped_img, cv2.COLOR_BGR2RGB))
    
    return center_x_norm, center_y_norm, cropped_pil


# 在 trajectory_acquisition.py 中添加函数，用于在实际采集中使用
def select_sample_from_sem(screenshot, crop_region=(0.106, 0.079, 0.585, 0.841), 
                          threshold_value=127, min_contour_area=100, top_n=5):
    """
    从SEM图像中选择一个样品区域（用于实际采集）
    
    参数:
        screenshot: PIL Image对象
        crop_region: 裁剪区域 (left, top, right, bottom) 归一化坐标
        threshold_value: 固定阈值（0-255），默认127
        min_contour_area: 最小轮廓面积（像素）
        top_n: 选择面积最大的前N个轮廓，然后从中随机选择一个，默认5
    
    返回:
        tuple: (center_x, center_y) 归一化坐标，如果未找到则返回 (None, None)
    """
    # PIL转OpenCV格式
    img_array = np.array(screenshot)
    img_cv = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
    height, width = img_cv.shape[:2]
    
    # 裁剪图像
    left, top, right, bottom = crop_region
    x1, y1 = int(left * width), int(top * height)
    x2, y2 = int(right * width), int(bottom * height)
    cropped_img = img_cv[y1:y2, x1:x2]
    
    # 转换为灰度图
    gray = cv2.cvtColor(cropped_img, cv2.COLOR_BGR2GRAY)
    
    # 固定阈值分割
    _, binary = cv2.threshold(gray, threshold_value, 255, cv2.THRESH_BINARY)
    
    # 形态学操作
    kernel_open = np.ones((3, 3), np.uint8)
    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel_open, iterations=2)
    kernel_close = np.ones((5, 5), np.uint8)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel_close, iterations=2)
    
    # 查找轮廓
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # 过滤轮廓
    valid_contours = [c for c in contours if cv2.contourArea(c) >= min_contour_area]
    
    if len(valid_contours) == 0:
        print("未找到有效的样品区域")
        return None, None
    
    # 按面积排序，选择最大的几个，然后随机选择一个
    contour_areas = [(cv2.contourArea(c), c) for c in valid_contours]
    contour_areas.sort(reverse=True, key=lambda x: x[0])  # 按面积从大到小排序
    
    # 选择前N个最大的轮廓
    top_n_selected = min(top_n, len(contour_areas))
    top_contours = [c for _, c in contour_areas[:top_n_selected]]
    
    # 从最大的几个中随机选择一个
    selected_contour = random.choice(top_contours)
    
    # 计算几何中心（边界框中心）
    x, y, w, h = cv2.boundingRect(selected_contour)
    center_x_cropped = x + w // 2
    center_y_cropped = y + h // 2
    
    # 转换为归一化坐标
    center_x_norm = (x1 + center_x_cropped) / width
    center_y_norm = (y1 + center_y_cropped) / height
    
    return center_x_norm, center_y_norm


# 测试脚本
if __name__ == "__main__":
    # 测试处理函数
    image_path = "sreenshot_find.png"
    
    print("=" * 50)
    print("开始处理SEM图像")
    print("=" * 50)
    
    center_x, center_y, cropped_img = process_sem_image_and_select_sample(
        image_path=image_path,
        crop_region=(0.106, 0.079, 0.585, 0.841),
        threshold_value=127,  # 可以根据实际图像调整
        min_contour_area=100  # 可以根据实际样品大小调整
    )
    
    if center_x is not None and center_y is not None:
        print(f"\n[OK] 成功选择样品")
        print(f"归一化坐标: ({center_x:.3f}, {center_y:.3f})")
        print(f"\n所有中间结果已保存为 step0-step8 的PNG文件")
    else:
        print("\n✗ 未找到样品")