"""
测试图像最佳焦距检测
使用滚轮进行微调，通过清晰度评估找到最佳焦距位置
支持多种清晰度评估算法
"""

import os
import cv2
import numpy as np
from PIL import Image
import time

_LAST_FOCUS_STATS: dict = {}


def get_last_focus_stats() -> dict:
    return dict(_LAST_FOCUS_STATS)


def _set_last_focus_stats(stats: dict) -> None:
    global _LAST_FOCUS_STATS
    _LAST_FOCUS_STATS = dict(stats)

# 尝试导入FID相关库（可选）
try:
    from scipy import linalg
    SCIPY_AVAILABLE = True
except ImportError:
    SCIPY_AVAILABLE = False
    print("警告: scipy未安装，FID算法将使用简化版本")


def calculate_image_sharpness(screenshot, check_region=None, algorithm=1, reference_image=None):
    """
    计算图像清晰度（支持多种算法）
    
    参数:
        screenshot: PIL Image对象
        check_region: 检测区域 (left, top, right, bottom) 归一化坐标，None表示全图
        algorithm: 算法编号
            1 - Laplacian（拉普拉斯方差法）- 默认，快速且有效
            2 - Tenengrad（基于Sobel算子）
            3 - Brenner梯度
            4 - 方差法
            5 - FID（Fréchet Inception Distance）- 需要reference_image作为参考图像
        reference_image: 参考图像（PIL Image对象），仅FID算法需要
    
    返回:
        float: 清晰度分数，值越大表示越清晰（FID算法：值越小表示与参考图像越相似，通常更清晰）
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
        #cv2.imwrite('rgbCurr.png', img_cv)
    
    # 转换为灰度图
    gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)
    #cv2.imwrite('grayCurr.png', gray)
    
    if algorithm == 1:
        # 算法1: Laplacian（拉普拉斯方差法）
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        sharpness = laplacian.var()
        
    elif algorithm == 2:
        # 算法2: Tenengrad（基于Sobel算子）
        sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        tenengrad = np.sum(sobel_x**2 + sobel_y**2)
        sharpness = tenengrad / (gray.shape[0] * gray.shape[1])  # 归一化
        
    elif algorithm == 3:
        # 算法3: Brenner梯度
        # 计算相邻像素差的平方和
        diff = np.diff(gray.astype(np.float64))
        brenner = np.sum(diff**2)
        sharpness = brenner / (gray.shape[0] * gray.shape[1])  # 归一化
        
    elif algorithm == 4:
        # 算法4: 方差法
        # 计算像素值的方差，清晰图像方差更大
        mean = np.mean(gray)
        variance = np.mean((gray - mean)**2)
        sharpness = variance
        
    elif algorithm == 5:
        # 算法5: FID（Fréchet Inception Distance）
        # 比较当前图像和参考图像的特征分布
        if reference_image is None:
            raise ValueError("FID算法需要提供reference_image参数（参考图像）")
        
        # 处理参考图像
        ref_array = np.array(reference_image)
        ref_cv = cv2.cvtColor(ref_array, cv2.COLOR_RGB2BGR)
        ref_height, ref_width = ref_cv.shape[:2]
        
        if check_region:
            left, top, right, bottom = check_region
            x1, y1 = int(left * ref_width), int(top * ref_height)
            x2, y2 = int(right * ref_width), int(bottom * ref_height)
            ref_cv = ref_cv[y1:y2, x1:x2]
        
        ref_gray = cv2.cvtColor(ref_cv, cv2.COLOR_BGR2GRAY)
        
        # 确保两张图像尺寸一致
        if gray.shape != ref_gray.shape:
            ref_gray = cv2.resize(ref_gray, (gray.shape[1], gray.shape[0]))
        
        # 计算当前图像和参考图像的梯度特征
        # 当前图像
        sobel_x_curr = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobel_y_curr = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        gradient_curr = np.sqrt(sobel_x_curr**2 + sobel_y_curr**2)
        
        # 参考图像
        sobel_x_ref = cv2.Sobel(ref_gray, cv2.CV_64F, 1, 0, ksize=3)
        sobel_y_ref = cv2.Sobel(ref_gray, cv2.CV_64F, 0, 1, ksize=3)
        gradient_ref = np.sqrt(sobel_x_ref**2 + sobel_y_ref**2)
        
        # 提取特征向量（使用梯度幅值作为特征）
        features_curr = gradient_curr.flatten()
        features_ref = gradient_ref.flatten()
        
        if SCIPY_AVAILABLE:
            # 计算均值和协方差
            mu_curr = np.mean(features_curr)
            mu_ref = np.mean(features_ref)
            
            # 计算协方差矩阵（对于一维特征，协方差就是方差）
            sigma_curr = np.var(features_curr)
            sigma_ref = np.var(features_ref)
            
            # 计算Fréchet距离（简化版，用于一维特征）
            # FID = ||mu1 - mu2||^2 + Tr(sigma1 + sigma2 - 2*sqrt(sigma1*sigma2))
            # 对于一维情况，简化为：
            # 注意：需要确保sigma_curr和sigma_ref都是正数
            sigma_curr = max(sigma_curr, 1e-10)  # 避免除零
            sigma_ref = max(sigma_ref, 1e-10)
            
            fid = (mu_curr - mu_ref)**2 + sigma_curr + sigma_ref - 2 * np.sqrt(sigma_curr * sigma_ref)
            
            # FID值越小表示当前图像与参考图像越相似（假设参考图像清晰）
            # 为了统一：值越大表示越清晰，我们使用：
            # 1. 当前图像特征的标准差（清晰图像标准差更大）
            # 2. 负FID（FID越小，相似度越高，清晰度越高）
            # 结合两者：sharpness = std * scale - fid * weight
            std_score = np.std(features_curr) * 1000
            fid_score = 1.0 / (1.0 + fid) * 1000  # 将FID转换为相似度分数（FID越小，分数越大）
            sharpness = std_score * 0.7 + fid_score * 0.3  # 加权组合
        else:
            # 如果没有scipy，使用特征差异作为指标
            # 计算特征向量的差异
            feature_diff = np.abs(features_curr - features_ref)
            mean_diff = np.mean(feature_diff)
            
            # 使用当前图像特征的标准差作为清晰度（清晰图像标准差更大）
            std_score = np.std(features_curr) * 1000
            # 差异越小表示越相似，转换为相似度分数
            similarity_score = 1.0 / (1.0 + mean_diff / 100.0) * 1000
            sharpness = std_score * 0.7 + similarity_score * 0.3  # 加权组合
            
    else:
        raise ValueError(f"不支持的算法编号: {algorithm}。请使用1-5之间的数字。")
    
    return sharpness


def find_best_focus_with_scroll(collector, focus_control_region=(0.732, 0.525, 0.735, 0.533),
                                check_region=(0.106, 0.079, 0.585, 0.841),
                                scroll_steps=100, max_iterations=50, algorithm=1):
    """
    使用滚轮微调寻找最佳焦距位置
    
    策略：
    1. 移动到焦距控制区域（任意位置即可）
    2. 使用滚轮进行微调
    3. 每次调整后计算当前位置和左右两侧的清晰度
    4. 如果当前位置清晰度最高，且左右两侧都小于当前位置，则找到最佳焦距
    
    参数:
        collector: TrajectoryCollector实例
        focus_control_region: 焦距微调控制区域 (left, top, right, bottom) 归一化坐标0.732, 0.525，0.735, 0.533
        check_region: 清晰度检测区域 (left, top, right, bottom) 归一化坐标(0.106, 0.079, 0.585, 0.841)
        scroll_steps: 每次滚轮滚动的步数（正数向上，负数向下）
        max_iterations: 最大迭代次数，避免无限循环
        algorithm: 清晰度评估算法编号（1-5）
            1 - Laplacian（拉普拉斯方差法）- 默认
            2 - Tenengrad（基于Sobel算子）
            3 - Brenner梯度
            4 - 方差法
            5 - FID（Fréchet Inception Distance，简化版）
    
    返回:
        tuple: (best_found, best_sharpness) 是否找到最佳焦距和最佳清晰度分数
    """
    # 算法名称映射
    algorithm_names = {
        1: "Laplacian（拉普拉斯方差法）",
        2: "Tenengrad（基于Sobel算子）",
        3: "Brenner梯度",
        4: "方差法",
        5: "FID（Fréchet Inception Distance，简化版）"
    }
    
    print("=" * 50)
    print("开始使用滚轮微调寻找最佳焦距...")
    print(f"使用算法: {algorithm} - {algorithm_names.get(algorithm, '未知算法')}")
    print("=" * 50)
    
    # 获取焦距控制区域的任意位置（使用左上角）
    left, top, right, bottom = focus_control_region
    move_x = left
    move_y = top
    
    print(f"焦距控制区域: ({left:.3f}, {top:.3f}) 到 ({right:.3f}, {bottom:.3f})")
    print(f"鼠标移动到: ({move_x:.3f}, {move_y:.3f})")
    print(f"清晰度检测区域: {check_region}")
    print(f"每次滚轮步数: {scroll_steps}")
    
    # 1. 移动到焦距控制区域（任意位置即可）
    collector.execute_action(
        action="moveTo",
        x=move_x,
        y=move_y,
        step_instruction="移动到焦距微调控制区域"
    )
    
    time.sleep(0.5)
    
    iteration = 0
    consecutive_best = 0  # 连续多少次当前位置是最佳的
    required_consecutive = 2  # 需要连续多少次确认是最佳位置
    previous_screenshot = None  # 保存前一张图像（用于FID算法）
    
    while iteration < max_iterations:
        iteration += 1
        print(f"\n--- 迭代 {iteration}/{max_iterations} ---")
        
        # 等待图像稳定
        collector.execute_action(
            action="wait",
            content=str(1.0),
            step_instruction="等待图像稳定"
        )
        
        # 获取当前截图并计算清晰度
        screenshot = collector.get_observation()
        collector.last_screenshot = screenshot
        
        # 对于FID算法，需要参考图像（前一张图像）
        if algorithm == 5:
            if previous_screenshot is None:
                # 第一次迭代，先获取参考图像，跳过清晰度计算
                previous_screenshot = screenshot
                print("FID算法：获取初始参考图像，从下一次迭代开始比较")
                # 跳过本次清晰度计算，直接进入下一次迭代
                continue
            # 从第二次迭代开始，使用前一张图像作为参考进行比较
            current_sharpness = calculate_image_sharpness(screenshot, check_region, algorithm, previous_screenshot)
            # 更新参考图像为当前图像，供下一次迭代使用
            previous_screenshot = screenshot
        else:
            current_sharpness = calculate_image_sharpness(screenshot, check_region, algorithm)
        
        print(f"当前位置清晰度: {current_sharpness:.2f}")
        
        # 测试左侧（向下滚动）
        print("测试左侧清晰度（向下滚动）...")
        collector.execute_action(
            action="scroll",
            x=move_x,
            y=move_y,
            content=str(-scroll_steps),  # 向下滚动（负数）
            step_instruction="向下滚动测试左侧清晰度"
        )
        
        time.sleep(1.0)
        screenshot_left = collector.get_observation()
        if algorithm == 5:
            # FID算法：使用当前位置的图像作为参考（因为我们要比较左侧与当前位置）
            left_sharpness = calculate_image_sharpness(screenshot_left, check_region, algorithm, screenshot)
        else:
            left_sharpness = calculate_image_sharpness(screenshot_left, check_region, algorithm)
        print(f"左侧清晰度: {left_sharpness:.2f}")
        
        # 滚回当前位置（向上滚动）
        collector.execute_action(
            action="scroll",
            x=move_x,
            y=move_y,
            content=str(scroll_steps),  # 向上滚动（正数）
            step_instruction="滚回当前位置"
        )
        
        time.sleep(1.0)
        
        # 测试右侧（向上滚动）
        print("测试右侧清晰度（向上滚动）...")
        collector.execute_action(
            action="scroll",
            x=move_x,
            y=move_y,
            content=str(scroll_steps),  # 向上滚动（正数）
            step_instruction="向上滚动测试右侧清晰度"
        )
        
        time.sleep(1.0)
        screenshot_right = collector.get_observation()
        if algorithm == 5:
            # FID算法：使用当前位置的图像作为参考（因为我们要比较右侧与当前位置）
            right_sharpness = calculate_image_sharpness(screenshot_right, check_region, algorithm, screenshot)
        else:
            right_sharpness = calculate_image_sharpness(screenshot_right, check_region, algorithm)
        print(f"右侧清晰度: {right_sharpness:.2f}")
        
        # 滚回当前位置（向下滚动）
        collector.execute_action(
            action="scroll",
            x=move_x,
            y=move_y,
            content=str(-scroll_steps),  # 向下滚动（负数）
            step_instruction="滚回当前位置"
        )
        
        time.sleep(1.0)
        
        # 判断是否找到最佳焦距
        # 条件：当前位置清晰度最高，且左右两侧都小于当前位置
        is_best = (current_sharpness > left_sharpness and 
                  current_sharpness > right_sharpness)
        
        print(f"\n清晰度比较:")
        print(f"  左侧: {left_sharpness:.2f}")
        print(f"  当前: {current_sharpness:.2f}")
        print(f"  右侧: {right_sharpness:.2f}")
        print(f"  是否最佳: {is_best}")
        
        if is_best:
            consecutive_best += 1
            print(f"  连续最佳次数: {consecutive_best}/{required_consecutive}")
            
            if consecutive_best >= required_consecutive:
                print("\n" + "=" * 50)
                print("[OK] 找到最佳焦距位置！")
                print(f"最佳清晰度分数: {current_sharpness:.2f}")
                print("=" * 50)
                return True, current_sharpness
        else:
            consecutive_best = 0
            
            # 如果左侧更清晰，向下滚动
            if left_sharpness > current_sharpness and left_sharpness > right_sharpness:
                print("左侧更清晰，向下滚动调整...")
                collector.execute_action(
                    action="scroll",
                    x=move_x,
                    y=move_y,
                    content=str(-scroll_steps),
                    step_instruction="向下滚动调整焦距"
                )
            # 如果右侧更清晰，向上滚动
            elif right_sharpness > current_sharpness and right_sharpness > left_sharpness:
                print("右侧更清晰，向上滚动调整...")
                collector.execute_action(
                    action="scroll",
                    x=move_x,
                    y=move_y,
                    content=str(scroll_steps),
                    step_instruction="向上滚动调整焦距"
                )
            else:
                # 如果左右两侧都比当前清晰，选择更清晰的一侧
                if left_sharpness > right_sharpness:
                    print("左右两侧都更清晰，选择左侧（向下滚动）...")
                    collector.execute_action(
                        action="scroll",
                        x=move_x,
                        y=move_y,
                        content=str(-scroll_steps),
                        step_instruction="向下滚动调整焦距"
                    )
                else:
                    print("左右两侧都更清晰，选择右侧（向上滚动）...")
                    collector.execute_action(
                        action="scroll",
                        x=move_x,
                        y=move_y,
                        content=str(scroll_steps),
                        step_instruction="向上滚动调整焦距"
                    )
        
        time.sleep(1.0)
    
    print("\n" + "=" * 50)
    print("[WARN] 达到最大迭代次数，未找到最佳焦距")
    print("=" * 50)
    return False, current_sharpness


def _drag_focus_by_pixels(collector, move_x, move_y, pixels, screenshot_width, *, drag_duration_s, step_instruction):
    if abs(pixels) < 1:
        return
    drag_unit = pixels / screenshot_width
    collector.execute_action(
        action="dragTo",
        step_instruction=step_instruction,
        start_x=move_x,
        start_y=move_y,
        end_x=move_x + drag_unit,
        end_y=move_y,
        button="left",
        duration=drag_duration_s,
    )


def _measure_focus_sharpness(collector, check_region, algorithm, save_dir, filename, reference_image=None):
    screenshot = collector.get_observation()
    collector.last_screenshot = screenshot
    if algorithm == 5 and reference_image is not None:
        sharpness = calculate_image_sharpness(screenshot, check_region, algorithm, reference_image)
    else:
        sharpness = calculate_image_sharpness(screenshot, check_region, algorithm)
    if save_dir is not None:
        screenshot.save(os.path.join(save_dir, filename))
    return screenshot, sharpness


def _find_best_focus_directional_bracket(
    collector,
    focus_control_region,
    check_region,
    drap_steps,
    max_iterations,
    algorithm,
    required_consecutive,
    save_dir,
    policy_agent,
    settle_wait_s,
    probe_wait_s,
    return_wait_s,
    post_iteration_wait_s,
    drag_duration_s,
    adaptive_min_step_pixels,
    adaptive_max_step_pixels,
    adaptive_growth,
    adaptive_shrink,
    adaptive_improvement_threshold,
):
    """Human-like focus search: choose direction, climb, detect overshoot, then shrink step."""
    left, top, right, bottom = focus_control_region
    move_x = left
    move_y = top
    min_step = int(adaptive_min_step_pixels or max(5, min(int(drap_steps), 10)))
    max_step = int(adaptive_max_step_pixels or max(int(drap_steps), int(drap_steps * 2)))
    step_pixels = max(min_step, min(max_step, int(drap_steps)))
    growth = float(adaptive_growth)
    shrink = float(adaptive_shrink)
    improvement_threshold = float(adaptive_improvement_threshold)

    print("=" * 50)
    print("开始 directional_bracket 调焦：先判方向，再单向爬坡，过峰后缩步长")
    print(f"初始步长={step_pixels}px, min={min_step}px, max={max_step}px")
    print("=" * 50)

    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)

    collector.execute_action(
        action="moveTo",
        x=move_x,
        y=move_y,
        step_instruction="移动到焦距微调控制区域",
    )
    time.sleep(max(0.0, return_wait_s))

    collector.execute_action(action="wait", content=str(max(0.0, settle_wait_s)), step_instruction="等待图像稳定")
    current_screenshot, current_score = _measure_focus_sharpness(
        collector, check_region, algorithm, save_dir, "directional_iter000_current.png"
    )
    width = current_screenshot.width
    current_offset = 0
    best_offset = 0
    best_score = current_score
    consecutive_best = 0
    iteration = 1
    print(f"初始清晰度: {current_score:.2f}")

    # Initial left/right probe, then return to the original focus position.
    _drag_focus_by_pixels(
        collector, move_x, move_y, -step_pixels, width,
        drag_duration_s=drag_duration_s, step_instruction=f"DirectionalProbe: left {step_pixels}px"
    )
    time.sleep(max(0.0, probe_wait_s))
    _, left_score = _measure_focus_sharpness(
        collector, check_region, algorithm, save_dir, "directional_iter001_left.png", current_screenshot
    )
    _drag_focus_by_pixels(
        collector, move_x, move_y, step_pixels, width,
        drag_duration_s=drag_duration_s, step_instruction=f"DirectionalProbeBack: right {step_pixels}px"
    )
    time.sleep(max(0.0, return_wait_s))

    _drag_focus_by_pixels(
        collector, move_x, move_y, step_pixels, width,
        drag_duration_s=drag_duration_s, step_instruction=f"DirectionalProbe: right {step_pixels}px"
    )
    time.sleep(max(0.0, probe_wait_s))
    _, right_score = _measure_focus_sharpness(
        collector, check_region, algorithm, save_dir, "directional_iter001_right.png", current_screenshot
    )
    _drag_focus_by_pixels(
        collector, move_x, move_y, -step_pixels, width,
        drag_duration_s=drag_duration_s, step_instruction=f"DirectionalProbeBack: left {step_pixels}px"
    )
    time.sleep(max(0.0, return_wait_s))

    print(f"方向探测: left={left_score:.2f}, current={current_score:.2f}, right={right_score:.2f}")
    if left_score > best_score:
        best_score = left_score
        best_offset = -step_pixels
    if right_score > best_score:
        best_score = right_score
        best_offset = step_pixels

    if best_offset < 0:
        default_action = "move_left"
    elif best_offset > 0:
        default_action = "move_right"
    else:
        default_action = "stop"

    if policy_agent is not None:
        decision = policy_agent.choose_focus_step(
            iteration=iteration,
            max_iterations=max_iterations,
            current_sharpness=current_score,
            left_sharpness=left_score,
            right_sharpness=right_score,
            consecutive_best=consecutive_best,
            required_consecutive=required_consecutive,
            default_action=default_action,
            default_step_pixels=step_pixels,
        )
        action = decision.action
        step_pixels = max(min_step, min(max_step, int(decision.step_pixels)))
    else:
        action = default_action

    if action in {"stop", "stay"} and default_action == "stop":
        print("[OK] 初始位置已经是左右探测内最佳焦点")
        return True, current_score
    if action not in {"move_left", "move_right"}:
        action = default_action if default_action in {"move_left", "move_right"} else "move_right"

    direction = -1 if action == "move_left" else 1
    target_offset = direction * step_pixels
    _drag_focus_by_pixels(
        collector, move_x, move_y, target_offset - current_offset, width,
        drag_duration_s=drag_duration_s, step_instruction=f"DirectionalStart: {action} {step_pixels}px"
    )
    current_offset = target_offset
    if abs(current_offset - best_offset) <= 1:
        current_score = best_score

    while iteration < max_iterations:
        iteration += 1
        collector.execute_action(action="wait", content=str(max(0.0, settle_wait_s)), step_instruction="等待图像稳定")
        screenshot, measured_score = _measure_focus_sharpness(
            collector, check_region, algorithm, save_dir, f"directional_iter{iteration:03d}_current.png"
        )
        width = screenshot.width
        relative_gain = (measured_score - best_score) / max(abs(best_score), 1.0)
        print(
            f"\n--- directional iter {iteration}/{max_iterations} ---\n"
            f"offset={current_offset}px, score={measured_score:.2f}, best={best_score:.2f}@{best_offset}px, "
            f"step={step_pixels}px, gain={relative_gain:.3f}"
        )

        if measured_score > best_score * (1.0 + improvement_threshold):
            best_score = measured_score
            best_offset = current_offset
            consecutive_best = 0
            next_step = min(max_step, max(min_step, int(round(step_pixels * growth))))
            print(f"继续变清晰：沿 {action} 爬坡，步长 {step_pixels}px -> {next_step}px")
            step_pixels = next_step
        else:
            # We have crossed or touched the peak in this direction. Return to the best known point.
            print("出现变模糊/提升不足：认为已经跨过峰值，回到历史最佳点并缩小步长")
            _drag_focus_by_pixels(
                collector, move_x, move_y, best_offset - current_offset, width,
                drag_duration_s=drag_duration_s, step_instruction=f"DirectionalReturnBest: {best_offset-current_offset}px"
            )
            current_offset = best_offset
            time.sleep(max(0.0, return_wait_s))
            next_step = max(min_step, int(round(step_pixels * shrink)))
            step_pixels = next_step
            consecutive_best += 1

            default_action = "stop" if step_pixels <= min_step else action
            if policy_agent is not None:
                synthetic_left = best_score if action == "move_left" else measured_score
                synthetic_right = best_score if action == "move_right" else measured_score
                decision = policy_agent.choose_focus_step(
                    iteration=iteration,
                    max_iterations=max_iterations,
                    current_sharpness=best_score,
                    left_sharpness=synthetic_left,
                    right_sharpness=synthetic_right,
                    consecutive_best=consecutive_best,
                    required_consecutive=required_consecutive,
                    default_action=default_action,
                    default_step_pixels=step_pixels,
                )
                model_action = decision.action
                model_step = max(min_step, min(max_step, int(decision.step_pixels)))
                if model_action in {"move_left", "move_right"}:
                    action = model_action
                    direction = -1 if action == "move_left" else 1
                    step_pixels = model_step
                elif model_action == "stop":
                    default_action = "stop"

            if default_action == "stop" and consecutive_best >= required_consecutive:
                print("\n" + "=" * 50)
                print("[OK] directional_bracket 找到最佳焦距位置！")
                print(f"最佳清晰度分数: {best_score:.2f}")
                print("=" * 50)
                return True, best_score, {"iterations": iteration, "best_score": best_score}

        move_pixels = direction * step_pixels
        _drag_focus_by_pixels(
            collector, move_x, move_y, move_pixels, width,
            drag_duration_s=drag_duration_s, step_instruction=f"DirectionalMove: {action} {step_pixels}px"
        )
        current_offset += move_pixels
        time.sleep(max(0.0, post_iteration_wait_s))

    print("\n" + "=" * 50)
    print("[WARN] directional_bracket 达到最大迭代次数，回到历史最佳焦点")
    print("=" * 50)
    try:
        screenshot = collector.get_observation()
        _drag_focus_by_pixels(
            collector, move_x, move_y, best_offset - current_offset, screenshot.width,
            drag_duration_s=drag_duration_s, step_instruction=f"DirectionalFinalReturnBest: {best_offset-current_offset}px"
        )
    except Exception:
        pass
    return False, best_score, {"iterations": iteration, "best_score": best_score}


def find_best_focus_with_drag(
    collector,
    focus_control_region=(0.732, 0.525, 0.735, 0.533),
    check_region=(0.106, 0.079, 0.585, 0.841),
    drap_steps=100,
    max_iterations=50,
    algorithm=1,
    required_consecutive=2,
    save_dir=None,
    policy_agent=None,
    settle_wait_s=1.0,
    probe_wait_s=1.0,
    return_wait_s=0.1,
    post_iteration_wait_s=1.0,
    drag_duration_s=1.0,
    focus_strategy="legacy",
    adaptive_min_step_pixels=None,
    adaptive_max_step_pixels=None,
    adaptive_growth=1.5,
    adaptive_shrink=0.5,
    adaptive_improvement_threshold=0.02,
):
    """
    使用鼠标拖拽粗调(微调)寻找最佳焦距位置

    策略：
    1. 移动到焦距控制区域（任意位置即可）
    2. 使用拖拽进行粗调(微调)
    3. 每次调整后计算当前位置和左右两侧的清晰度
    4. 如果当前位置清晰度最高，且左右两侧都小于当前位置，则找到最佳焦距

    参数:
        collector: TrajectoryCollector实例
        focus_control_region: 焦距粗调(微调)控制区域 (left, top, right, bottom) 归一化坐标0.732, 0.525，0.735, 0.533
        check_region: 清晰度检测区域 (left, top, right, bottom) 归一化坐标(0.106, 0.079, 0.585, 0.841)
        scroll_steps: 每次滚轮滚动的步数（正数向上，负数向下）
        max_iterations: 最大迭代次数，避免无限循环
        algorithm: 清晰度评估算法编号（1-5）
            1 - Laplacian（拉普拉斯方差法）- 默认
            2 - Tenengrad（基于Sobel算子）
            3 - Brenner梯度
            4 - 方差法
            5 - FID（Fréchet Inception Distance，简化版）

    返回:
        tuple: (best_found, best_sharpness) 是否找到最佳焦距和最佳清晰度分数
    """
    run_started = time.perf_counter()
    if str(focus_strategy).lower() in {"directional_bracket", "directional", "bracket"}:
        found, sharpness, detail = _find_best_focus_directional_bracket(
            collector=collector,
            focus_control_region=focus_control_region,
            check_region=check_region,
            drap_steps=drap_steps,
            max_iterations=max_iterations,
            algorithm=algorithm,
            required_consecutive=required_consecutive,
            save_dir=save_dir,
            policy_agent=policy_agent,
            settle_wait_s=settle_wait_s,
            probe_wait_s=probe_wait_s,
            return_wait_s=return_wait_s,
            post_iteration_wait_s=post_iteration_wait_s,
            drag_duration_s=drag_duration_s,
            adaptive_min_step_pixels=adaptive_min_step_pixels,
            adaptive_max_step_pixels=adaptive_max_step_pixels,
            adaptive_growth=adaptive_growth,
            adaptive_shrink=adaptive_shrink,
            adaptive_improvement_threshold=adaptive_improvement_threshold,
        )
        elapsed_ms = int((time.perf_counter() - run_started) * 1000)
        _set_last_focus_stats(
            {
                "strategy": str(focus_strategy),
                "iterations": int(detail.get("iterations", 0)),
                "max_iterations": int(max_iterations),
                "elapsed_ms": elapsed_ms,
                "best_sharpness": float(sharpness),
                "found": bool(found),
                "drap_steps": int(drap_steps),
            }
        )
        return found, sharpness

    # 算法名称映射
    algorithm_names = {
        1: "Laplacian（拉普拉斯方差法）",
        2: "Tenengrad（基于Sobel算子）",
        3: "Brenner梯度",
        4: "方差法",
        5: "FID（Fréchet Inception Distance，简化版）"
    }

    print("=" * 50)
    print("开始使用DragTo微调寻找最佳焦距...")
    print(f"使用算法: {algorithm} - {algorithm_names.get(algorithm, '未知算法')}")
    print("=" * 50)

    # 获取焦距控制区域的任意位置（使用左上角）
    left, top, right, bottom = focus_control_region
    move_x = left
    move_y = top

    print(f"焦距控制区域: ({left:.3f}, {top:.3f}) 到 ({right:.3f}, {bottom:.3f})")
    print(f"鼠标移动到: ({move_x:.3f}, {move_y:.3f})")
    print(f"清晰度检测区域: {check_region}")
    print(f"每次滚轮步数: {drap_steps}")

    # 1. 移动到焦距控制区域（任意位置即可）
    collector.execute_action(
        action="moveTo",
        x=move_x,
        y=move_y,
        step_instruction="移动到焦距微调控制区域"
    )
    time.sleep(max(0.0, return_wait_s))

    iteration = 0
    consecutive_best = 0  # 连续多少次当前位置是最佳的
    #required_consecutive = 2  # 需要连续多少次确认是最佳位置
    previous_screenshot = None  # 保存前一张图像（用于FID算法）
    use_adaptive_strategy = str(focus_strategy).lower() in {"adaptive", "model_adaptive", "fast_adaptive"}
    adaptive_min_step = int(adaptive_min_step_pixels or max(5, min(int(drap_steps), 10)))
    adaptive_max_step = int(adaptive_max_step_pixels or max(int(drap_steps), int(drap_steps * 2)))
    current_step_pixels = int(drap_steps)
    last_move_direction = None
    
    
    # 确保输出目录存在
    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)

    while iteration < max_iterations:
        iteration += 1
        print(f"\n--- 迭代 {iteration}/{max_iterations} ---")

        # 等待图像稳定
        collector.execute_action(
            action="wait",
            content=str(max(0.0, settle_wait_s)),
            step_instruction="等待图像稳定"
        )

        # 获取当前截图并计算清晰度
        screenshot = collector.get_observation()
        collector.last_screenshot = screenshot
        probe_step_pixels = current_step_pixels if use_adaptive_strategy else int(drap_steps)
        drag_unit = probe_step_pixels / screenshot.width
        print(f"本轮探测步长: {probe_step_pixels}px")

        # 对于FID算法，需要参考图像（前一张图像）
        if algorithm == 5:
            if previous_screenshot is None:
                # 第一次迭代，先获取参考图像，跳过清晰度计算
                previous_screenshot = screenshot
                print("FID算法：获取初始参考图像，从下一次迭代开始比较")
                # 跳过本次清晰度计算，直接进入下一次迭代
                continue
            # 从第二次迭代开始，使用前一张图像作为参考进行比较
            current_sharpness = calculate_image_sharpness(screenshot, check_region, algorithm, previous_screenshot)
            # 更新参考图像为当前图像，供下一次迭代使用
            previous_screenshot = screenshot
        else:
            current_sharpness = calculate_image_sharpness(screenshot, check_region, algorithm)
        if save_dir is not None:
            screenshot.save(os.path.join(save_dir, f"iter{iteration}_curr.png"))
        print(f"当前位置清晰度: {current_sharpness:.2f}")

        # 测试左侧（向下滚动）
        print("测试左侧清晰度（向左拖拽）...")
        collector.execute_action(
            action="dragTo",
            step_instruction="Try:向左调焦测试清晰度",
            start_x=move_x,
            start_y=move_y,
            end_x=move_x-drag_unit,
            end_y=move_y,
            button="left",
            duration=drag_duration_s
        )
        time.sleep(max(0.0, probe_wait_s))

        screenshot_left = collector.get_observation()
        if algorithm == 5:
            # FID算法：使用当前位置的图像作为参考（因为我们要比较左侧与当前位置）
            left_sharpness = calculate_image_sharpness(screenshot_left, check_region, algorithm, screenshot)
        else:
            left_sharpness = calculate_image_sharpness(screenshot_left, check_region, algorithm)
        if save_dir is not None:
            screenshot_left.save(os.path.join(save_dir, f"iter{iteration}_left.png"))
        print(f"左侧清晰度: {left_sharpness:.2f}")

        # 滚回当前位置（向上滚动/右拖拽）
        collector.execute_action(
            action="dragTo",
            step_instruction="Back:向右调回原来焦距",
            start_x=move_x,
            start_y=move_y,
            end_x=move_x+drag_unit,
            end_y=move_y,
            button="left",
            duration=drag_duration_s
        )
        time.sleep(max(0.0, return_wait_s))

        # 测试右侧（向上滚动）
        print("测试右侧清晰度（向上滚动/右拖拽）...")
        collector.execute_action(
            action="dragTo",
            step_instruction="Try:向右调焦测试清晰度",
            start_x=move_x,
            start_y=move_y,
            end_x=move_x+drag_unit,
            end_y=move_y,
            button="left",
            duration=drag_duration_s
        )
        time.sleep(max(0.0, probe_wait_s))

        screenshot_right = collector.get_observation()
        if algorithm == 5:
            # FID算法：使用当前位置的图像作为参考（因为我们要比较右侧与当前位置）
            right_sharpness = calculate_image_sharpness(screenshot_right, check_region, algorithm, screenshot)
        else:
            right_sharpness = calculate_image_sharpness(screenshot_right, check_region, algorithm)
        if save_dir is not None:
            screenshot_right.save(os.path.join(save_dir, f"iter{iteration}_right.png"))
        print(f"右侧清晰度: {right_sharpness:.2f}")

        # 滚回当前位置（向下滚动/左拖拽）
        collector.execute_action(
            action="dragTo",
            step_instruction="Back:向左调回原来焦距",
            start_x=move_x,
            start_y=move_y,
            end_x=move_x-drag_unit,
            end_y=move_y,
            button="left",
            duration=drag_duration_s
        )
        time.sleep(max(0.0, return_wait_s))

        # 判断是否找到最佳焦距
        # 条件：当前位置清晰度最高，且左右两侧都小于当前位置
        is_best = (current_sharpness >= left_sharpness and
                   current_sharpness >= right_sharpness)

        print(f"\n清晰度比较:")
        print(f"  左侧: {left_sharpness:.2f}")
        print(f"  当前: {current_sharpness:.2f}")
        print(f"  右侧: {right_sharpness:.2f}")
        print(f"  是否最佳: {is_best}")

        if is_best:
            default_action = "stop"
        elif left_sharpness > current_sharpness and left_sharpness > right_sharpness:
            default_action = "move_left"
        elif right_sharpness > current_sharpness and right_sharpness > left_sharpness:
            default_action = "move_right"
        else:
            default_action = "move_left" if left_sharpness > right_sharpness else "move_right"

        if policy_agent is not None:
            decision = policy_agent.choose_focus_step(
                iteration=iteration,
                max_iterations=max_iterations,
                current_sharpness=current_sharpness,
                left_sharpness=left_sharpness,
                right_sharpness=right_sharpness,
                consecutive_best=consecutive_best,
                required_consecutive=required_consecutive,
                default_action=default_action,
                default_step_pixels=int(probe_step_pixels),
            )
            action = decision.action
            step_pixels = decision.step_pixels
        else:
            action = default_action
            step_pixels = int(probe_step_pixels)

        if use_adaptive_strategy:
            best_neighbor = max(left_sharpness, right_sharpness)
            relative_gain = max(0.0, (best_neighbor - current_sharpness) / max(abs(current_sharpness), 1.0))
            if is_best:
                next_step = max(adaptive_min_step, int(round(current_step_pixels * adaptive_shrink)))
                print(f"Adaptive focus: near peak, shrink step {current_step_pixels}px -> {next_step}px")
                current_step_pixels = next_step
            elif action in {"move_left", "move_right"}:
                if last_move_direction is not None and action != last_move_direction:
                    next_step = max(adaptive_min_step, int(round(current_step_pixels * adaptive_shrink)))
                    print(
                        f"Adaptive focus: direction changed {last_move_direction}->{action}, "
                        f"shrink step {current_step_pixels}px -> {next_step}px"
                    )
                    current_step_pixels = next_step
                elif relative_gain >= adaptive_improvement_threshold:
                    next_step = min(adaptive_max_step, int(round(current_step_pixels * adaptive_growth)))
                    print(
                        f"Adaptive focus: clear improvement gain={relative_gain:.3f}, "
                        f"grow step {current_step_pixels}px -> {next_step}px"
                    )
                    current_step_pixels = next_step
                else:
                    next_step = max(adaptive_min_step, int(round(current_step_pixels * adaptive_shrink)))
                    print(
                        f"Adaptive focus: weak improvement gain={relative_gain:.3f}, "
                        f"shrink step {current_step_pixels}px -> {next_step}px"
                    )
                    current_step_pixels = next_step
                step_pixels = max(adaptive_min_step, min(adaptive_max_step, int(step_pixels)))
                last_move_direction = action

        if is_best:
            if action in {"move_left", "move_right"}:
                # 模型允许在“局部最优”处继续探索，避免过早停止。
                consecutive_best = 0
                decision_drag_unit = step_pixels / screenshot.width
                if action == "move_left":
                    print(f"Decision(model): 继续探索，向左调焦 step_pixels={step_pixels} ...")
                    collector.execute_action(
                        action="dragTo",
                        step_instruction=f"Decision(model):继续探索-向左 step={step_pixels}px",
                        start_x=move_x,
                        start_y=move_y,
                        end_x=move_x - decision_drag_unit,
                        end_y=move_y,
                        button="left",
                        duration=drag_duration_s
                    )
                else:
                    print(f"Decision(model): 继续探索，向右调焦 step_pixels={step_pixels} ...")
                    collector.execute_action(
                        action="dragTo",
                        step_instruction=f"Decision(model):继续探索-向右 step={step_pixels}px",
                        start_x=move_x,
                        start_y=move_y,
                        end_x=move_x + decision_drag_unit,
                        end_y=move_y,
                        button="left",
                        duration=drag_duration_s
                    )
            else:
                consecutive_best += 1
                print(f"  连续最佳次数: {consecutive_best}/{required_consecutive}")
                if consecutive_best >= required_consecutive:
                    print("\n" + "=" * 50)
                    print("[OK] 找到最佳焦距位置！")
                    print(f"最佳清晰度分数: {current_sharpness:.2f}")
                    print("=" * 50)
                    elapsed_ms = int((time.perf_counter() - run_started) * 1000)
                    _set_last_focus_stats(
                        {
                            "strategy": str(focus_strategy),
                            "iterations": int(iteration),
                            "max_iterations": int(max_iterations),
                            "elapsed_ms": elapsed_ms,
                            "best_sharpness": float(current_sharpness),
                            "found": True,
                            "drap_steps": int(drap_steps),
                        }
                    )
                    return True, current_sharpness
                if action == "stop":
                    print("Decision(model): best peak detected, wait for confirmation in next iteration.")
                else:
                    print(f"Decision(model): stay at current focus position (step_pixels={step_pixels}).")
        else:
            consecutive_best = 0
            if action == "stop":
                print("Decision(model): stop current focus search loop.")
                elapsed_ms = int((time.perf_counter() - run_started) * 1000)
                _set_last_focus_stats(
                    {
                        "strategy": str(focus_strategy),
                        "iterations": int(iteration),
                        "max_iterations": int(max_iterations),
                        "elapsed_ms": elapsed_ms,
                        "best_sharpness": float(current_sharpness),
                        "found": False,
                        "drap_steps": int(drap_steps),
                    }
                )
                return False, current_sharpness
            if action == "stay":
                print(f"Decision(model): stay at current focus position (step_pixels={step_pixels}).")
            elif action == "move_left":
                decision_drag_unit = step_pixels / screenshot.width
                print(f"Decision:向左调焦 step_pixels={step_pixels} ...")
                collector.execute_action(
                    action="dragTo",
                    step_instruction=f"Decision:向左调焦 step={step_pixels}px",
                    start_x=move_x,
                    start_y=move_y,
                    end_x=move_x - decision_drag_unit,
                    end_y=move_y,
                    button="left",
                    duration=drag_duration_s
                )
            else:  # move_right
                decision_drag_unit = step_pixels / screenshot.width
                print(f"Decision:向右调焦 step_pixels={step_pixels} ...")
                collector.execute_action(
                    action="dragTo",
                    step_instruction=f"Decision:向右调焦 step={step_pixels}px",
                    start_x=move_x,
                    start_y=move_y,
                    end_x=move_x + decision_drag_unit,
                    end_y=move_y,
                    button="left",
                    duration=drag_duration_s
                )

        time.sleep(max(0.0, post_iteration_wait_s))

    print("\n" + "=" * 50)
    print("[WARN] 达到最大迭代次数，未找到最佳焦距")
    print("=" * 50)
    elapsed_ms = int((time.perf_counter() - run_started) * 1000)
    _set_last_focus_stats(
        {
            "strategy": str(focus_strategy),
            "iterations": int(iteration),
            "max_iterations": int(max_iterations),
            "elapsed_ms": elapsed_ms,
            "best_sharpness": float(current_sharpness),
            "found": False,
            "drap_steps": int(drap_steps),
        }
    )
    return False, current_sharpness

# 测试函数
if __name__ == "__main__":
    # 这里可以添加测试代码
    print("=" * 50)
    print("焦距测试模块")
    print("=" * 50)
    print("\n支持的清晰度评估算法：")
    print("  1 - Laplacian（拉普拉斯方差法）- 默认，快速且有效")
    print("  2 - Tenengrad（基于Sobel算子）")
    print("  3 - Brenner梯度")
    print("  4 - 方差法")
    print("  5 - FID（Fréchet Inception Distance，简化版）")
    print("\n使用方法：")
    print("1. 导入 find_best_focus_with_scroll 函数")
    print("2. 传入 TrajectoryCollector 实例和相关参数")
    print("3. 设置 algorithm 参数选择算法（1-5）")
    print("4. 函数会自动进行滚轮微调并找到最佳焦距")
    print("=" * 50)

