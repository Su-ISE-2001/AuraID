"""
自动化轨迹采集脚本
基于 desktop_gradio_frontend.py 的核心功能，实现无UI的轨迹采集
"""


import time
from trajectory_collector import create_collector
from cv_utils.coordinate_utils import generate_random_point_in_circle, generate_random_point_in_rectangle
from cv_utils.img_utils import wait_for_auto_focus, select_sample_from_sem, is_image_over_exposed, is_capture_complete
from cv_utils.focus_utils import find_best_focus_with_scroll 

# ==================== 主函数示例 ====================
if __name__ == "__main__":
    # 配置参数
    ROOT_DIR = "./save_human_data"
    SERVER_PATH = "http://10.204.68.88:8003"  # 后端服务器地址
    APPLICATION = "chrome"
    QUERY = "自动化轨迹采集测试"
    USERNAME = "auto_user"
    
    # 创建轨迹采集器
    collector = create_collector(
        root_dir=ROOT_DIR,
        server_path=SERVER_PATH,
        application=APPLICATION,
        query=QUERY,
        username=USERNAME
    )
    
    # ========== 第一步和第三步循环：选择区域并找到样品 ==========
    max_retries = 5  # 最大重试次数
    retry_count = 0
    sample_found = False
    
    while retry_count < max_retries and not sample_found:
        retry_count += 1
        print(f"\n{'=' * 50}")
        print(f"尝试 {retry_count}/{max_retries}: 选择区域并寻找样品")
        print(f"{'=' * 50}\n")
        
        # ========== 第一步操作：选择导航相机视角中的某个区域 ==========
        # 1. 生成随机的圆形坐标0.811, 0.195
        center_x = 0.811
        center_y = 0.195
        radius = 0.01   #这里边长还没有确定，先写死
        double_click_x, double_click_y = generate_random_point_in_circle(center_x, center_y, radius)
        print(f"随机生成的圆形坐标: x={double_click_x}, y={double_click_y}")
        # 2. 执行点击操作
        collector.execute_action(
            action="doubleClick",
            x=double_click_x,
            y=double_click_y,
            step_instruction="选择导航相机视角中的某个区域，进行双击选择"
        )
        time.sleep(5.0)

        #===========第二步操作===========
        # 1.点击自动对焦进行自动对焦操作0.964, 0.516
        auto_focus_x, auto_focus_y = generate_random_point_in_rectangle()   #随机生成自动对焦按钮坐标  
        print(f"随机生成的自动对焦按钮坐标: x={auto_focus_x}, y={auto_focus_y}")
        collector.execute_action(
            action="click",
            x=auto_focus_x,
            y=auto_focus_y,
            step_instruction="图像不是足够清晰，点击对焦开始自动对焦"
        )
        # 2. 循环检测红色，如果是红色就发送wait
        # 先运行这个来找到红色像素的位置
        collector.execute_action(
            action="wait",
            content=str(1.0),
            step_instruction="等待1秒"
        )
        wait_for_auto_focus(
            collector=collector,
            check_interval=1.0,                   # 每1秒检测一次
            max_wait=300.0                        # 最大等待5分钟
        )

        time.sleep(2.0)

        # ========== 第三步操作：选择样品区域 ==========
        # 1. 获取当前截图
        screenshot = collector.get_observation()
        collector.last_screenshot = screenshot
        
        # 2. 使用图像处理选择样品区域
        sample_x, sample_y = select_sample_from_sem(
            screenshot=screenshot,
            crop_region=(0.106, 0.079, 0.585, 0.841),  # 裁剪区域（归一化坐标）
            threshold_value=110,  # 固定阈值，根据test_cv.py中的值
            min_contour_area=100,  # 最小轮廓面积
            top_n=5  # 选择面积最大的前5个轮廓，然后随机选择一个
        )
        
        if sample_x is not None and sample_y is not None:
            print(f"[OK] 找到有效样品区域！坐标: x={sample_x:.3f}, y={sample_y:.3f}")
            # 3. 执行点击操作选择样品
            collector.execute_action(
                action="doubleClick",
                x=sample_x,
                y=sample_y,
                step_instruction="在SEM图像中选择一个样品区域进行拍摄"
            )
            sample_found = True
            print(f"样品选择成功，共尝试 {retry_count} 次")
        else:
            print(f"[WARN] 未找到有效的样品区域（尝试 {retry_count}/{max_retries}）")
            if retry_count < max_retries:
                print("返回第一步，重新选择区域...")
                time.sleep(2.0)  # 等待一下再重试
            else:
                print(f"已达到最大重试次数 ({max_retries})，停止尝试")
                print("警告：无法找到有效的样品区域，跳过样品选择步骤")
    
    # #===========第四步操作===========
    # 1. 切换放大倍数
    magnification_x, magnification_y = generate_random_point_in_rectangle(       #(0.233, 0.896，0.243, 0.906
        left=0.233,
        top=0.896,
        right=0.243,
        bottom=0.906
    )
    print(f"随机生成的放大倍数按钮坐标: x={magnification_x:.3f}, y={magnification_y:.3f}")
    collector.execute_action(
        action="click",
        x=magnification_x,
        y=magnification_y,
        step_instruction="切换放大倍数"
    )
    time.sleep(2.0)
    # 2.选择放大倍数为10000倍
    magnification_10000_x, magnification_10000_y     = generate_random_point_in_rectangle(       #0.235, 0.831,0.251, 0.839
        left=0.235,
        top=0.831,
        right=0.251,
        bottom=0.839
    )
    print(f"随机生成的放大倍数按钮坐标: x={magnification_10000_x:.3f}, y={magnification_10000_y:.3f}")
    collector.execute_action(
        action="click",
        x=magnification_10000_x,
        y=magnification_10000_y,
        step_instruction="选择放大倍数为10000倍"
    )
    time.sleep(2.0)
    #===========第五步操作,判断当前图像是否清晰，然后如果不清晰切换为se模式 ===========
    # 1. 获取当前截图
    screenshot = collector.get_observation()
    collector.last_screenshot = screenshot
    # 2. 使用图像处理判断当前图像是否清晰
  #  is_clear = is_image_clear(screenshot)
    is_clear = False      # 先写死为不清晰
    if not is_clear:
        print("当前图像不清晰，切换为se模式")
        se_mode_x, se_mode_y = generate_random_point_in_rectangle(       #0.056, 0.059,.086, 0.069
            left=0.056,
            top=0.059,
            right=0.086,
            bottom=0.069
        )
        collector.execute_action(
            action="click",
            x=se_mode_x,
            y=se_mode_y,
            step_instruction="图片不清晰，切换为se模式"
        )
        time.sleep(2.0)
        # 3. 选择se低增益模式
        se_low_gain_x, se_low_gain_y = generate_random_point_in_rectangle(       #0.684, 0.422，0.718, 0.439
            left=0.684,
            top=0.422,
            right=0.718,
            bottom=0.439
        )
        collector.execute_action(
            action="click",
            x=se_low_gain_x,
            y=se_low_gain_y,
            step_instruction="点击se低增益模式"
        )
        #4. 调整se增益倍率
        #现在开始补充这个判断，如果图像亮度总和过曝，就停止调整，要调整回来
        # 1.首先将进度条拖动到中心位置
        drag_start_x, drag_start_y = generate_random_point_in_rectangle(       #0.742, 0.420,0.745, 0.431
                left=0.742,
                top=0.420,
                right=0.745,
                bottom=0.431
            )
        drag_end_x, drag_end_y = generate_random_point_in_rectangle(       #(0.812, 0.420)0.817, 0.431)
                left=0.812,
                top=0.420,
                right=0.817,
                bottom=0.420
            )
        collector.execute_action(
                action="dragTo",
                step_instruction="拖动进度条到中心位置",
                start_x=drag_start_x,
                start_y=drag_start_y,
                end_x=drag_end_x,
                end_y=drag_end_y,
                button="left",
                duration=1.0
            )
        collector.execute_action(
                action="wait",
                content=str(1.0),
                step_instruction="sem设备的图像成像没有稳定,等待1秒进行判断"
            )
            
        screenshot = collector.get_observation()
        collector.last_screenshot = screenshot
        # 2. 使用图像处理判断当前图像是否过曝的同时还需要判断图像是否可以看得清楚

        #4. 调整se增益倍率 - 循环调整直到曝光正常0.815, 0.425
        # 定义进度条的拖动区域和步进距离
        progress_bar_center_x = 0.815  # 进度条中心位置（归一化）
        progress_bar_y = 0.425  # 进度条Y坐标（归一化）
        step_size = 0.0015  # 每次调整的步进距离（归一化坐标，对应约19像素）

        offset = 0.005  # 前移偏移量（归一化坐标，约6像素）
        drag_start_x = drag_end_x - offset  # 从拖动结束位置稍微往前移动
        drag_start_y = progress_bar_y


        # 最大调整次数，避免无限循环
        max_adjustments = 30
        adjustment_count = 0

        print("开始循环调整增益...")

        while adjustment_count < max_adjustments:
            # 等待图像稳定
            collector.execute_action(
                action="wait",
                content=str(1.0),
                step_instruction="等待图像稳定"
            )
            
            # 获取当前截图并检测曝光
            screenshot = collector.get_observation()
            collector.last_screenshot = screenshot
            
            exposure_result = is_image_over_exposed(
                screenshot, 
                check_region=(0.106, 0.079, 0.585, 0.841),
                over_threshold=200, 
                over_exposed_ratio=0.3,
                under_threshold=90, 
                under_exposed_ratio=0.3
            )
            
            print(f"调整次数: {adjustment_count + 1}/{max_adjustments}")
            print(f"曝光状态: {exposure_result['message']}")
            
            # 如果曝光正常，退出循环
            if exposure_result['is_ok']:
                print("图像曝光正常，停止调整")
                break
            
            # 计算拖动方向和目标位置
            if exposure_result['is_over_exposed']:
                # 过曝：向后拖动（减小增益，x坐标减小）
                drag_end_x = drag_start_x - step_size
                direction = "减小"
            elif exposure_result['is_under_exposed']:
                # 欠曝：向前拖动（增大增益，x坐标增大）
                drag_end_x = drag_start_x + step_size
                direction = "增大"
            else:
                # 理论上不会到这里，但为了安全
                break
            
            # 限制拖动范围（避免超出进度条范围）
            #drag_end_x = max(0.924, min(0.934, drag_end_x))  # 限制在进度条范围内 (0.924, 0.425)~(0.934, 0.425)
            drag_end_y = drag_start_y  # Y坐标保持不变
            
            print(f"{direction}增益: 从 ({drag_start_x:.3f}, {drag_start_y:.3f}) 拖动到 ({drag_end_x:.3f}, {drag_end_y:.3f})")
            
            # 执行拖动操作
            collector.execute_action(
                action="dragTo",
                step_instruction=f"{direction}增益调整",
                start_x=drag_start_x,
                start_y=drag_start_y,
                end_x=drag_end_x,
                end_y=drag_end_y,
                button="left",
                duration=1.0  # 拖动时间可以短一些
            )
            
            # 更新起始位置为当前结束位置，下次从当前位置继续拖动
            drag_start_x = drag_end_x
            adjustment_count += 1

        if adjustment_count >= max_adjustments:
            print(f"警告：已达到最大调整次数 ({max_adjustments})，停止调整")
        else:
            print(f"增益调整完成，共调整 {adjustment_count} 次")
        #5.执行自动对焦操作
        auto_focus_x, auto_focus_y = generate_random_point_in_rectangle()   #随机生成自动对焦按钮坐标  
        print(f"随机生成的自动对焦按钮坐标: x={auto_focus_x}, y={auto_focus_y}")
        collector.execute_action(
                action="click",
                x=auto_focus_x,
                y=auto_focus_y,
                step_instruction="图像不是足够清晰，点击对焦开始自动对焦"
            )
            # 2. 循环检测红色，如果是红色就发送wait
            # 先运行这个来找到红色像素的位置
        collector.execute_action(
                action="wait",
                content=str(1.0),
                step_instruction="等待2秒"
            )
        wait_for_auto_focus(
                collector=collector,
                check_interval=1.0,                   # 每1秒检测一次
                max_wait=300.0                        # 最大等待5分钟
            )

        # time.sleep(2.0)
    #6. 寻找最佳焦距（使用滚轮微调）
    # 算法选择：1-Laplacian, 2-Tenengrad, 3-Brenner, 4-方差法, 5-FID
        algorithm = 2 #  默认使用Tenengrad算法，可以根据需要修改为1-5之间的数字
        best_found, best_sharpness = find_best_focus_with_scroll(
            collector=collector,
            focus_control_region=(0.732, 0.525, 0.735, 0.533),  # 焦距微调控制区域
            check_region=(0.106, 0.079, 0.585, 0.841),  # 清晰度检测区域（SEM图像区域）
            scroll_steps=500,  # 每次滚轮滚动的步数
            max_iterations=50,  # 最大迭代次数
            algorithm=algorithm  # 清晰度评估算法编号（1-5）
        )    
        if best_found:
            print(f"[OK] 最佳焦距已找到，清晰度分数: {best_sharpness:.2f}")
        else:
            print(f"[WARN] 未找到最佳焦距，当前清晰度分数: {best_sharpness:.2f}")
    
    #7. 执行拍摄操作
    # 保存拍摄前的图像作为前一张图像
    previous_screenshot = collector.get_observation()
    collector.last_screenshot = previous_screenshot
    
    capture_x, capture_y = generate_random_point_in_rectangle(       #0.943, 0.463,(0.992, 0.488)
        left=0.943,
        top=0.463,
        right=0.992,
        bottom=0.488
    )
    collector.execute_action(
        action="click",
        x=capture_x,
        y=capture_y,
        step_instruction="执行拍摄操作"
    )
    time.sleep(2.0)
    
    #8.这里需要判断一下拍摄是否完成，如果没有完成就执行等待操作，完成就执行下一步操作
    # 循环检测直到拍摄完成
    max_wait_iterations = 300  # 最多等待300次（每次1秒，共5分钟）
    wait_count = 0
    
    while wait_count < max_wait_iterations:
        # 获取当前图像
        current_screenshot = collector.get_observation()
        collector.last_screenshot = current_screenshot
        
        # 判断拍摄是否完成（比较当前图像和前一张图像(0.105, 0.076)(0.583, 0.926)
        capture_complete = is_capture_complete(
            current_screenshot=current_screenshot,
            previous_screenshot=previous_screenshot,
            check_region=(0.105, 0.076, 0.583, 0.926)
        )
        
        if capture_complete:
            print("[OK] 拍摄完成，执行下一步操作")
            break
        else:
            print(f"[WARN] 拍摄未完成，等待中... (第 {wait_count + 1}/{max_wait_iterations} 次检测)")
            # 更新前一张图像为当前图像，用于下次比较
            previous_screenshot = current_screenshot
            collector.execute_action(
                action="wait",
                content=str(1.0),
                step_instruction="拍摄未完成，等待拍摄完成"
            )
            wait_count += 1
    
    if wait_count >= max_wait_iterations:
        print("[WARN] 警告：等待拍摄完成超时，继续执行下一步")
    
    time.sleep(2.0)
    
    #9. 执行保存操作
    save_x, save_y = generate_random_point_in_rectangle(       #(0.583, 0.926)0.991, 0.090
        left=0.991,
        top=0.090,
        right=0.991,
        bottom=0.090
    )
    collector.execute_action(
        action="click",
        x=save_x,
        y=save_y,
        step_instruction="执行保存操作"
    )
    time.sleep(2.0)
    #10. 执行确定操作
    confirm_x, confirm_y = generate_random_point_in_rectangle(       #(0.580, 0.580)(0.609, 0.602)
        left=0.580,
        top=0.580,
        right=0.609,
        bottom=0.602
    )
    collector.execute_action(
        action="click",
        x=confirm_x,
        y=confirm_y,
        step_instruction="执行确定操作"
    )
    #11. 回归初始化，切换回视频模式
    return_to_initial_x, return_to_initial_y = generate_random_point_in_rectangle(       #(0.942, 0.431)(0.993, 0.459)
        left=0.942,
        top=0.431,
        right=0.993,
        bottom=0.459
    )
    collector.execute_action(
        action="click",
        x=return_to_initial_x,
        y=return_to_initial_y,
        step_instruction="回归初始化，切换回视频模式"
    )
    time.sleep(2.0)
    #12. 关闭se模式
    # video_mode_x, video_mode_y = generate_random_point_in_rectangle(       #0.036, 0.065
    #     left=0.036,
    #     top=0.065,
    #     right=0.036,
    #     bottom=0.065
    # )
    # collector.execute_action(
    #     action="click",
    #     x=video_mode_x,
    #     y=video_mode_y,
    #     step_instruction="关闭se模式"
    # )
    # time.sleep(2.0)

    # 结束采集
    collector.end_collect()
    
    print("=" * 50)
    print("轨迹采集完成！")
    print(f"轨迹保存路径: {collector.trajectory_dir}")
    print("=" * 50)
