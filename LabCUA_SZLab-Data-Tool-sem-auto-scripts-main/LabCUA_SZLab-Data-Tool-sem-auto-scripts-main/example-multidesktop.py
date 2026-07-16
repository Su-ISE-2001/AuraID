"""
自动化轨迹采集脚本 - 多桌面混合序列版
功能：在同一条轨迹序列中，按顺序切换控制不同的桌面
"""

import time
from trajectory_collector import create_collector
from cv_utils.coordinate_utils import generate_random_point_in_circle, generate_random_point_in_rectangle

# ==================== 桌面配置 ====================
# 定义每个桌面的标识符和对应的地址
# 格式: "别名": "http://IP:PORT"
DESKTOPS = {
    # 物理机是同一台，但端口不同，对应不同的屏幕
    "All_Screen": "http://127.0.0.1:8001",   # 对应 Monitor 0
    "Main_Screen": "http://127.0.0.1:8002",   # 对应 Monitor 0
    "Extended_Screen": "http://127.0.0.1:8003", # 对应 Monitor 1
}

def switch_desktop_target(collector, desktop_name):
    
    """
    切换采集器的目标服务器地址
    """
    if desktop_name not in DESKTOPS:
        raise ValueError(f"未知的桌面名称: {desktop_name}")
    
    target_url = DESKTOPS[desktop_name]
    
    # 核心逻辑：直接修改 collector 实例内部的 server_path
    # 这样后续的 execute_action 和 get_observation 都会发送到新地址
    # 但所有的操作记录依然保存在同一个 collector 实例的轨迹文件中
    collector.server_path = target_url
    
    print(f"\n>>> 切换控制目标 -> [{desktop_name}] ({target_url})")
    time.sleep(1.0) # 切换后稍作等待，防止网络请求过快

# ==================== 主函数 ====================
if __name__ == "__main__":
    # 1. 初始化配置 (使用第一个桌面作为初始连接对象)
    initial_desktop = "All_Screen"
    
    ROOT_DIR = "./save_human_data_mixed"
    APPLICATION = "chrome"
    QUERY = "跨桌面协同操作测试"
    USERNAME = "auto_user_mixed"
    
    # 创建唯一的采集器实例 (保证是一条完整的序列)
    collector = create_collector(
        root_dir=ROOT_DIR,
        server_path=DESKTOPS[initial_desktop], 
        application=APPLICATION,
        query=QUERY,
        username=USERNAME
    )
    
    print(f"{'=' * 50}")
    print(f"开始采集：跨桌面混合序列")
    print(f"{'=' * 50}\n")

    try:
        # ==================== 步骤 1: 在 主屏幕 上操作 ====================
        # 此时 collector 默认连的是 Main_Screen

        # 1.1 获取截图 (记录当前桌面的状态)
        screenshot = collector.get_observation()
        collector.last_screenshot = screenshot

        # 1.0 执行操作：moveTo
        dx, dy = 1280 / collector.last_screenshot.width, 800 / collector.last_screenshot.height
        dx, dy = 0.25, 0.5
        print(f"[步骤1 @ 主屏幕] 移动: ({dx:.3f}, {dy:.3f})")
        collector.execute_action(
            action="moveTo",
            x=dx,
            y=dy,
            step_instruction="[主屏幕] 移动"
        )
        time.sleep(2.0)

        # # ==================== 步骤 2: 切换到 扩展屏幕 上操作 ====================
        # switch_desktop_target(collector, "Extended_Screen")
        #
        # # 2.1 获取新桌面的截图 (这一步很重要，因为视角变了)
        # screenshot = collector.get_observation()
        # collector.last_screenshot = screenshot
        dx, dy = (960+2560) / collector.last_screenshot.width, 540 / collector.last_screenshot.height
        dx, dy = 0.75, 0.5
        print(f"[步骤1 @ 扩展屏幕] 移动: ({dx:.3f}, {dy:.3f})")
        collector.execute_action(
            action="moveTo",
            x=dx,
            y=dy,
            step_instruction="[扩展屏幕] 移动"
        )
        time.sleep(2.0)
        dx, dy = (0.9*1920+2560) / collector.last_screenshot.width, 0.9 * 1080 / collector.last_screenshot.height
        dx, dy = (0.9*1920+1920) / collector.last_screenshot.width, 0.9 * 1080 / collector.last_screenshot.height
        print(f"[步骤1 @ 扩展屏幕] 移动: ({dx:.3f}, {dy:.3f})")
        collector.execute_action(
            action="moveTo",
            x=dx,
            y=dy,
            step_instruction="[扩展屏幕] 移动"
        )
        time.sleep(2.0)
        breakpoint()
        
        # 1.2 执行操作：随机点击
        dx, dy = 0.499554, 0.26375
        print(f"[步骤1 @ 主屏幕] 执行点击: ({dx:.3f}, {dy:.3f})")
        collector.execute_action(
            action="click",
            x=dx,
            y=dy,
            step_instruction="[主屏幕] 缩小界面"
        )
        time.sleep(1.0)
        dx, dy = 0.069643, 0.254375
        print(f"[步骤1 @ 主屏幕] 执行点击: ({dx:.3f}, {dy:.3f})")
        collector.execute_action(
            action="click",
            x=dx,
            y=dy,
            step_instruction="[主屏幕] 缩小界面"
        )
        time.sleep(1.0)
        dx, dy = 0.065402, 0.808125
        print(f"[步骤1 @ 主屏幕] 执行点击: ({dx:.3f}, {dy:.3f})")
        collector.execute_action(
            action="click",
            x=dx,
            y=dy,
            step_instruction="[主屏幕] 缩小界面"
        )
        time.sleep(1.0)
        dx, dy = 0.491741, 0.803125
        print(f"[步骤1 @ 主屏幕] 执行点击: ({dx:.3f}, {dy:.3f})")
        collector.execute_action(
            action="click",
            x=dx,
            y=dy,
            step_instruction="[主屏幕] 缩小界面"
        )
        time.sleep(1.0)

        # 1.3 执行操作：拖拽
        drag_start_x, drag_start_y = 0.210045, 0.324375
        drag_end_x, drag_end_y = 0.211161, 0.41375

        print(f"[步骤2 @ 主屏幕] 执行向下拖拽: ({dx:.3f}, {dy:.3f})")
        collector.execute_action(
            action="dragTo",
            step_instruction="拖拽窗口",
            start_x=drag_start_x,
            start_y=drag_start_y,
            end_x=drag_end_x,
            end_y=drag_end_y,
            button="left",
            duration=1.0
        )
        time.sleep(1.0)

        # 1.4 执行操作：拖拽
        drag_start_x, drag_start_y = 0.251563, 0.47875
        drag_end_x, drag_end_y = 0.301786, 0.474375

        print(f"[步骤3 @ 主屏幕] 执行向上拖拽: ({dx:.3f}, {dy:.3f})")
        collector.execute_action(
            action="dragTo",
            step_instruction="拖拽窗口",
            start_x=drag_start_x,
            start_y=drag_start_y,
            end_x=drag_end_x,
            end_y=drag_end_y,
            button="left",
            duration=1.0
        )
        time.sleep(1.0)

        # 1.5 执行操作：点击
        dx, dy = 0.87567, 0.66125
        print(f"[步骤4 @ 主屏幕] 执行点击: ({dx:.3f}, {dy:.3f})")
        collector.execute_action(
            action="click",
            x=dx,
            y=dy,
            step_instruction="[主屏幕] 放大界面"
        )
        time.sleep(1.0)
        dx, dy = 0.893527, 0.596875
        print(f"[步骤4 @ 主屏幕] 执行点击: ({dx:.3f}, {dy:.3f})")
        collector.execute_action(
            action="click",
            x=dx,
            y=dy,
            step_instruction="[主屏幕] 放大界面"
        )
        time.sleep(1.0)
        dx, dy = 0.637723, 0.17625
        print(f"[步骤4 @ 主屏幕] 执行点击: ({dx:.3f}, {dy:.3f})")
        collector.execute_action(
            action="click",
            x=dx,
            y=dy,
            step_instruction="[主屏幕] 放大界面"
        )
        time.sleep(1.0)
        dx, dy = 0.954241, 0.16375
        print(f"[步骤4 @ 主屏幕] 执行点击: ({dx:.3f}, {dy:.3f})")
        collector.execute_action(
            action="click",
            x=dx,
            y=dy,
            step_instruction="[主屏幕] 放大界面"
        )
        time.sleep(1.0)
        dx, dy = 0.952902, 0.52875
        print(f"[步骤4 @ 主屏幕] 执行点击: ({dx:.3f}, {dy:.3f})")
        collector.execute_action(
            action="click",
            x=dx,
            y=dy,
            step_instruction="[主屏幕] 放大界面"
        )
        time.sleep(1.0)
        dx, dy = 0.64375, 0.516875
        print(f"[步骤4 @ 主屏幕] 执行点击: ({dx:.3f}, {dy:.3f})")
        collector.execute_action(
            action="click",
            x=dx,
            y=dy,
            step_instruction="[主屏幕] 放大界面"
        )
        time.sleep(1.0)
        dx, dy = 0.469196, 0.210625
        print(f"[步骤4 @ 主屏幕] 执行点击: ({dx:.3f}, {dy:.3f})")
        collector.execute_action(
            action="click",
            x=dx,
            y=dy,
            step_instruction="[主屏幕] 放大界面"
        )
        time.sleep(1.0)


        # 1.4 执行操作：拖拽
        drag_start_x, drag_start_y = 0.730357, 0.200625
        drag_end_x, drag_end_y = 0.733929, 0.29
        print(f"[步骤3 @ 主屏幕] 执行向上拖拽: ({dx:.3f}, {dy:.3f})")
        collector.execute_action(
            action="dragTo",
            step_instruction="拖拽窗口",
            start_x=drag_start_x,
            start_y=drag_start_y,
            end_x=drag_end_x,
            end_y=drag_end_y,
            button="left",
            duration=1.0
        )
        time.sleep(1.0)
        drag_start_x, drag_start_y = 0.751116, 0.315
        drag_end_x, drag_end_y = 0.797545, 0.31
        print(f"[步骤3 @ 主屏幕] 执行向上拖拽: ({dx:.3f}, {dy:.3f})")
        collector.execute_action(
            action="dragTo",
            step_instruction="拖拽窗口",
            start_x=drag_start_x,
            start_y=drag_start_y,
            end_x=drag_end_x,
            end_y=drag_end_y,
            button="left",
            duration=1.0
        )
        time.sleep(1.0)

        breakpoint()

        # ==================== 步骤 2: 切换到 扩展屏幕 上操作 ====================

        # 2.1 获取截图 (记录当前桌面的状态)
        screenshot = collector.get_observation()
        collector.last_screenshot = screenshot

        # 2.2 执行操作：随机点击
        center_x, center_y = 0.983705, 0.01375
        dx, dy = generate_random_point_in_circle(center_x, center_y, 0.01)

        print(f"[步骤1 @ 主屏幕] 执行点击: ({dx:.3f}, {dy:.3f})")
        collector.execute_action(
            action="click",
            x=dx,
            y=dy,
            step_instruction="[主屏幕] 缩小界面"
        )
        time.sleep(2.0)

        # 2.3 执行操作：拖拽
        drag_start_x, drag_start_y = 0.755804, 0.058125
        drag_end_x, drag_end_y = 0.757143, 0.03125

        print(f"[步骤2 @ 主屏幕] 执行向下拖拽: ({dx:.3f}, {dy:.3f})")
        collector.execute_action(
            action="dragTo",
            step_instruction="拖拽窗口",
            start_x=drag_start_x,
            start_y=drag_start_y,
            end_x=drag_end_x,
            end_y=drag_end_y,
            button="left",
            duration=2.0
        )
        time.sleep(2.0)

        # 2.4 执行操作：拖拽
        drag_start_x, drag_start_y = 0.757143, 0.030625
        drag_end_x, drag_end_y = 0.757366, 0.058125

        print(f"[步骤3 @ 主屏幕] 执行向上拖拽: ({dx:.3f}, {dy:.3f})")
        collector.execute_action(
            action="dragTo",
            step_instruction="拖拽窗口",
            start_x=drag_start_x,
            start_y=drag_start_y,
            end_x=drag_end_x,
            end_y=drag_end_y,
            button="left",
            duration=2.0
        )
        time.sleep(2.0)

        # 2.5 执行操作：放大
        center_x, center_y = 0.916518, 0.055
        dx, dy = generate_random_point_in_circle(center_x, center_y, 0.01)

        print(f"[步骤4 @ 主屏幕] 执行点击: ({dx:.3f}, {dy:.3f})")
        collector.execute_action(
            action="click",
            x=dx,
            y=dy,
            step_instruction="[主屏幕] 放大界面"
        )
        time.sleep(2.0)
        breakpoint()

        # ==================== 步骤 2: 切换到 扩展屏幕 上操作 ====================
        switch_desktop_target(collector, "Extended_Screen")
        
        # 2.1 获取新桌面的截图 (这一步很重要，因为视角变了)
        screenshot = collector.get_observation()
        collector.last_screenshot = screenshot
        
        # 2.2 执行操作：点击某个确认按钮
        mx, my = generate_random_point_in_rectangle(0.5, 0.5, 0.6, 0.6)

        print(f"[步骤2 @ 扩展屏幕] 执行操作: ({mx:.3f}, {my:.3f})")
        collector.execute_action(
            action="click",
            x=mx,
            y=my,
            step_instruction="[扩展屏幕] 点击确认状态"
        )
        
        # 2.3 等待
        collector.execute_action(
            action="wait",
            content="2.0",
            step_instruction="[扩展屏幕] 等待同步"
        )
        time.sleep(2.0)

        # ==================== 步骤 3: 切回 主屏幕 继续操作 ====================
        switch_desktop_target(collector, "Main_Screen")
        
        # 3.1 获取截图
        screenshot = collector.get_observation()
        collector.last_screenshot = screenshot
        
        # 3.2 执行保存操作
        sx, sy = 0.991, 0.090
        print(f"[步骤3 @ 主屏幕] 执行保存: ({sx:.3f}, {sy:.3f})")
        collector.execute_action(
            action="click",
            x=sx,
            y=sy,
            step_instruction="[主屏幕] 点击保存"
        )
        time.sleep(2.0)

    except KeyboardInterrupt as e:
        print(f"\nScript terminated by ESC key: {e}")
    except Exception as e:
        print(f"❌ 运行过程中出错: {e}")
    finally:
        # 结束采集，生成一份包含以上所有步骤的日志文件
        collector.end_collect()
        
        print("\n" + "=" * 50)
        print("轨迹采集完成！")
        print("说明：该轨迹包含了跨越不同桌面的连续操作序列")
        print(f"数据保存路径: {collector.trajectory_dir}")
        print("=" * 50)