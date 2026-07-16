"""
坐标生成工具函数模块
"""

import random
import math


def generate_random_point_in_circle(center_x, center_y, radius):
    """
    在圆形区域内随机生成一个点（归一化坐标）
    
    参数:
        center_x: 圆心x坐标（归一化，0-1之间）
        center_y: 圆心y坐标（归一化，0-1之间）
        radius: 半径（归一化，0-1之间）
    
    返回:
        tuple: (x, y) 归一化坐标
    """
    # 使用极坐标方法在圆形内均匀分布生成点
    # 随机角度 [0, 2π)
    angle = random.uniform(0, 2 * math.pi)
    # 随机半径 [0, radius]，使用平方根确保均匀分布
    r = radius * math.sqrt(random.uniform(0, 1))
    
    # 转换为笛卡尔坐标
    x = center_x + r * math.cos(angle)
    y = center_y + r * math.sin(angle)
    
    # 确保坐标在 [0, 1] 范围内
    x = max(0.0, min(1.0, x))
    y = max(0.0, min(1.0, y))
    
    return x, y


def generate_random_point_in_rectangle(left=0.943, top=0.498, right=0.966, bottom=0.527):
    """
    在矩形区域内随机生成一个点（归一化坐标）
    
    参数:
        left: 矩形左边界（归一化，0-1之间），默认0.943
        top: 矩形上边界（归一化，0-1之间），默认0.498
        right: 矩形右边界（归一化，0-1之间），默认0.966
        bottom: 矩形下边界（归一化，0-1之间），默认0.527
    
    返回:
        tuple: (x, y) 归一化坐标
    
    示例:
        # 在屏幕右上角区域 (0.8, 0.1, 0.95, 0.2) 内随机生成坐标
        x, y = generate_random_point_in_rectangle(0.8, 0.1, 0.95, 0.2)
    """
    # 在矩形内随机生成坐标
    x = random.uniform(left, right)
    y = random.uniform(top, bottom)
    
    return x, y
