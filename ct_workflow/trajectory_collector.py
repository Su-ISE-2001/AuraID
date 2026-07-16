"""
轨迹采集器类模块 - 支持多桌面记录版
"""

import os
import json
import time
import copy
import uuid
import traceback
import threading
from pynput import keyboard
import requests
from datetime import datetime
from PIL import Image
from urllib.parse import urlparse  # 新增：用于解析URL

from constants import (
    TRAJECTORY_TEMPLATE,
    STEP_TEMPLATE,
    OBJECT_TEMPLATE,
    POSITION_ACTIONS,
    CONTENT_ACTIONS,
    MUST_POSITION
)
from cv_utils.general_utils import load_image_from_base64, parse_json_string

stop_event = threading.Event()

def listen_esc_key():
    with keyboard.Listener(
        on_press=lambda key: stop_event.set() if key == keyboard.Key.esc else None
    ) as listener:
        listener.join()

def check_stop_flag():
    if stop_event.is_set():
        raise KeyboardInterrupt("ESC pressed")

class TrajectoryCollector:
    """轨迹采集类，负责执行操作并记录轨迹数据"""
    
    def __init__(self, root_dir, server_path, application="chrome", query="", username="auto"):
        """
        初始化轨迹采集器
        
        参数:
            root_dir: 数据保存根目录
            server_path: 后端服务器路径
            application: 应用名称
            query: 查询指令
            username: 用户名
        """
        self.esc_listener_thread = threading.Thread(target=listen_esc_key, daemon=True)
        self.esc_listener_thread.start()

        self.root_dir = root_dir
        self.server_path = server_path
        self.application = application
        self.query = query
        self.username = username
        
        self.last_screenshot = None
        self.step_num = 0
        self.trajectory_data_per_trajectory = None
        self.start_time = None
        self.trajectory_dir = None
        self.img_dir = None
        self.object_dir = None
        
        # 初始化轨迹数据
        self.start_collect()
    
    def create_traj_folder(self, application, user_name):
        """创建轨迹文件夹"""
        now = datetime.now()
        year = now.year
        month = str(now.month).zfill(2)
        day = str(now.day).zfill(2)
        self.trajectory_dir = os.path.join(
            self.root_dir, 
            f"{year}{month}{day}", 
            user_name, 
            application, 
            str(uuid.uuid4())
        )
        os.makedirs(self.trajectory_dir, exist_ok=True)
        
        img_dir = os.path.join(self.trajectory_dir, "images")
        object_dir = os.path.join(self.trajectory_dir, "objects")
        self.img_dir = img_dir
        self.object_dir = object_dir
        os.makedirs(img_dir, exist_ok=True)
        os.makedirs(object_dir, exist_ok=True)
    
    def start_collect(self):
        """开始采集"""
        try:
            if self.query == "":
                self.query = "自动化轨迹采集"
            
            self.step_num = 0
            self.create_traj_folder(self.application, self.username)
            self.trajectory_data_per_trajectory = copy.deepcopy(TRAJECTORY_TEMPLATE)
            self.trajectory_data_per_trajectory['query'] = self.query
            self.trajectory_data_per_trajectory['application'] = self.application
            self.start_time = time.time()
            
            # 获取初始截图
            screenshot = self.get_observation()
            self.last_screenshot = screenshot
            print(f"轨迹采集已开始，保存路径: {self.trajectory_dir}")
            return True
        except Exception as e:
            print(f"轨迹采集启动失败：{str(e)}")
            print(traceback.print_exc())
            return False
    
    def get_observation(self):
        """获取截图"""
        try:
            # 使用当前的 server_path 发送请求
            response = requests.post(f"{self.server_path}/screenshot", timeout=10)
            response.raise_for_status()
            response_data = response.json()
            if "screenshot" not in response_data:
                raise ValueError(f"响应中缺少 'screenshot' 字段")
            screenshot_bytes = response_data["screenshot"]
            screenshot = load_image_from_base64(screenshot_bytes)
            return screenshot
        except Exception as e:
            raise Exception(f"获取截图失败 [{self.server_path}]: {str(e)}")
    
    def step(self, action_dict, timeout=15):
        """执行操作"""
        try:
            # 使用当前的 server_path 发送请求
            response = requests.post(
                f"{self.server_path}/execute_action",
                json=action_dict,
                timeout=timeout
            )
            response.raise_for_status()
            return response
        except requests.exceptions.Timeout:
            raise Exception(f"操作执行超时（超过{timeout}秒）")
        except requests.exceptions.RequestException as e:
            raise Exception(f"操作执行失败 [{self.server_path}]: {str(e)}")
    
    def save_screenshot_async(self, image_path, screenshot):
        """异步保存截图"""
        def save_task():
            try:
                if screenshot is not None:
                    screenshot.save(image_path, format='PNG')
            except Exception as e:
                print(f"异步保存截图失败: {str(e)}")
        
        thread = threading.Thread(target=save_task, daemon=True)
        thread.start()
    
    def save_json_async(self, file_path, data):
        """异步保存JSON文件"""
        def save_task():
            try:
                with open(file_path, 'w', encoding='utf-8') as f:
                    json.dump(data, f, ensure_ascii=False, indent=4)
            except Exception as e:
                print(f"异步保存JSON失败: {str(e)}")
        
        thread = threading.Thread(target=save_task, daemon=True)
        thread.start()
    
    def _get_server_info(self):
        """解析当前 server_path 的信息"""
        try:
            parsed = urlparse(self.server_path)
            return {
                "url": self.server_path,
                "ip": parsed.hostname,
                "port": parsed.port,
                # 如果 URL 中没有端口，http默认80
                "port_effective": parsed.port if parsed.port else 80
            }
        except:
            return {"url": self.server_path, "error": "parse_failed"}

    def save_info_per_observation(self, element_id, element_info, screenshot=None, step_instruction=""):
        """保存观察信息"""
        trajectory_data_per_observation = copy.deepcopy(STEP_TEMPLATE)
        img_path = os.path.join(self.img_dir, f"step_{self.step_num}.png")
        objects_path = os.path.join(self.object_dir, f"step_{self.step_num}.json")
        
        trajectory_data_per_observation['observation'] = os.path.relpath(img_path, self.trajectory_dir)
        trajectory_data_per_observation['objects'] = os.path.relpath(objects_path, self.trajectory_dir)
        trajectory_data_per_observation['step_instruction'] = step_instruction
        
        # ==========================================================
        # 新增：记录当前操作所属的环境信息 (IP/Port)
        # 这样在回放或训练时，知道这一步操作是针对哪个屏幕/电脑的
        # ==========================================================
        trajectory_data_per_observation['environment'] = self._get_server_info()

        # 处理reference_idx
        if isinstance(element_id, int):
            trajectory_data_per_observation['reference_idx'] = element_id
        else:
            trajectory_data_per_observation['reference_idx'] = 0
        
        # 计算相对运行时间
        if self.start_time is not None:
            elapsed_time = time.time() - self.start_time
            trajectory_data_per_observation['elapsed_time'] = round(elapsed_time, 3)
        else:
            trajectory_data_per_observation['elapsed_time'] = 0.0
        
        # 保存图像（使用历史截图）
        if screenshot is not None:
            self.save_screenshot_async(img_path, screenshot)
            width, height = screenshot.size
        else:
            # 如果没有提供截图，获取新截图
            screenshot = self.get_observation()
            screenshot.save(img_path, format='PNG')
            width, height = screenshot.size
        
        # 保存objects
        if element_info is None or (isinstance(element_info, dict) and len(element_info) == 0):
            element_info = copy.deepcopy(OBJECT_TEMPLATE)
            element_info["id"] = 0
            element_info["bbox"] = [0, 0, 0, 0]
        
        clickable_elements_info = [element_info]
        self.save_json_async(objects_path, clickable_elements_info)
        
        trajectory_data_per_observation['width'] = width
        trajectory_data_per_observation['height'] = height
        return trajectory_data_per_observation, width, height
    
    def execute_action(self, action, x=None, y=None, content="", step_instruction="", 
                       clicks=1, button="left", start_x=None, start_y=None, 
                       end_x=None, end_y=None, duration=1.0):
        """
        执行操作并记录轨迹
        """
        check_stop_flag()
        try:
            # 构建element_info
            element_info = copy.deepcopy(OBJECT_TEMPLATE)
            element_info["id"] = 0
            
            if x is not None and y is not None:
                # 获取屏幕尺寸来计算bbox
                screenshot = self.last_screenshot if self.last_screenshot else self.get_observation()
                width, height = screenshot.size
                center_x = int(x * width)
                center_y = int(y * height)
                element_info["bbox"] = [center_x - 10, center_y - 10, center_x + 10, center_y + 10]
            else:
                element_info["bbox"] = [0, 0, 0, 0]
            
            # 保存观察信息（使用历史截图）
            # 注意：此处会调用 save_info_per_observation，其中会记录当前的 self.server_path
            trajectory_data_per_observation, width, height = self.save_info_per_observation(
                0, element_info, screenshot=self.last_screenshot, step_instruction=step_instruction
            )
            
            # 构建action_details
            if action in ['success', 'fail']:
                action_details = {
                    "name": "terminate",
                    "parameters": {"status": action}
                }
            else:
                action_details = {
                    "name": action,
                    "parameters": {}
                }
            
            # 根据操作类型设置参数
            if action == "dragTo":
                if start_x is not None and start_y is not None and end_x is not None and end_y is not None:
                    action_details["parameters"] = {
                        "start_x": start_x,
                        "start_y": start_y,
                        "end_x": end_x,
                        "end_y": end_y,
                        "button": button,
                        "duration": duration
                    }
                else:
                    raise Exception("拖拽操作需要提供起始和结束坐标")
            
            elif action in POSITION_ACTIONS:
                if x is not None and y is not None:
                    action_details["parameters"] = {
                        "x": x,
                        "y": y
                    }
                    if action == "click" and clicks > 1:
                        action_details["parameters"]["clicks"] = clicks
                    if action == "click" and button != "left":
                        action_details["parameters"]["button"] = button
                else:
                    raise Exception(f"{action}操作需要提供坐标")
            
            if action in CONTENT_ACTIONS and action != "dragTo":
                if content:
                    parameter_type = CONTENT_ACTIONS[action]
                    content_parsed = parse_json_string(content)
                    action_details["parameters"][parameter_type] = content_parsed
            
            # 执行操作
            # 获取IP端口用于日志打印
            server_meta = self._get_server_info()
            server_desc = f"{server_meta['ip']}:{server_meta['port']}"
            
            print(f"[{server_desc}] 执行操作: {action} - {step_instruction}")
            
            # wait操作特殊处理：不发送到后端，直接本地等待
            if action == "wait":
                wait_seconds = float(content) if content else 1.0
                print(f"等待 {wait_seconds} 秒")
                time.sleep(wait_seconds)
                # wait操作也需要获取新截图
                screenshot = self.get_observation()
                self.last_screenshot = screenshot
            else:
                # 其他操作发送到后端
                response = self.step(action_details, timeout=15)
                # 获取操作后的截图
                screenshot = self.get_observation()
                self.last_screenshot = screenshot

            # 记录轨迹
            trajectory_data_per_observation['action'] = [action_details]
            self.trajectory_data_per_trajectory['trajectory'].append(trajectory_data_per_observation)
            self.step_num += 1
            
            return True
            
        except Exception as e:
            print(f"操作执行失败：{str(e)}")
            print(traceback.print_exc())
            return False
    
    def end_collect(self):
        """结束采集并保存轨迹"""
        try:
            # 当轨迹长度大于等于2时，保存轨迹
            if len(self.trajectory_data_per_trajectory['trajectory']) >= 2:
                trajectory_path = os.path.join(self.trajectory_dir, "trajectory.json")
                with open(trajectory_path, "w", encoding="utf-8") as f:
                    json.dump(self.trajectory_data_per_trajectory, f, ensure_ascii=False, indent=4)
                print(f"轨迹已保存: {trajectory_path}")
            
            # 获取最终截图
            self.last_screenshot = self.get_observation()
            print(f"轨迹采集完成，共 {self.step_num} 个步骤")
            return True
        except Exception as e:
            print(f"结束采集失败：{str(e)}")
            print(traceback.print_exc())
            return False


def create_collector(root_dir, server_path, application="chrome", query="", username="auto"):
    """创建轨迹采集器"""
    return TrajectoryCollector(root_dir, server_path, application, query, username)