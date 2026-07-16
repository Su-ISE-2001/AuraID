
# 桌面自动化轨迹采集工具 (Desktop Automation & Trajectory Collector)

本项目是一个基于 Client-Server 架构的桌面自动化与轨迹采集工具。它允许通过 Python 脚本控制单台或多台显示器/电脑，执行鼠标点击、拖拽、键盘输入等操作，并自动记录操作步骤、截图和元数据，用于构建多模态数据集。

## 🛠️ 环境安装

首先，确保您的 Python 环境已准备就绪，然后安装所需的依赖包：

```bash
pip install -r requirements.txt

# if offline
#  pip download xxx_package --dest=/f/codeLab/python/offlineDownload
pip install --no-index --find-links=./offlineDownload/* -r requirements.txt

```

---

## 🚀 启动指南

### 1. 单桌面模式 (Single Desktop)

适用于控制单个屏幕或单台电脑。

**步骤一：启动被控端 (后端)**
在需要被控制的电脑（或当前电脑）上运行：

```bash
python desktop_backend.py

```

> ⚠️ **注意**：启动后请记录终端显示的 IP 地址和端口（默认为 `http://127.0.0.1:8002`）。

**步骤二：运行控制脚本**
在另一台电脑（或同一台电脑的新终端）运行示例脚本：

```bash
python example.py

```

*如果是同一台电脑，代码中的 `server_path` 可设置为 `http://localhost:8002` 或 `http://127.0.0.1:8002`。*

---

### 2. 多桌面模式 (Multi-Desktop)

适用于同时控制多个显示器（扩展屏）或多台电脑，并在同一脚本中协调操作。

**步骤一：启动被控端 (后端)**
需要为每个物理显示器启动一个独立的后端进程。

* **显示器 0 (主屏):**
```bash
python desktop_backend.py --port 8002 --monitor 0

```


* **显示器 1 (扩展屏):**
```bash
python desktop_backend.py --port 8003 --monitor 1

```

超过 2 个显示器类似的，更改 `--port` 和 `--monitor` 参数。


**步骤二：运行控制脚本**
运行支持多桌面的示例控制脚本：

```bash
python example-multidesktop.py

```

*在脚本中，您需要根据端口号（如 8002, 8003）切换控制目标。*

---

## 📚 开发文档: TrajectoryCollector

`TrajectoryCollector` 是核心类，用于编写自动化脚本。它封装了与后端的通信、坐标归一化、截图保存和轨迹数据结构化（JSON）的功能。

### 1. 初始化

```python
from trajectory_collector import create_collector

# 创建采集器实例
collector = create_collector(
    root_dir="./data",              # 数据保存根目录
    server_path="http://127.0.0.1:8002", # 后端地址
    application="chrome",           # 当前操作的应用名称（用于元数据）
    query="测试任务",                # 任务描述
    username="user_01"              # 采集者用户名
)

```

### 2. 核心操作接口

#### `execute_action(...)`

执行具体动作并记录一步轨迹。

**参数说明：**

| 参数名 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `action` | str | ✅ | 动作类型，见下文支持列表 |
| `step_instruction` | str | ✅ | 当前步骤的自然语言描述 (例如: "点击保存按钮") |
| `x`, `y` | float | ❌ | **归一化坐标 (0.0 - 1.0)**，用于点击/移动 |
| `content` | str | ❌ | 输入内容，用于 `write` 或 `press` |
| `start_x`, `start_y` | float | ❌ | 拖拽起始归一化坐标 (用于 `dragTo`) |
| `end_x`, `end_y` | float | ❌ | 拖拽结束归一化坐标 (用于 `dragTo`) |
| `duration` | float | ❌ | 动作持续时间 (默认 1.0s) |
| `button` | str | ❌ | 鼠标按键: `"left"`, `"right"`, `"middle"` |

**支持的动作 (`action`)：**

* **鼠标类**:
* `click`: 单击 (需 `x`, `y`)
* `doubleClick`: 双击 (需 `x`, `y`)
* `rightClick`: 右键 (需 `x`, `y`)
* `moveTo`: 移动鼠标 (需 `x`, `y`)
* `dragTo`: 拖拽 (需 `start_x`, `start_y`, `end_x`, `end_y`)
* `scroll`: 滚轮滚动


* **键盘类**:
* `write`: 输入文本 (需 `content`)
* `press`: 按键 (需 `content`, 如 "enter")
* `hotkey`: 组合键 (需 `content`, 如 "ctrl+c")


* **其他**:
* `wait`: 等待 (参数 `content` 传入秒数，例如 "2.0")



**代码示例：**

```python
# 示例：点击屏幕中心
collector.execute_action(
    action="click",
    x=0.5, 
    y=0.5,
    step_instruction="点击屏幕中间位置"
)

# 示例：拖拽操作
collector.execute_action(
    action="dragTo",
    start_x=0.1, start_y=0.1,
    end_x=0.5, end_y=0.5,
    step_instruction="将文件拖入文件夹"
)

# 示例：等待
collector.execute_action(
    action="wait",
    content="2.0",
    step_instruction="等待页面加载"
)

```

#### `get_observation()`

主动获取当前屏幕截图（PIL Image 对象），用于在脚本中进行 CV 判断。

```python
screenshot = collector.get_observation()
# 可以基于 screenshot 做图像处理，计算下一步的坐标

```

#### `end_collect()`

结束采集任务，将内存中的轨迹数据写入 JSON 文件。**脚本最后必须调用此方法。**

```python
collector.end_collect()

```

### 3. 多桌面切换技巧

在多桌面脚本中，您可以通过动态修改 `collector.server_path` 来切换控制目标，从而在同一条轨迹中记录跨屏幕的操作。

```python
# 切换到副屏
collector.server_path = "[http://127.0.0.1:8003](http://127.0.0.1:8003)"
collector.execute_action(..., step_instruction="在副屏操作")

# 切换回主屏
collector.server_path = "[http://127.0.0.1:8002](http://127.0.0.1:8002)"
collector.execute_action(..., step_instruction="回到主屏操作")

```

## SU8600 粉末样品自动化分析脚本

本项目包含专门针对 SU8600 扫描电镜的粉末样品自动化分析脚本，支持颗粒样品拍摄、聚焦优化和颗粒尺寸统计。

### 1. su8600powderStatis.py - 颗粒样品统计脚本

**功能描述：**
- 在 SU8600 扫描电镜上对颗粒样品进行指定放大倍数下的拍摄
- 自动进行颗粒大小统计和分析
- 支持自动模式和手动指定放大倍数模式

**使用方式：**
```bash
python su8600powderStatis.py
```

**主要功能：**
- 支持自动寻找颗粒簇并进行放大拍摄
- 可指定单个或多个放大倍数（如：500, 1000, 1500）
- 自动进行颗粒直径测量和统计分析
- 支持电子束状态检测和自动校准
- 自动进行像散校正和孔径对齐
- 集成 ImageJ 进行颗粒尺寸分析（待集成）

**运行流程：**
1. 确认 SU8600 软件状态和样品准备
2. 设置拍摄图像数量
3. 配置放大倍数（自动模式或指定倍数）
4. 自动寻找颗粒簇并定位
5. 按指定倍数进行拍摄
6. 自动进行颗粒尺寸测量和统计
7. 生成分析报告

### 2. su8600powder1.py - 颗粒细节拍摄脚本

**功能描述：**
- 在 SU8600 扫描电镜上对颗粒样品进行放大并聚焦拍摄
- 获取颗粒的细节信息和高分辨率图像
- 支持自动聚焦优化和图像质量评估

**使用方式：**
```bash
python su8600powder1.py
```

**主要功能：**
- 自动寻找颗粒并进行精确定位
- 智能聚焦算法（支持多种清晰度评估算法）
- 自动亮度对比度调整（ABCC）
- 支持高倍镜和低倍镜模式切换
- 自动图像保存和目录管理
- 运行/冻结状态自动切换

**运行流程：**
1. 确认仪器状态和样品准备
2. 自动寻找颗粒簇
3. 切换到高倍镜模式
4. 自动聚焦优化
5. 拍摄高质量颗粒图像
6. 自动保存图像文件

**技术特点：**
- 基于图像处理的智能颗粒识别
- 多算法聚焦评估（Laplacian、Tenengrad、Brenner、方差法、FID）
- 实时图像稳定性检测
- 跨屏幕操作支持
- 完整的轨迹记录和日志系统

## 📂 数据输出结构

采集完成后，数据将按以下结构保存：

```text
root_dir/
└── 20231027/ (日期)
    └── username/
        └── application/
            └── uuid/
                ├── trajectory.json  # 完整的轨迹元数据
                ├── images/          # 每一步的截图 (step_0.png...)
                └── objects/         # 每一步的目标检测/BBox信息 (step_0.json...)
```
