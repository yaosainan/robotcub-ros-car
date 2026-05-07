# RobotCub - 智能小车自主导航与视觉感知系统

> **本科阶段比赛项目** · 集成激光雷达避障、视觉巡线、目标检测与底盘控制的完整 ROS 解决方案

## ✨ 项目亮点

- 🚗 **完整的 ROS Catkin Workspace**:9 个独立功能包,各自职责清晰、可独立编译
- 👀 **双摄像头视觉系统**:前后两路 USB 摄像头,前视用于巡线 + 标志识别,后视用于环境感知
- 📡 **激光雷达避障**:基于 LS01B 雷达驱动,支持实时距离感知与避障决策
- 🎯 **YOLOv5 标志牌识别**:前后双 YOLOv5 推理节点,支持自定义训练模型
- 🛣️ **OpenCV 视觉巡线**:基于颜色阈值与形态学处理的实时车道线检测
- 🗺️ **导航与代价地图**:集成 ROS 标准导航栈,提供 costmap 配置(支持多种底盘类型)
- ⚙️ **底盘控制集成**:封装 wheeltec 机器人底盘通信协议,支持四轮差速等多种构型

## 📁 项目结构

```
robotcub/
└── src/
    ├── base_controller/             # 底盘控制器 - 串口通信、运动学解算
    ├── usb_cam/                     # 前置 USB 摄像头驱动
    ├── back_usb_cam/                # 后置 USB 摄像头驱动
    ├── opencv_line_follower/        # OpenCV 巡线模块(C++ + Python)
    ├── yolov5/                      # 前置 YOLOv5 标志识别
    ├── yolov5_back/                 # 后置 YOLOv5 标志识别
    ├── ls01b_v2/                    # LS01B 激光雷达驱动
    ├── simple_follower/             # 跟随功能(支持人脸/激光/视觉跟随)
    └── turn_on_wheeltec_robot/      # 整车启动 + 导航 + costmap 参数
```

## 🛠️ 技术栈

| 类别 | 技术 |
|------|------|
| **机器人框架** | ROS Melodic / Noetic |
| **编程语言** | C++ · Python 3 |
| **视觉处理** | OpenCV 4.x |
| **目标检测** | YOLOv5 (PyTorch) |
| **建图导航** | move_base · costmap_2d |
| **硬件接口** | USB 串口 · USB Camera · LS01B Lidar |

## 🚀 编译与运行

### 1. 环境准备

```bash
# 系统:Ubuntu 18.04 (Melodic) 或 20.04 (Noetic)
sudo apt-get install ros-${ROS_DISTRO}-navigation \
                     ros-${ROS_DISTRO}-move-base \
                     ros-${ROS_DISTRO}-usb-cam

# Python 依赖(用于 YOLOv5)
pip install torch torchvision opencv-python rospkg
```

### 2. 编译工作空间

```bash
# 把仓库克隆到任意位置作为 catkin workspace
git clone https://github.com/yaosainan/robotcub.git
cd robotcub

# 编译
catkin_make

# 加载环境
echo "source $(pwd)/devel/setup.bash" >> ~/.bashrc
source ~/.bashrc
```

### 3. 串口权限(如果用底盘)

```bash
sudo chmod 777 /dev/ttyUSB0     # 雷达 / 底盘串口
sudo chmod 777 /dev/ttyACM0     # 备用串口
```

### 4. 启动整车

```bash
# 启动底盘 + 雷达 + 摄像头
roslaunch turn_on_wheeltec_robot turn_on_wheeltec_robot.launch

# 启动 YOLOv5 标志识别(前置)
roslaunch yolov5 yolov5.launch

# 启动巡线
roslaunch opencv_line_follower line_follower.launch
```

## 📦 关于模型权重

YOLOv5 的训练模型(`.pt` / `.engine`)体积较大,**未上传至本仓库**,请通过以下方式获取:

- 自行使用 [ultralytics/yolov5](https://github.com/ultralytics/yolov5) 训练标志牌数据集
- 联系作者索取训练好的权重

获取后请放置到:
```
src/yolov5/scripts/
src/yolov5_back/scripts/
```

## 👥 项目背景

本项目为本科阶段参与的智能小车比赛工程,主要负责:

- 视觉巡线算法设计与调参
- 标志牌识别模型训练与部署
- 多传感器(摄像头 + 雷达)融合的避障逻辑
- 整车 ROS 节点集成与启动流程

## 📜 License

本项目代码以学习交流为目的发布,使用第三方驱动包(usb_cam、ls01b_v2 等)请遵循其原始开源协议。
