# NBV Planner - 无人机航线规划系统

面向苜蓿表型精准获取的无人机航线仿真及评估软件系统。

## 项目概述

本项目基于 Gazebo + PX4 + ROS 2 仿真环境，为苜蓿表型获取任务提供完整的无人机航线规划解决方案。系统支持三类航线自主生成与仿真，并配备点云精度评估工具。

### 主要功能

1. **三类航线自主生成**
   - 水平环绕航线（基准策略）
   - 变半径螺旋航线（Minimum Snap 轨迹优化）
   - NBV 主动感知航线（基于信息增益驱动）

2. **核心算法**
   - OctoMap 八叉树地图构建
   - Ray Casting 射线投射算法
   - 香农信息熵计算
   - PSO 粒子群优化

3. **精度评估工具**
   - 倒角距离（CD）计算
   - 豪斯多夫距离（HD）计算
   - 表型参数提取（冠幅、株高）

## 系统架构

```
┌─────────────────────────────────────────────────────────────┐
│                     NBV Planner System                       │
├─────────────────────────────────────────────────────────────┤
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐       │
│  │   Gazebo     │  │     PX4      │  │     ROS 2    │       │
│  │   Simulation │──│   Autopilot  │──│   Middleware │       │
│  └──────────────┘  └──────────────┘  └──────────────┘       │
│         │                  │                  │              │
│         ▼                  ▼                  ▼              │
│  ┌──────────────────────────────────────────────────┐       │
│  │              nbv_planner Package                 │       │
│  ├──────────────────────────────────────────────────┤       │
│  │  ┌────────────┐  ┌────────────┐  ┌────────────┐ │       │
│  │  │ NBV Planner│  │   FOV      │  │  OctoMap   │ │       │
│  │  │   Core     │  │ Simulator  │  │ Manager    │ │       │
│  │  └────────────┘  └────────────┘  └────────────┘ │       │
│  │  ┌────────────┐  ┌────────────┐  ┌────────────┐ │       │
│  │  │ Information│  │   Energy   │  │    PSO     │ │       │
│  │  │   Gain     │  │   Model    │  │ Optimizer  │ │       │
│  │  │ Calculator │  │            │  │            │ │       │
│  │  └────────────┘  └────────────┘  └────────────┘ │       │
│  └──────────────────────────────────────────────────┘       │
│                              │                               │
│                              ▼                               │
│  ┌──────────────────────────────────────────────────┐       │
│  │           Python Scripts                         │       │
│  ├──────────────────────────────────────────────────┤       │
│  │  experiment_manager.py  - 航线执行管理器         │       │
│  │  pointcloud_evaluator.py - 点云精度评估         │       │
│  │  tf_broadcaster.py      - TF 坐标变换           │       │
│  └──────────────────────────────────────────────────┘       │
└─────────────────────────────────────────────────────────────┘
```

## 环境要求

### 硬件要求
- CPU: 4 核心以上
- 内存：8GB 以上
- 显卡：支持 OpenGL 3.3+

### 软件要求
- 操作系统：Ubuntu 22.04
- ROS 2: Jazzy
- Gazebo: Harmonic 或 Classic
- PX4: v1.14+

## 安装步骤

### 1. 安装 ROS 2 Jazzy

```bash
# 添加 ROS 2 软件源
sudo apt update && sudo apt install curl gnupg2 lsb-release
curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key | sudo apt-key add -
sudo sh -c 'echo "deb [arch=$(dpkg --print-architecture)] http://packages.ros.org/ros2/ubuntu $(lsb_release -cs) main" > /etc/apt/sources.list.d/ros2.list'

# 安装 ROS 2 Jazzy
sudo apt update
sudo apt install ros-jazzy-desktop

# 设置环境变量
echo "source /opt/ros/jazzy/setup.bash" >> ~/.bashrc
source ~/.bashrc
```

### 2. 安装 PX4 仿真依赖

```bash
# 安装 PX4 仿真依赖
sudo apt install python3-pip git curl wget

# 安装 PX4 Autopilot
git clone https://github.com/PX4/PX4-Autopilot.git --recursive
cd PX4-Autopilot
make px4_fmu-v5_default

# 设置 PX4 环境变量
echo "export PX4_ROOT=$(pwd)" >> ~/.bashrc
source ~/.bashrc
```

### 3. 安装 Gazebo

```bash
# 安装 Gazebo Harmonic
sudo apt install ros-jazzy-gazebo-ros-pkgs
```

### 4. 安装 Python 依赖

```bash
# 安装 Python 依赖
pip3 install open3d pandas numpy scipy pytest
```

### 5. 编译 NBV Planner

```bash
# 创建工作空间（如已存在可跳过）
mkdir -p ~/nbv_planner_ws/src
cd ~/nbv_planner_ws/src

# 克隆项目
git clone <repository-url> nbv_planner

# 编译
cd ..
colcon build --symlink-install

# 设置环境变量
source install/setup.bash
```

## 项目结构

```
nbv_planner/
├── config/                    # 配置文件
│   ├── nbv_planner_params.yaml   # NBV 规划器参数
│   └── nbv_planner.rviz          # RViz 配置
├── include/nbv_planner/       # 头文件
│   ├── nbv_planner_core.h        # NBV 核心规划器
│   ├── fov_simulator.h           # FOV 模拟器
│   ├── octomap_manager.h         # OctoMap 管理器
│   ├── information_gain_calculator.h  # 信息增益计算
│   ├── energy_model.h            # 能耗模型
│   ├── cost_function.h           # 代价函数
│   └── pso_optimizer.h           # PSO 优化器
├── launch/                    # Launch 文件
│   ├── nbv_planner_launch.py     # NBV 规划器启动
│   ├── simulation_pipeline_launch.py  # 仿真流水线
│   └── octomap_launch.py         # OctoMap 启动
├── models/                    # Gazebo 模型
│   └── alfalfa_field.sdf         # 苜蓿田场景
├── scripts/                   # Python 脚本
│   ├── experiment_manager.py     # 实验管理器
│   ├── pointcloud_evaluator.py   # 点云评估工具
│   ├── tf_broadcaster.py         # TF 广播
│   └── bridge_node.py            # DDS 桥接
├── src/                       # 源代码
│   ├── core/                     # 核心模块
│   │   ├── nbv_planner_core.cpp
│   │   ├── fov_simulator.cpp
│   │   ├── octomap_manager.cpp
│   │   ├── information_gain_calculator.cpp
│   │   ├── energy_model.cpp
│   │   ├── cost_function.cpp
│   │   └── pso_optimizer.cpp
│   ├── nbv_planner_node.cpp      # 主节点
│   └── trajectory_server_node.cpp # 轨迹服务器
└── test/                      # 测试文件
    └── test_pointcloud_evaluator.py
```

## 使用指南

### 启动仿真环境

```bash
# 1. 启动 ROS 2 环境
source /opt/ros/jazzy/setup.bash
source ~/nbv_planner_ws/install/setup.bash

# 2. 启动仿真流水线
ros2 launch nbv_planner simulation_pipeline_launch.py \
    resolution:=0.1 \
    plant_center_x:=0.0 \
    plant_center_y:=0.0 \
    plant_center_z:=0.3 \
    use_rviz:=true
```

### 执行航线策略

#### 策略 A：水平环绕航线

```bash
# 通过实验管理器启动
ros2 service call /experiment/strategy_a std_srvs/srv/Trigger "{}"
```

#### 策略 B：变半径螺旋航线

```bash
# 通过实验管理器启动
ros2 service call /experiment/strategy_b std_srvs/srv/Trigger "{}"
```

#### 策略 C：NBV 主动感知航线

```bash
# 通过实验管理器启动
ros2 service call /experiment/strategy_c std_srvs/srv/Trigger "{}"
```

### 停止航线执行

```bash
ros2 service call /experiment/stop std_srvs/srv/Trigger "{}"
```

### 运行点云精度评估

```bash
# 基本用法
python3 scripts/pointcloud_evaluator.py \
    -r path/to/reconstructed.pcd \
    -g path/to/ground_truth.pcd \
    -o results.json

# 带可视化
python3 scripts/pointcloud_evaluator.py \
    -r path/to/reconstructed.pcd \
    -g path/to/ground_truth.pcd \
    --visualize
```

## 参数配置

### NBV 规划器参数 (`config/nbv_planner_params.yaml`)

```yaml
nbv_planner:
  plant:
    center_x: 0.0        # 植物中心 X 坐标
    center_y: 0.0        # 植物中心 Y 坐标
    center_z: 0.3        # 植物中心 Z 坐标

  optimization:
    use_pso: true        # 是否使用 PSO 优化
    num_particles: 20    # 粒子数量
    max_iterations: 50   # 最大迭代次数

  trajectory:
    max_speed: 5.0       # 最大速度 (m/s)
    max_acceleration: 3.0  # 最大加速度 (m/s²)
    safety_distance: 2.0   # 安全距离 (m)
```

## 性能约束

系统确保以下约束得到满足：

| 约束项 | 限制值 |
|--------|--------|
| 最大速度 | ≤ 5 m/s |
| 最大加速度 | ≤ 3 m/s² |
| 避障安全距离 | ≥ 2 m |

## 运行测试

```bash
# 运行 Python 单元测试
pytest test/test_pointcloud_evaluator.py -v
```

## 常见问题

### Q: Gazebo 启动失败
A: 检查是否正确安装 Gazebo 和 ROS 2 Gazebo 桥接包。

### Q: NBV 规划器无法找到 NBV
A: 检查 OctoMap 是否正确构建，确保深度相机数据正常发布。

### Q: 点云评估工具报错
A: 确保已安装 open3d 和 numpy 依赖。

## 许可证

本项目采用 MIT 许可证。

## 联系方式

NBV Planner Team - 苜蓿表型精准获取项目
