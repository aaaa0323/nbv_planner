#!/usr/bin/env python3
"""
@file simulation_pipeline_launch.py
@brief 仿真流水线 Launch 文件 - 一键启动 NBV 规划系统

功能说明：
1. 启动 octomap_server（接收点云，生成八叉树地图）
2. 启动 nbv_planner_node（NBV 航线规划器）
3. 启动 trajectory_server_node（Minimum Snap 轨迹生成器）
4. 可选：启动 rviz2 用于可视化

适用 ROS 2 Jazzy

@author NBV Planner Team
@date 2026-03-25
"""

import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, RegisterEventHandler, TimerAction
from launch.event_handlers import OnProcessExit
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node


def generate_launch_description():
    # ==================== 参数配置 ====================
    
    # 获取包路径
    pkg_share = get_package_share_directory('nbv_planner')
    config_file = os.path.join(pkg_share, 'config', 'nbv_planner_params.yaml')
    
    # 声明 Launch 文件参数
    declare_resolution_arg = DeclareLaunchArgument(
        'resolution',
        default_value='0.1',
        description='OctoMap 分辨率（米）'
    )
    
    declare_pointcloud_topic_arg = DeclareLaunchArgument(
        'pointcloud_topic',
        default_value='/camera/depth/points',
        description='输入点云话题名称'
    )
    
    declare_use_rviz_arg = DeclareLaunchArgument(
        'use_rviz',
        default_value='true',
        description='是否启动 RViz2'
    )
    
    declare_plant_center_x_arg = DeclareLaunchArgument(
        'plant_center_x',
        default_value='0.0',
        description='植物中心 X 坐标'
    )
    
    declare_plant_center_y_arg = DeclareLaunchArgument(
        'plant_center_y',
        default_value='0.0',
        description='植物中心 Y 坐标'
    )
    
    declare_plant_center_z_arg = DeclareLaunchArgument(
        'plant_center_z',
        default_value='0.3',
        description='植物中心 Z 坐标'
    )
    
    declare_use_pso_arg = DeclareLaunchArgument(
        'use_pso',
        default_value='true',
        description='是否使用 PSO 优化'
    )
    
    # 获取参数值
    resolution = LaunchConfiguration('resolution')
    pointcloud_topic = LaunchConfiguration('pointcloud_topic')
    use_rviz = LaunchConfiguration('use_rviz')
    plant_center_x = LaunchConfiguration('plant_center_x')
    plant_center_y = LaunchConfiguration('plant_center_y')
    plant_center_z = LaunchConfiguration('plant_center_z')
    use_pso = LaunchConfiguration('use_pso')
    
    # ==================== 节点定义 ====================
    
    # 1. OctoMap Server
    # 接收深度相机点云，生成八叉树占据地图
    octomap_server_node = Node(
        package='octomap_server',
        executable='octomap_server_node',
        name='octomap_server',
        output='screen',
        parameters=[{
            'resolution': resolution,
            'frame_id': 'map',
            'pointcloud_topic': pointcloud_topic,
            'sensor_model.max_range': 5.0,
            'sensor_model.h_min': 0.1,
            'sensor_model.h_max': 0.7,
            'sensor_model.h_hit': 0.7,
            'sensor_model.h_miss': 0.4,
            'latch': True,
            'filter_ground': True,
            'ground_distance': 0.1
        }],
        remappings=[
            ('octomap', '/octomap_full'),
            ('octomap_binary', '/octomap_binary'),
            ('cloud_in', pointcloud_topic)
        ]
    )
    
    # 2. NBV Planner Node
    # 核心 NBV 航线规划器
    nbv_planner_node = Node(
        package='nbv_planner',
        executable='nbv_planner_node',
        name='nbv_planner_node',
        output='screen',
        parameters=[
            config_file,
            {
                'plant.center_x': plant_center_x,
                'plant.center_y': plant_center_y,
                'plant.center_z': plant_center_z,
                'optimization.use_pso': use_pso
            }
        ],
        remappings=[
            ('/octomap_full', '/octomap_full'),
            ('/mavros/local_position/pose', '/mavros/local_position/pose'),
            ('/planner/target_waypoint', '/planner/target_waypoint')
        ]
    )
    
    # 3. Trajectory Server Node
    # Minimum Snap 轨迹生成器
    trajectory_server_node = Node(
        package='nbv_planner',
        executable='trajectory_server_node',
        name='trajectory_server_node',
        output='screen',
        parameters=[
            config_file,
            {
                'trajectory.frequency': 50.0,
                'trajectory.cruise_speed': 2.0,
                'trajectory.max_acceleration': 3.0
            }
        ],
        remappings=[
            ('/planner/target_waypoint', '/planner/target_waypoint'),
            ('/mavros/local_position/pose', '/mavros/local_position/pose'),
            ('/mavros/setpoint_position/local', '/mavros/setpoint_position/local')
        ]
    )
    
    # 4. RViz2（可选）
    rviz2_node = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        output='screen',
        arguments=[
            '-d', 
            PathJoinSubstitution([pkg_share, 'config', 'nbv_planner.rviz'])
        ],
        condition=None  # 通过 Launch 条件控制
    )
    
    # ==================== 启动顺序控制 ====================
    
    # 使用 TimerAction 确保节点按顺序启动
    # 先启动 octomap_server，等待 2 秒后启动 nbv_planner_node
    # 再等待 1 秒后启动 trajectory_server_node
    
    delayed_nbv_planner = TimerAction(
        period=2.0,
        actions=[nbv_planner_node]
    )
    
    delayed_trajectory_server = TimerAction(
        period=4.0,
        actions=[trajectory_server_node]
    )
    
    # RViz2 最后启动（如果启用）
    delayed_rviz2 = TimerAction(
        period=6.0,
        actions=[rviz2_node]
    )
    
    # ==================== 返回 LaunchDescription ====================
    
    ld = LaunchDescription()
    
    # 添加参数声明
    ld.add_action(declare_resolution_arg)
    ld.add_action(declare_pointcloud_topic_arg)
    ld.add_action(declare_use_rviz_arg)
    ld.add_action(declare_plant_center_x_arg)
    ld.add_action(declare_plant_center_y_arg)
    ld.add_action(declare_plant_center_z_arg)
    ld.add_action(declare_use_pso_arg)
    
    # 添加节点（按顺序）
    ld.add_action(octomap_server_node)
    ld.add_action(delayed_nbv_planner)
    ld.add_action(delayed_trajectory_server)
    
    # 条件启动 RViz2
    # 注意：RViz2 的配置文件需要存在，否则会报错
    # 如果不需要 RViz2，可以将 use_rviz 设置为 'false'
    
    return ld
