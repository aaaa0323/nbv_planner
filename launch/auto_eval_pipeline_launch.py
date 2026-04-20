#!/usr/bin/env python3
"""
@file auto_eval_pipeline_launch.py
@brief 自动评估管线 Launch 文件 - 一键启动完整仿真和评估系统

功能说明：
1. 仿真环境（Gazebo + PX4 SITL）
2. 核心规划节点（NBV 规划器、轨迹服务器）
3. 数据采集节点
4. 实验管理节点
5. 辅助节点（DDS-MAVROS 桥接、TF 广播、八叉树地图服务）
6. 可视化（RViz2）

适用 ROS 2 Jazzy

@author NBV Planner Team
@date 2026-04-17
"""

import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument, 
    TimerAction, 
    RegisterEventHandler,
    IncludeLaunchDescription,
    SetEnvironmentVariable
)
from launch.event_handlers import OnProcessExit, OnProcessStart
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch.conditions import IfCondition, UnlessCondition


def generate_launch_description():
    # ==================== 包路径获取 ====================
    
    pkg_share = get_package_share_directory('nbv_planner')
    config_file = os.path.join(pkg_share, 'config', 'nbv_planner_params.yaml')
    
    # ==================== Launch 参数声明 ====================
    
    # 仿真参数
    declare_world_name_arg = DeclareLaunchArgument(
        'world_name',
        default_value='clover_farm',
        description='Gazebo 世界名称'
    )
    
    declare_x_pos_arg = DeclareLaunchArgument(
        'x_pos',
        default_value='0.0',
        description='无人机初始 X 位置'
    )
    
    declare_y_pos_arg = DeclareLaunchArgument(
        'y_pos',
        default_value='0.0',
        description='无人机初始 Y 位置'
    )
    
    declare_z_pos_arg = DeclareLaunchArgument(
        'z_pos',
        default_value='0.0',
        description='无人机初始 Z 位置'
    )
    
    declare_headless_arg = DeclareLaunchArgument(
        'headless',
        default_value='false',
        description='Gazebo 无头模式（不显示 GUI）'
    )
    
    declare_firmware_mode_arg = DeclareLaunchArgument(
        'firmware_mode',
        default_value='simulation',
        description='固件模式: simulation / hardware'
    )
    
    # 规划器参数
    declare_use_pso_arg = DeclareLaunchArgument(
        'use_pso',
        default_value='true',
        description='是否使用 PSO 优化'
    )
    
    declare_strategy_a_altitude_arg = DeclareLaunchArgument(
        'strategy_a.altitude',
        default_value='10.0',
        description='策略 A 飞行高度'
    )
    
    declare_strategy_b_altitude_min_arg = DeclareLaunchArgument(
        'strategy_b.altitude_min',
        default_value='5.0',
        description='策略 B 最低高度'
    )
    
    declare_strategy_b_altitude_max_arg = DeclareLaunchArgument(
        'strategy_b.altitude_max',
        default_value='12.0',
        description='策略 B 最高高度'
    )
    
    # 数据采集参数
    declare_output_dir_arg = DeclareLaunchArgument(
        'output_dir',
        default_value='/tmp/nbv_experiment',
        description='实验数据输出目录'
    )
    
    declare_image_topic_arg = DeclareLaunchArgument(
        'image_topic',
        default_value='/depth_camera/image_raw',
        description='图像话题名称'
    )
    
    declare_pose_topic_arg = DeclareLaunchArgument(
        'pose_topic',
        default_value='/mavros/local_position/pose',
        description='位姿话题名称'
    )
    
    declare_jpeg_quality_arg = DeclareLaunchArgument(
        'jpeg_quality',
        default_value='95',
        description='JPEG 压缩质量'
    )
    
    # 实验编排参数
    declare_auto_reconstruction_arg = DeclareLaunchArgument(
        'auto_reconstruction',
        default_value='true',
        description='是否自动重建'
    )
    
    declare_reconstruction_method_arg = DeclareLaunchArgument(
        'reconstruction_method',
        default_value='colmap',
        description='重建方法: colmap / nerf / gs'
    )
    
    declare_ground_truth_path_arg = DeclareLaunchArgument(
        'ground_truth_path',
        default_value='/tmp/nbv_experiment/ground_truth.pcd',
        description='真值点云路径'
    )
    
    # 辅助参数
    declare_use_rviz_arg = DeclareLaunchArgument(
        'use_rviz',
        default_value='true',
        description='是否启动 RViz2'
    )
    
    declare_use_bridge_arg = DeclareLaunchArgument(
        'use_bridge',
        default_value='true',
        description='是否启动 DDS-MAVROS 桥接'
    )
    
    declare_use_tf_broadcaster_arg = DeclareLaunchArgument(
        'use_tf_broadcaster',
        default_value='true',
        description='是否启动 TF 广播器'
    )
    
    declare_use_experiment_manager_arg = DeclareLaunchArgument(
        'use_experiment_manager',
        default_value='true',
        description='是否启动实验管理器'
    )
    
    declare_bridge_delay_arg = DeclareLaunchArgument(
        'bridge_delay',
        default_value='2.0',
        description='桥接节点启动延迟（秒）'
    )
    
    declare_planner_delay_arg = DeclareLaunchArgument(
        'planner_delay',
        default_value='4.0',
        description='规划器启动延迟（秒）'
    )
    
    # 获取参数值
    world_name = LaunchConfiguration('world_name')
    x_pos = LaunchConfiguration('x_pos')
    y_pos = LaunchConfiguration('y_pos')
    z_pos = LaunchConfiguration('z_pos')
    headless = LaunchConfiguration('headless')
    firmware_mode = LaunchConfiguration('firmware_mode')
    use_pso = LaunchConfiguration('use_pso')
    output_dir = LaunchConfiguration('output_dir')
    image_topic = LaunchConfiguration('image_topic')
    pose_topic = LaunchConfiguration('pose_topic')
    jpeg_quality = LaunchConfiguration('jpeg_quality')
    auto_reconstruction = LaunchConfiguration('auto_reconstruction')
    reconstruction_method = LaunchConfiguration('reconstruction_method')
    ground_truth_path = LaunchConfiguration('ground_truth_path')
    use_rviz = LaunchConfiguration('use_rviz')
    use_bridge = LaunchConfiguration('use_bridge')
    use_tf_broadcaster = LaunchConfiguration('use_tf_broadcaster')
    use_experiment_manager = LaunchConfiguration('use_experiment_manager')
    bridge_delay = LaunchConfiguration('bridge_delay')
    planner_delay = LaunchConfiguration('planner_delay')
    strategy_a_altitude = LaunchConfiguration('strategy_a.altitude')
    strategy_b_altitude_min = LaunchConfiguration('strategy_b.altitude_min')
    strategy_b_altitude_max = LaunchConfiguration('strategy_b.altitude_max')
    
    # ==================== 仿真环境（条件启动）====================
    
    # PX4 SITL 仿真 Launch（仅在 simulation 模式下启动）
    px4_sitl_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            PathJoinSubstitution([
                get_package_share_directory('px4_plugins'),
                'launch',
                'px4_sitl.launch.py'
            ])
        ]),
        condition=IfCondition(LaunchConfiguration('firmware_mode') == 'simulation'),
        launch_arguments={
            'world_name': world_name,
            'x_pos': x_pos,
            'y_pos': y_pos,
            'z_pos': z_pos,
            'headless': headless
        }.items()
    )
    
    # Gazebo 仿真环境
    gazebo_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            PathJoinSubstitution([
                get_package_share_directory('gazebo_ros'),
                'launch',
                'gzserver.launch.py'
            ])
        ]),
        condition=IfCondition(LaunchConfiguration('firmware_mode') == 'simulation')
    )
    
    gazebo_client_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            PathJoinSubstitution([
                get_package_share_directory('gazebo_ros'),
                'launch',
                'gzclient.launch.py'
            ])
        ]),
        condition=IfCondition(
            ' And '.join([
                f"$(eval '{LaunchConfiguration('firmware_mode')}' == 'simulation')",
                f"$(eval '{headless}' == 'false')"
            ])
        )
    )
    
    # ==================== 核心节点定义 ====================
    
    # 1. OctoMap Server - 八叉树地图服务
    octomap_server_node = Node(
        package='octomap_server',
        executable='octomap_server_node',
        name='octomap_server',
        output='screen',
        parameters=[{
            'resolution': 0.1,
            'frame_id': 'map',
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
            ('cloud_in', '/depth_camera/points'),
            ('octomap', '/octomap_full'),
            ('octomap_binary', '/octomap_binary')
        ]
    )
    
    # 2. DDS-MAVROS 桥接节点（仿真模式必需）
    bridge_node = Node(
        package='nbv_planner',
        executable='bridge_node.py',
        name='dds_mavros_bridge',
        output='screen',
        condition=IfCondition(use_bridge)
    )
    
    # 3. TF 广播器节点
    tf_broadcaster_node = Node(
        package='nbv_planner',
        executable='tf_broadcaster.py',
        name='tf_broadcaster_node',
        output='screen',
        condition=IfCondition(use_tf_broadcaster)
    )
    
    # 4. NBV 规划器核心节点
    nbv_planner_node = Node(
        package='nbv_planner',
        executable='nbv_planner_node',
        name='nbv_planner_node',
        output='screen',
        parameters=[
            config_file,
            {
                'optimization.use_pso': use_pso,
                'plant.center_x': x_pos,
                'plant.center_y': y_pos
            }
        ],
        remappings=[
            ('/octomap_full', '/octomap_full'),
            ('/mavros/local_position/pose', '/mavros/local_position/pose'),
            ('/planner/target_waypoint', '/planner/target_waypoint')
        ]
    )
    
    # 5. 轨迹服务器节点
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
    
    # 6. 实验管理器节点
    experiment_manager_node = Node(
        package='nbv_planner',
        executable='experiment_manager.py',
        name='experiment_manager',
        output='screen',
        parameters=[
            {
                'plant.center_x': x_pos,
                'plant.center_y': y_pos,
                'strategy_a.altitude': strategy_a_altitude,
                'strategy_b.altitude_min': strategy_b_altitude_min,
                'strategy_b.altitude_max': strategy_b_altitude_max,
                'hover_duration': 1.5,
                'arrival_threshold': 0.3,
                'publish_rate': 10.0
            }
        ],
        condition=IfCondition(use_experiment_manager)
    )
    
    # 7. 数据采集节点（由 Agent 1 创建）
    data_collector_node = Node(
        package='nbv_planner',
        executable='data_collector_node.py',
        name='data_collector_node',
        output='screen',
        parameters=[
            {
                'output_dir': output_dir,
                'image_topic': image_topic,
                'pose_topic': pose_topic,
                'jpeg_quality': jpeg_quality,
                'auto_reconstruction': auto_reconstruction,
                'reconstruction_method': reconstruction_method,
                'ground_truth_path': ground_truth_path
            }
        ]
    )
    
    # 8. RViz2 可视化
    rviz2_node = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        output='screen',
        arguments=[
            '-d',
            PathJoinSubstitution([pkg_share, 'config', 'nbv_planner.rviz'])
        ],
        condition=IfCondition(use_rviz)
    )
    
    # ==================== 节点启动时序控制 ====================
    
    # OctoMap Server 立即启动
    # 桥接节点延迟启动（等待 PX4 SITL 就绪）
    delayed_bridge_node = TimerAction(
        period=bridge_delay,
        actions=[bridge_node]
    )
    
    # TF 广播器在桥接之后启动
    delayed_tf_broadcaster = TimerAction(
        period=float(str(bridge_delay).replace('.0', '')) + 1.0,
        actions=[tf_broadcaster_node]
    )
    
    # NBV 规划器延迟启动（等待桥接和 TF 就绪）
    delayed_nbv_planner = TimerAction(
        period=planner_delay,
        actions=[nbv_planner_node]
    )
    
    # 轨迹服务器在规划器之后启动
    delayed_trajectory_server = TimerAction(
        period=float(str(planner_delay).replace('.0', '')) + 2.0,
        actions=[trajectory_server_node]
    )
    
    # 实验管理器延迟启动
    delayed_experiment_manager = TimerAction(
        period=float(str(planner_delay).replace('.0', '')) + 3.0,
        actions=[experiment_manager_node]
    )
    
    # 数据采集节点在所有节点之后启动
    delayed_data_collector = TimerAction(
        period=float(str(planner_delay).replace('.0', '')) + 4.0,
        actions=[data_collector_node]
    )
    
    # RViz2 最后启动
    delayed_rviz2 = TimerAction(
        period=float(str(planner_delay).replace('.0', '')) + 5.0,
        actions=[rviz2_node]
    )
    
    # ==================== 构建 LaunchDescription ====================
    
    ld = LaunchDescription()
    
    # 添加参数声明（按功能分组）
    ld.add_action(declare_world_name_arg)
    ld.add_action(declare_x_pos_arg)
    ld.add_action(declare_y_pos_arg)
    ld.add_action(declare_z_pos_arg)
    ld.add_action(declare_headless_arg)
    ld.add_action(declare_firmware_mode_arg)
    
    ld.add_action(declare_use_pso_arg)
    ld.add_action(declare_strategy_a_altitude_arg)
    ld.add_action(declare_strategy_b_altitude_min_arg)
    ld.add_action(declare_strategy_b_altitude_max_arg)
    
    ld.add_action(declare_output_dir_arg)
    ld.add_action(declare_image_topic_arg)
    ld.add_action(declare_pose_topic_arg)
    ld.add_action(declare_jpeg_quality_arg)
    
    ld.add_action(declare_auto_reconstruction_arg)
    ld.add_action(declare_reconstruction_method_arg)
    ld.add_action(declare_ground_truth_path_arg)
    
    ld.add_action(declare_use_rviz_arg)
    ld.add_action(declare_use_bridge_arg)
    ld.add_action(declare_use_tf_broadcaster_arg)
    ld.add_action(declare_experiment_manager_arg)
    
    ld.add_action(declare_bridge_delay_arg)
    ld.add_action(declare_planner_delay_arg)
    
    # 添加仿真环境（条件）
    ld.add_action(px4_sitl_launch)
    ld.add_action(gazebo_launch)
    
    # 添加核心节点（按启动顺序）
    ld.add_action(octomap_server_node)
    ld.add_action(delayed_bridge_node)
    ld.add_action(delayed_tf_broadcaster)
    ld.add_action(delayed_nbv_planner)
    ld.add_action(delayed_trajectory_server)
    ld.add_action(delayed_experiment_manager)
    ld.add_action(delayed_data_collector)
    ld.add_action(delayed_rviz2)
    
    return ld
