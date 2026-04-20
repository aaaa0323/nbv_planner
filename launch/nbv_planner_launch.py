import os
from launch import LaunchDescription
from launch_ros.actions import Node
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration

def generate_launch_description():
    # 获取配置文件路径
    pkg_share = os.path.dirname(os.path.abspath(__file__))
    config_file = os.path.join(pkg_share, '../config/nbv_planner_params.yaml')

    return LaunchDescription([
        # 1. 启动点云翻译官 (OctoMap Server)
        Node(
            package='octomap_server',
            executable='octomap_server_node',
            name='octomap_server',
            output='screen',
            parameters=[
                {'frame_id': 'map'},
                {'resolution': 0.1}  # 与 NBV 规划器保持一致
            ],
            remappings=[
                ('cloud_in', '/depth_camera/points'),
                ('octomap_full', '/octomap_full') 
            ]
        ),

        # 2. 启动数据桥接节点 (把 PX4 里程计翻译成 PoseStamped，解决大脑失明)
        Node(
            package='nbv_planner',
            executable='bridge_node.py',
            name='dds_mavros_bridge',
            output='screen'
        ),

        # 3. 启动大脑节点 (nbv_planner_node) - 加载完整参数配置
        Node(
            package='nbv_planner',
            executable='nbv_planner_node',
            name='nbv_brain',
            output='screen',
            parameters=[config_file]
        ),

        # 注意：完全移除了旧版的 trajectory_server_node (小脑)
        # 你的 offboard_control.py 现在就是最强的小脑！

        # 4. 启动 RViz2 (可选，可以添加 RViz 配置文件)
        Node(
            package='rviz2',
            executable='rviz2',
            name='rviz2',
            output='screen',
            arguments=['-d', os.path.join(pkg_share, '../config/nbv_planner.rviz')]
        )
    ])
