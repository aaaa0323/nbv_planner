from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    return LaunchDescription([
        Node(
            package='octomap_server',
            executable='octomap_server_node',
            name='octomap_server',
            output='screen',
            parameters=[{
                'resolution': 0.05,
                'frame_id': 'map',
                'sensor_model/max_range': 5.0,
                'save_free_cells': True,
            }],
            # ROS 2 的话题重映射语法，把你的相机点云话题映射给 octomap
            remappings=[
                ('cloud_in', '/camera/depth/color/points') 
            ]
        )
    ])