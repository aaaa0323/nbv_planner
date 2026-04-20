#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from geometry_msgs.msg import PoseStamped
from px4_msgs.msg import VehicleOdometry
import math

class NanoBridge(Node):
    def __init__(self):
        super().__init__('dds_mavros_bridge')
        
        qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )

        self.odom_sub = self.create_subscription(
            VehicleOdometry,
            '/fmu/out/vehicle_odometry',
            self.odom_callback,
            qos_profile)

        self.pose_pub = self.create_publisher(
            PoseStamped,
            '/mavros/local_position/pose',
            10)

        self.get_logger().info('✅ 架构中和适配器已启动：DDS -> MAVROS 已打通')

    def odom_callback(self, msg):
        # 💡 核心防崩潰 1：過濾無效數據
        if math.isnan(msg.position[0]):
            return
            
        new_pose = PoseStamped()
        new_pose.header.stamp = self.get_clock().now().to_msg()
        new_pose.header.frame_id = 'map'
        
        # 💡 核心防崩潰 2：強制轉換為原生 float，避免底層 C++ 序列化報錯
        new_pose.pose.position.x = float(msg.position[0])
        new_pose.pose.position.y = float(-msg.position[1]) 
        new_pose.pose.position.z = float(-msg.position[2])
        
        new_pose.pose.orientation.x = float(msg.q[1])
        new_pose.pose.orientation.y = float(msg.q[2])
        new_pose.pose.orientation.z = float(msg.q[3])
        new_pose.pose.orientation.w = float(msg.q[0])

        self.pose_pub.publish(new_pose)

def main(args=None):
    rclpy.init(args=args)
    node = NanoBridge()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
