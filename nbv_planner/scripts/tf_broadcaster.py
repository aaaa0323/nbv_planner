#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from px4_msgs.msg import VehicleOdometry
from sensor_msgs.msg import PointCloud2  # 💡 引入點雲庫
from tf2_ros import TransformBroadcaster
from geometry_msgs.msg import TransformStamped
import math

class TfBroadcasterNode(Node):
    def __init__(self):
        super().__init__('tf_broadcaster_node')
        self.tf_broadcaster = TransformBroadcaster(self)

        # 1. 監聽點雲，偷取它的「遊戲時間」
        self.latest_camera_time = None
        self.pc_sub = self.create_subscription(
            PointCloud2,
            '/depth_camera/points',
            self.pc_callback,
            qos_profile_sensor_data)

        # 2. 監聽飛控里程計
        self.odom_sub = self.create_subscription(
            VehicleOdometry,
            '/fmu/out/vehicle_odometry',
            self.odom_callback,
            qos_profile_sensor_data)

        self.get_logger().info("✅ TF 廣播器已啟動！正在強行同步時空...")
        self.counter = 0

    def pc_callback(self, msg):
        # 💡 偷取相機的精確時間戳 (例如 885 秒)
        self.latest_camera_time = msg.header.stamp

    def odom_callback(self, msg):
        if self.latest_camera_time is None:
            return  # 等待拿到第一個相機時間再開始工作

        # 💡 強制把飛控的 TF 時間篡改成相機的時間！
        now = self.latest_camera_time

        # 1. 發佈 map -> base_link
        t1 = TransformStamped()
        t1.header.stamp = now
        t1.header.frame_id = 'map'
        t1.child_frame_id = 'base_link'
        t1.transform.translation.x = float(msg.position[1])
        t1.transform.translation.y = float(msg.position[0])
        t1.transform.translation.z = float(-msg.position[2])
        t1.transform.rotation.x = float(msg.q[2])
        t1.transform.rotation.y = float(msg.q[1])
        t1.transform.rotation.z = float(-msg.q[3])
        t1.transform.rotation.w = float(msg.q[0])
        self.tf_broadcaster.sendTransform(t1)

        # 2. 同步發佈 base_link -> camera_link
        t2 = TransformStamped()
        t2.header.stamp = now
        t2.header.frame_id = 'base_link'
        t2.child_frame_id = 'camera_link'
        t2.transform.translation.x = 0.15
        t2.transform.translation.y = 0.0
        t2.transform.translation.z = 0.0
        pitch_rad = math.radians(30.0)
        t2.transform.rotation.x = 0.0
        t2.transform.rotation.y = math.sin(pitch_rad / 2.0)
        t2.transform.rotation.z = 0.0
        t2.transform.rotation.w = math.cos(pitch_rad / 2.0)
        self.tf_broadcaster.sendTransform(t2)

        if self.counter % 50 == 0:
            self.get_logger().info(f"📡 成功欺騙系統！已將 TF 強制同步為相機時間: {now.sec} 秒")
        self.counter += 1

def main():
    rclpy.init()
    node = TfBroadcasterNode()
    rclpy.spin(node)
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()
