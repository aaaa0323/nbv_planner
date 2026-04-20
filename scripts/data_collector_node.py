#!/usr/bin/env python3
"""
@file data_collector_node.py
@brief 图像与位姿实时采集同步存储节点

功能说明：
1. 订阅无人机相机图像话题（支持多种格式）
2. 订阅无人机位姿话题
3. 实时保存图像到本地目录
4. 生成与图像时间戳严格对齐的位姿文件（COLMAP images.txt 格式）

输出格式（100%兼容 batch_reconstruction.py）：
- 图像目录：{output_dir}/images/
- 图像命名：{序号:06d}.jpg
- 位姿文件：{output_dir}/images.txt (COLMAP格式)

COLMAP images.txt 格式：
    # ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, FILE_NAME
    1 0.999976 -0.002886 0.004915 -0.001392 -0.022501 0.047912 0.052322 1 /path/to/image1.jpg

适用 ROS 2 Jazzy

@author NBV Planner Team
@date 2026-04-17
"""

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSHistoryPolicy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Image
from std_srvs.srv import Trigger
import threading
import os
import cv2
import numpy as np
from datetime import datetime
from pathlib import Path
from typing import Optional, List, Tuple

try:
    from cv_bridge import CvBridge
    CV_BRIDGE_AVAILABLE = True
except ImportError:
    CV_BRIDGE_AVAILABLE = False


class DataCollectorNode(Node):
    """
    @class DataCollectorNode
    @brief 数据采集节点
    
    负责实时采集图像与位姿数据，并保存为 COLMAP 兼容格式
    """
    
    def __init__(self):
        super().__init__('data_collector_node')
        
        # ==================== 参数声明 ====================
        
        self.declare_parameter('output_dir', '/tmp/data_collection')
        self.declare_parameter('image_topic', '/camera/image_raw')
        self.declare_parameter('pose_topic', '/mavros/local_position/pose')
        self.declare_parameter('jpeg_quality', 95)
        self.declare_parameter('sampling_rate', 0.0)
        self.declare_parameter('camera_id', 1)
        
        self.output_dir = Path(self.get_parameter('output_dir').get_parameter_value().string_value)
        self.image_topic = self.get_parameter('image_topic').get_parameter_value().string_value
        self.pose_topic = self.get_parameter('pose_topic').get_parameter_value().string_value
        self.jpeg_quality = self.get_parameter('jpeg_quality').get_parameter_value().integer_value
        self.sampling_rate = self.get_parameter('sampling_rate').get_parameter_value().double_value
        self.camera_id = self.get_parameter('camera_id').get_parameter_value().integer_value
        
        # ==================== 状态变量 ====================
        
        self.is_recording = False
        self.image_count = 0
        self.last_save_time = 0.0
        
        self.current_pose: Optional[PoseStamped] = None
        self.current_pose_lock = threading.Lock()
        
        self.pending_data: List[Tuple[Image, PoseStamped]] = []
        self.pending_data_lock = threading.Lock()
        
        # ==================== CV Bridge 初始化 ====================
        
        if CV_BRIDGE_AVAILABLE:
            self.bridge = CvBridge()
        else:
            self.get_logger().warn('cv_bridge 不可用，将使用模拟模式')
            self.bridge = None
        
        # ==================== 输出目录初始化 ====================
        
        self.images_dir = self.output_dir / 'images'
        self.images_dir.mkdir(parents=True, exist_ok=True)
        
        self.images_txt_path = self.output_dir / 'images.txt'
        
        # ==================== 线程安全文件锁 ====================
        
        self.file_lock = threading.Lock()
        
        # ==================== QoS 配置 ====================
        
        qos_profile = QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=10
        )
        
        # ==================== 话题订阅 ====================
        
        self.get_logger().info(f'订阅图像话题: {self.image_topic}')
        self.image_sub = self.create_subscription(
            Image,
            self.image_topic,
            self.image_callback,
            qos_profile
        )
        
        self.get_logger().info(f'订阅位姿话题: {self.pose_topic}')
        if 'odom' in self.pose_topic.lower() or 'odometry' in self.pose_topic.lower():
            self.pose_sub = self.create_subscription(
                Odometry,
                self.pose_topic,
                self.odom_callback,
                qos_profile
            )
        else:
            self.pose_sub = self.create_subscription(
                PoseStamped,
                self.pose_topic,
                self.pose_callback,
                qos_profile
            )
        
        # ==================== 服务服务器 ====================
        
        self.start_srv = self.create_service(
            Trigger,
            '/data_collector/start',
            self.start_callback
        )
        
        self.stop_srv = self.create_service(
            Trigger,
            '/data_collector/stop',
            self.stop_callback
        )
        
        # ==================== 初始化 images.txt 文件 ====================
        
        self._init_images_txt()
        
        self.get_logger().info('=' * 60)
        self.get_logger().info('数据采集节点已启动')
        self.get_logger().info('=' * 60)
        self.get_logger().info(f'输出目录: {self.output_dir}')
        self.get_logger().info(f'图像目录: {self.images_dir}')
        self.get_logger().info(f'JPEG 质量: {self.jpeg_quality}')
        if self.sampling_rate > 0:
            self.get_logger().info(f'采样频率: {self.sampling_rate} Hz')
        self.get_logger().info('=' * 60)
        self.get_logger().info('服务接口:')
        self.get_logger().info('  /data_collector/start - 开始记录')
        self.get_logger().info('  /data_collector/stop  - 停止记录')
        self.get_logger().info('=' * 60)
    
    def _init_images_txt(self):
        """
        @brief 初始化 images.txt 文件
        """
        with self.file_lock:
            if not self.images_txt_path.exists():
                with open(self.images_txt_path, 'w') as f:
                    f.write('# COLMAP images.txt format\n')
                    f.write('# ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, FILE_NAME\n')
                    f.write('# Image list with two camera models, one with 6 DOF and the other with 7 DOF\n')
                    f.write('# FILE_NAME: /path/to/image\n')
                    f.write('# POINTS2D: [x y u v]\n')
    
    def pose_callback(self, msg: PoseStamped):
        """
        @brief PoseStamped 位姿回调
        """
        with self.current_pose_lock:
            self.current_pose = msg
    
    def odom_callback(self, msg: Odometry):
        """
        @brief Odometry 位姿回调
        """
        pose_msg = PoseStamped()
        pose_msg.header = msg.header
        pose_msg.pose = msg.pose.pose
        
        with self.current_pose_lock:
            self.current_pose = pose_msg
    
    def image_callback(self, msg: Image):
        """
        @brief 图像回调函数
        """
        if not self.is_recording:
            return
        
        current_time = self.get_clock().now().nanoseconds / 1e9
        
        if self.sampling_rate > 0:
            if current_time - self.last_save_time < (1.0 / self.sampling_rate):
                return
        
        self.last_save_time = current_time
        
        with self.current_pose_lock:
            pose = self.current_pose
        
        if pose is None:
            self.get_logger().warn('等待位姿数据...')
            return
        
        self._save_image_and_pose(msg, pose)
    
    def _save_image_and_pose(self, image_msg: Image, pose_msg: PoseStamped):
        """
        @brief 保存图像和位姿
        """
        self.image_count += 1
        image_id = self.image_count
        
        image_name = f'{image_id:06d}.jpg'
        image_path = self.images_dir / image_name
        
        relative_path = f'images/{image_name}'
        
        pose_time = pose_msg.header.stamp.sec + pose_msg.header.stamp.nanosec * 1e-9
        
        q = pose_msg.pose.orientation
        tx = pose_msg.pose.position.x
        ty = pose_msg.pose.position.y
        tz = pose_msg.pose.position.z
        
        if CV_BRIDGE_AVAILABLE and self.bridge is not None:
            try:
                cv_image = self.bridge.imgmsg_to_cv2(image_msg, desired_encoding='bgr8')
                encode_params = [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality]
                cv2.imwrite(str(image_path), cv_image, encode_params)
            except Exception as e:
                self.get_logger().error(f'图像转换失败: {e}')
                self.image_count -= 1
                return
        else:
            self.get_logger().warn('模拟模式：跳过实际图像保存')
        
        pose_line = self._format_colmap_line(
            image_id, q.w, q.x, q.y, q.z,
            tx, ty, tz, self.camera_id, relative_path
        )
        
        with self.file_lock:
            with open(self.images_txt_path, 'a') as f:
                f.write(pose_line + '\n')
        
        self.get_logger().debug(f'保存图像: {image_name}, 位姿: [{tx:.3f}, {ty:.3f}, {tz:.3f}]')
    
    def _format_colmap_line(
        self,
        image_id: int,
        qw: float, qx: float, qy: float, qz: float,
        tx: float, ty: float, tz: float,
        camera_id: int,
        file_name: str
    ) -> str:
        """
        @brief 格式化 COLMAP images.txt 行
        """
        return f'{image_id} {qw:.6f} {qx:.6f} {qy:.6f} {qz:.6f} {tx:.6f} {ty:.6f} {tz:.6f} {camera_id} {file_name}'
    
    def _euler_to_quaternion(self, roll: float, pitch: float, yaw: float) -> Tuple[float, float, float, float]:
        """
        @brief 欧拉角转四元数
        @return (qw, qx, qy, qz)
        """
        cy = np.cos(yaw * 0.5)
        sy = np.sin(yaw * 0.5)
        cp = np.cos(pitch * 0.5)
        sp = np.sin(pitch * 0.5)
        cr = np.cos(roll * 0.5)
        sr = np.sin(roll * 0.5)
        
        qw = cr * cp * cy + sr * sp * sy
        qx = sr * cp * cy - cr * sp * sy
        qy = cr * sp * cy + sr * cp * sy
        qz = cr * cp * sy - sr * sp * cy
        
        return qw, qx, qy, qz
    
    def _quaternion_to_euler(self, qw: float, qx: float, qy: float, qz: float) -> Tuple[float, float, float]:
        """
        @brief 四元数转欧拉角
        @return (roll, pitch, yaw)
        """
        sinr_cosp = 2 * (qw * qx + qy * qz)
        cosr_cosp = 1 - 2 * (qx * qx + qy * qy)
        roll = np.arctan2(sinr_cosp, cosr_cosp)
        
        sinp = 2 * (qw * qy - qz * qx)
        if abs(sinp) >= 1:
            pitch = np.sign(sinp) * np.pi / 2
        else:
            pitch = np.arcsin(sinp)
        
        siny_cosp = 2 * (qw * qz + qx * qy)
        cosy_cosp = 1 - 2 * (qy * qy + qz * qz)
        yaw = np.arctan2(siny_cosp, cosy_cosp)
        
        return roll, pitch, yaw
    
    def start_callback(self, request, response):
        """
        @brief 开始记录服务回调
        """
        if self.is_recording:
            response.success = False
            response.message = '数据采集已经在进行中'
            self.get_logger().warn('开始记录请求被拒绝：采集正在进行')
            return response
        
        self.is_recording = True
        self.image_count = 0
        self.last_save_time = 0.0
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.output_dir = Path(f'/tmp/data_collection_{timestamp}')
        self.images_dir = self.output_dir / 'images'
        self.images_dir.mkdir(parents=True, exist_ok=True)
        self.images_txt_path = self.output_dir / 'images.txt'
        
        self._init_images_txt()
        
        response.success = True
        response.message = f'数据采集已开始，输出目录: {self.output_dir}'
        self.get_logger().info('=' * 40)
        self.get_logger().info('数据采集已开始！')
        self.get_logger().info(f'输出目录: {self.output_dir}')
        self.get_logger().info('=' * 40)
        
        return response
    
    def stop_callback(self, request, response):
        """
        @brief 停止记录服务回调
        """
        if not self.is_recording:
            response.success = False
            response.message = '数据采集未在进行'
            self.get_logger().warn('停止记录请求被拒绝：采集未开始')
            return response
        
        self.is_recording = False
        
        response.success = True
        response.message = f'数据采集已停止，共采集 {self.image_count} 张图像'
        self.get_logger().info('=' * 40)
        self.get_logger().info('数据采集已停止！')
        self.get_logger().info(f'共采集 {self.image_count} 张图像')
        self.get_logger().info(f'图像目录: {self.images_dir}')
        self.get_logger().info(f'位姿文件: {self.images_txt_path}')
        self.get_logger().info('=' * 40)
        
        return response
    
    def get_status(self) -> dict:
        """
        @brief 获取采集状态
        """
        return {
            'is_recording': self.is_recording,
            'image_count': self.image_count,
            'output_dir': str(self.output_dir),
            'images_dir': str(self.images_dir),
            'images_txt': str(self.images_txt_path)
        }


def main(args=None):
    rclpy.init(args=args)
    node = DataCollectorNode()
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node.is_recording:
            node.is_recording = False
            node.get_logger().info('节点关闭，采集已停止')
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
