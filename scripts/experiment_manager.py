#!/usr/bin/env python3
"""
@file experiment_manager.py
@brief 实验编排管理器 - 论文数据收集核心调度器

功能说明：
1. 提供三种航线策略：
   - Strategy A: 水平环绕航线（基准组）
   - Strategy B: 变半径螺旋航线（对照组）
   - Strategy C: NBV 主动感知航线（实验组）
2. 自动发布航点到 /planner/target_waypoint
3. 检测航点到达，悬停采集数据
4. 记录实验数据（时间戳、位置、误差）
5. 实验完成后自动触发三维重建管线
6. 执行点云精度评估并生成综合报告

适用 ROS 2 Jazzy

@author NBV Planner Team
@date 2026-04-17
"""

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSHistoryPolicy
from geometry_msgs.msg import PoseStamped
from std_srvs.srv import Trigger
from std_msgs.msg import String, Bool
from nav_msgs.msg import Odometry
from mavros_msgs.msg import State
import math
import csv
import os
import json
import time
import subprocess
import threading
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Optional, List, Dict, Any
from dataclasses import dataclass, asdict


class OrchestratorState(Enum):
    """编排器状态枚举"""
    IDLE = "IDLE"
    RUNNING_FLIGHT = "RUNNING_FLIGHT"
    WAITING_DATA = "WAITING_DATA"
    RUNNING_RECONSTRUCTION = "RUNNING_RECONSTRUCTION"
    RUNNING_EVALUATION = "RUNNING_EVALUATION"
    COMPLETE = "COMPLETE"
    ERROR = "ERROR"


@dataclass
class ExperimentData:
    """实验数据记录"""
    waypoint_index: int
    target_x: float
    target_y: float
    target_z: float
    actual_x: float
    actual_y: float
    actual_z: float
    error_x: float
    error_y: float
    error_z: float
    timestamp: float


@dataclass
class EvaluationReport:
    """综合评估报告"""
    experiment_id: str
    timestamp: str
    strategy: str
    flight_stats: Dict[str, Any]
    reconstruction_stats: Dict[str, Any]
    evaluation_stats: Dict[str, Any]
    composite_score: float
    status: str


class ExperimentManager(Node):
    """
    @class ExperimentManager
    @brief 实验编排管理器节点
    
    负责执行预设航线策略，收集对比数据，
    并自动触发重建和评估管线生成综合报告
    """
    
    def __init__(self):
        super().__init__('experiment_manager')
        
        self._declare_parameters()
        self._init_state()
        self._init_publishers()
        self._init_subscribers()
        self._init_services()
        self._init_timers()
        self._create_output_directories()
        
        self.get_logger().info("=" * 60)
        self.get_logger().info("实验编排管理器已启动")
        self.get_logger().info("=" * 60)
        self._print_config()
    
    def _declare_parameters(self):
        """声明所有配置参数"""
        self.declare_parameter('plant.center_x', 0.0)
        self.declare_parameter('plant.center_y', 0.0)
        self.declare_parameter('plant.center_z', 0.3)
        self.plant_center = [
            self.get_parameter('plant.center_x').get_parameter_value().double_value,
            self.get_parameter('plant.center_y').get_parameter_value().double_value,
            self.get_parameter('plant.center_z').get_parameter_value().double_value
        ]
        
        self.declare_parameter('strategy_a.altitude', 10.0)
        self.declare_parameter('strategy_a.radius', 3.0)
        self.declare_parameter('strategy_a.num_waypoints', 12)
        
        self.declare_parameter('strategy_b.altitude_min', 5.0)
        self.declare_parameter('strategy_b.altitude_max', 12.0)
        self.declare_parameter('strategy_b.radius_min', 2.0)
        self.declare_parameter('strategy_b.radius_max', 4.0)
        self.declare_parameter('strategy_b.num_waypoints', 20)
        
        self.declare_parameter('hover_duration', 1.5)
        self.declare_parameter('arrival_threshold', 0.3)
        self.declare_parameter('publish_rate', 10.0)
        
        self.declare_parameter('orchestrator.data_output_dir', '/tmp/nbv_experiment/data')
        self.declare_parameter('orchestrator.reconstruction_output_dir', '/tmp/nbv_experiment/reconstruction')
        self.declare_parameter('orchestrator.ground_truth_path', '/tmp/nbv_experiment/ground_truth.pcd')
        self.declare_parameter('orchestrator.auto_reconstruction', True)
        self.declare_parameter('orchestrator.reconstruction_method', 'colmap')
        self.declare_parameter('orchestrator.evaluation_report_path', '/tmp/nbv_experiment/report.json')
        self.declare_parameter('orchestrator.flight_timeout', 600.0)
        self.declare_parameter('orchestrator.reconstruction_timeout', 1800.0)
        
        self.hover_duration = self.get_parameter('hover_duration').get_parameter_value().double_value
        self.arrival_threshold = self.get_parameter('arrival_threshold').get_parameter_value().double_value
        self.publish_rate = self.get_parameter('publish_rate').get_parameter_value().double_value
        
        self.data_output_dir = Path(self.get_parameter('orchestrator.data_output_dir').get_parameter_value().string_value)
        self.reconstruction_output_dir = Path(self.get_parameter('orchestrator.reconstruction_output_dir').get_parameter_value().string_value)
        self.ground_truth_path = Path(self.get_parameter('orchestrator.ground_truth_path').get_parameter_value().string_value)
        self.auto_reconstruction = self.get_parameter('orchestrator.auto_reconstruction').get_parameter_value().bool_value
        self.reconstruction_method = self.get_parameter('orchestrator.reconstruction_method').get_parameter_value().string_value
        self.evaluation_report_path = Path(self.get_parameter('orchestrator.evaluation_report_path').get_parameter_value().string_value)
        self.flight_timeout = self.get_parameter('orchestrator.flight_timeout').get_parameter_value().double_value
        self.reconstruction_timeout = self.get_parameter('orchestrator.reconstruction_timeout').get_parameter_value().double_value
    
    def _init_state(self):
        """初始化状态变量"""
        self.current_waypoints = []
        self.current_waypoint_index = 0
        self.is_executing = False
        self.last_pose = [0.0, 0.0, 0.0]
        self.arrival_time = None
        self.experiment_data = []
        
        self.orchestrator_state = OrchestratorState.IDLE
        self.current_strategy = None
        self.current_experiment_id = None
        self.flight_start_time = None
        self.current_data_dir = None
        self.reconstruction_process = None
        self.evaluation_result: Optional[EvaluationReport] = None
        
        self.state_lock = threading.Lock()
        self.fsm_callbacks: Dict[OrchestratorState, callable] = {}
    
    def _init_publishers(self):
        """初始化发布者"""
        qos_profile = QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=10
        )
        
        self.waypoint_pub = self.create_publisher(
            PoseStamped,
            '/planner/target_waypoint',
            10
        )
        
        self.status_pub = self.create_publisher(
            String,
            '/orchestrator/status',
            10
        )
        
        self.data_ready_pub = self.create_publisher(
            String,
            '/orchestrator/data_ready',
            10
        )
    
    def _init_subscribers(self):
        """初始化订阅者"""
        qos_profile = QoSProfile(
            reliability=QoSReliabilityPolicy.RELIABLE,
            history=QoSHistoryPolicy.KEEP_LAST,
            depth=10
        )
        
        self.pose_sub = self.create_subscription(
            PoseStamped,
            '/mavros/local_position/pose',
            self._pose_callback,
            qos_profile
        )
        
        self.state_sub = self.create_subscription(
            State,
            '/mavros/state',
            self._state_callback,
            qos_profile
        )
        
        self.stop_signal_sub = self.create_subscription(
            Bool,
            '/experiment/stop_signal',
            self._stop_signal_callback,
            qos_profile
        )
    
    def _init_services(self):
        """初始化服务服务器"""
        self.strategy_a_srv = self.create_service(
            Trigger,
            '/experiment/strategy_a',
            self._execute_strategy_a_callback
        )
        
        self.strategy_b_srv = self.create_service(
            Trigger,
            '/experiment/strategy_b',
            self._execute_strategy_b_callback
        )
        
        self.strategy_c_srv = self.create_service(
            Trigger,
            '/experiment/strategy_c',
            self._execute_strategy_c_callback
        )
        
        self.stop_srv = self.create_service(
            Trigger,
            '/experiment/stop',
            self._stop_callback
        )
        
        self.run_full_pipeline_srv = self.create_service(
            Trigger,
            '/experiment/run_full_pipeline',
            self._run_full_pipeline_callback
        )
        
        self.trigger_reconstruction_srv = self.create_service(
            Trigger,
            '/experiment/trigger_reconstruction',
            self._trigger_reconstruction_callback
        )
        
        self.trigger_evaluation_srv = self.create_service(
            Trigger,
            '/experiment/trigger_evaluation',
            self._trigger_evaluation_callback
        )
        
        self.status_srv = self.create_service(
            Trigger,
            '/orchestrator/status',
            self._get_status_callback
        )
    
    def _init_timers(self):
        """初始化定时器"""
        self.timer = self.create_timer(1.0 / self.publish_rate, self._timer_callback)
        self.status_timer = self.create_timer(1.0, self._status_timer_callback)
        self.flight_timeout_timer = self.create_timer(1.0, self._flight_timeout_callback)
        self.flight_timeout_timer.cancel()
    
    def _create_output_directories(self):
        """创建输出目录"""
        self.data_output_dir.mkdir(parents=True, exist_ok=True)
        self.reconstruction_output_dir.mkdir(parents=True, exist_ok=True)
        self.evaluation_report_path.parent.mkdir(parents=True, exist_ok=True)
    
    def _print_config(self):
        """打印配置信息"""
        self.get_logger().info(f"植物中心：[{self.plant_center[0]:.2f}, {self.plant_center[1]:.2f}, {self.plant_center[2]:.2f}]")
        self.get_logger().info(f"悬停时间：{self.hover_duration} 秒")
        self.get_logger().info(f"到达阈值：{self.arrival_threshold} 米")
        self.get_logger().info(f"自动重建：{self.auto_reconstruction}")
        self.get_logger().info(f"重建方法：{self.reconstruction_method}")
        self.get_logger().info(f"数据输出：{self.data_output_dir}")
        self.get_logger().info(f"重建输出：{self.reconstruction_output_dir}")
        self.get_logger().info("=" * 60)
        self.get_logger().info("可用服务:")
        self.get_logger().info("   - /experiment/strategy_a (水平环绕)")
        self.get_logger().info("   - /experiment/strategy_b (变半径螺旋)")
        self.get_logger().info("   - /experiment/strategy_c (NBV 规划)")
        self.get_logger().info("   - /experiment/stop (停止执行)")
        self.get_logger().info("   - /experiment/run_full_pipeline (完整流程)")
        self.get_logger().info("   - /experiment/trigger_reconstruction (仅重建)")
        self.get_logger().info("   - /experiment/trigger_evaluation (仅评估)")
        self.get_logger().info("   - /orchestrator/status (查询状态)")
        self.get_logger().info("=" * 60)
    
    def _set_state(self, new_state: OrchestratorState):
        """设置编排器状态"""
        with self.state_lock:
            old_state = self.orchestrator_state
            self.orchestrator_state = new_state
            self.get_logger().info(f"状态转换: {old_state.value} -> {new_state.value}")
            
            if new_state == OrchestratorState.RUNNING_FLIGHT:
                self.flight_start_time = time.time()
                self.flight_timeout_timer.reset()
            elif new_state == OrchestratorState.WAITING_DATA:
                self.flight_timeout_timer.cancel()
    
    def _pose_callback(self, msg: PoseStamped):
        """无人机位姿回调"""
        self.last_pose = [
            msg.pose.position.x,
            msg.pose.position.y,
            msg.pose.position.z
        ]
    
    def _state_callback(self, msg: State):
        """MAVROS 状态回调"""
        if msg.mode != "AUTO" and self.is_executing:
            self.get_logger().warn("检测到飞行模式切换，实验可能已终止")
    
    def _stop_signal_callback(self, msg: Bool):
        """停止信号回调"""
        if msg.data and self.is_executing:
            self.get_logger().info("收到停止信号")
            self._stop_experiment()
    
    def _timer_callback(self):
        """主定时器回调"""
        if not self.is_executing or len(self.current_waypoints) == 0:
            return
        
        if self.current_waypoint_index >= len(self.current_waypoints):
            self._finish_experiment()
            return
        
        if self.arrival_time is None:
            if self._check_arrival():
                self.arrival_time = self.get_clock().now()
                self.get_logger().info(f"到达航点 {self.current_waypoint_index + 1}/{len(self.current_waypoints)}")
        else:
            elapsed = (self.get_clock().now() - self.arrival_time).nanoseconds / 1e9
            if elapsed >= self.hover_duration:
                self._record_waypoint_data()
                self.current_waypoint_index += 1
                self.arrival_time = None
                
                if self.current_waypoint_index < len(self.current_waypoints):
                    self._publish_waypoint(self.current_waypoints[self.current_waypoint_index])
                    self.get_logger().info(f"发布航点 {self.current_waypoint_index + 1}/{len(self.current_waypoints)}")
    
    def _status_timer_callback(self):
        """状态发布定时器"""
        status_msg = String()
        status_data = {
            'state': self.orchestrator_state.value,
            'strategy': self.current_strategy,
            'experiment_id': self.current_experiment_id,
            'waypoint_progress': f"{self.current_waypoint_index}/{len(self.current_waypoints)}" if self.current_waypoints else "N/A"
        }
        status_msg.data = json.dumps(status_data)
        self.status_pub.publish(status_msg)
    
    def _flight_timeout_callback(self):
        """飞行超时检测"""
        if self.flight_start_time and self.is_executing:
            elapsed = time.time() - self.flight_start_time
            if elapsed > self.flight_timeout:
                self.get_logger().error(f"飞行超时 ({self.flight_timeout}s)，强制停止")
                self._stop_experiment()
                self._set_state(OrchestratorState.ERROR)
    
    def _check_arrival(self) -> bool:
        """检查是否到达当前航点"""
        if self.current_waypoint_index >= len(self.current_waypoints):
            return False
        
        target = self.current_waypoints[self.current_waypoint_index]
        dx = target['x'] - self.last_pose[0]
        dy = target['y'] - self.last_pose[1]
        dz = target['z'] - self.last_pose[2]
        distance = math.sqrt(dx*dx + dy*dy + dz*dz)
        
        return distance < self.arrival_threshold
    
    def _publish_waypoint(self, waypoint: Dict[str, float]):
        """发布航点"""
        msg = PoseStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'map'
        
        msg.pose.position.x = waypoint['x']
        msg.pose.position.y = waypoint['y']
        msg.pose.position.z = waypoint['z']
        
        dx = self.plant_center[0] - waypoint['x']
        dy = self.plant_center[1] - waypoint['y']
        dz = self.plant_center[2] - waypoint['z']
        
        yaw = math.atan2(dy, dx)
        pitch = -math.atan2(abs(dz), math.sqrt(dx*dx + dy*dy))
        
        from tf2_geometry_msgs import tf2_geometry_msgs
        from tf2_py import Quaternion
        
        q = Quaternion()
        q.w = math.cos(yaw / 2) * math.cos(pitch / 2)
        q.x = math.sin(yaw / 2) * math.sin(pitch / 2)
        q.y = math.sin(yaw / 2) * math.cos(pitch / 2)
        q.z = math.cos(yaw / 2) * math.sin(pitch / 2)
        
        msg.pose.orientation.x = q.x
        msg.pose.orientation.y = q.y
        msg.pose.orientation.z = q.z
        msg.pose.orientation.w = q.w
        
        self.waypoint_pub.publish(msg)
    
    def _record_waypoint_data(self):
        """记录航点数据"""
        waypoint = self.current_waypoints[self.current_waypoint_index]
        data = ExperimentData(
            waypoint_index=self.current_waypoint_index,
            target_x=waypoint['x'],
            target_y=waypoint['y'],
            target_z=waypoint['z'],
            actual_x=self.last_pose[0],
            actual_y=self.last_pose[1],
            actual_z=self.last_pose[2],
            error_x=waypoint['x'] - self.last_pose[0],
            error_y=waypoint['y'] - self.last_pose[1],
            error_z=waypoint['z'] - self.last_pose[2],
            timestamp=self.get_clock().now().nanoseconds / 1e9
        )
        self.experiment_data.append(data)
    
    def _generate_experiment_id(self) -> str:
        """生成实验唯一标识"""
        return datetime.now().strftime('%Y%m%d_%H%M%S')
    
    def _start_new_experiment(self, strategy: str, waypoints: List[Dict]):
        """启动新实验"""
        self.current_experiment_id = self._generate_experiment_id()
        self.current_strategy = strategy
        self.current_waypoints = waypoints
        self.current_waypoint_index = 0
        self.experiment_data = []
        self.arrival_time = None
        self.is_executing = True
        
        self.current_data_dir = self.data_output_dir / self.current_experiment_id
        self.current_data_dir.mkdir(parents=True, exist_ok=True)
        
        self._set_state(OrchestratorState.RUNNING_FLIGHT)
        self.get_logger().info(f"实验 {self.current_experiment_id} 启动: {strategy}")
        
        if waypoints:
            self._publish_waypoint(waypoints[0])
            self.get_logger().info(f"发布首个航点")
    
    def _finish_experiment(self):
        """实验完成处理"""
        self.is_executing = False
        self.get_logger().info(f"飞行完成，共 {len(self.experiment_data)} 个航点")
        
        self._save_experiment_data()
        
        if self.auto_reconstruction:
            self._set_state(OrchestratorState.WAITING_DATA)
            self.get_logger().info("等待数据采集完成...")
            threading.Thread(target=self._delayed_reconstruction, daemon=True).start()
        else:
            self._set_state(OrchestratorState.COMPLETE)
    
    def _delayed_reconstruction(self):
        """延迟触发重建"""
        time.sleep(2)
        self.get_logger().info("数据采集等待结束，开始重建")
        self._trigger_reconstruction_pipeline()
    
    def _save_experiment_data(self):
        """保存实验数据"""
        if not self.current_data_dir:
            self.current_data_dir = self.data_output_dir / self.current_experiment_id
            self.current_data_dir.mkdir(parents=True, exist_ok=True)
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        csv_path = self.current_data_dir / f'experiment_data_{timestamp}.csv'
        
        with open(csv_path, 'w', newline='') as csvfile:
            fieldnames = ['waypoint_index', 'target_x', 'target_y', 'target_z',
                         'actual_x', 'actual_y', 'actual_z',
                         'error_x', 'error_y', 'error_z', 'timestamp']
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            
            writer.writeheader()
            for data in self.experiment_data:
                writer.writerow(asdict(data))
        
        self.get_logger().info(f"实验数据已保存: {csv_path}")
        
        metadata = {
            'experiment_id': self.current_experiment_id,
            'strategy': self.current_strategy,
            'timestamp': timestamp,
            'num_waypoints': len(self.experiment_data),
            'waypoints': [asdict(d) for d in self.experiment_data]
        }
        
        metadata_path = self.current_data_dir / 'metadata.json'
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)
    
    def _trigger_reconstruction_pipeline(self):
        """触发重建管线"""
        self._set_state(OrchestratorState.RUNNING_RECONSTRUCTION)
        
        image_dir = self.current_data_dir / 'images'
        if not image_dir.exists():
            self.get_logger().warn(f"图像目录不存在: {image_dir}")
            image_dir = self.current_data_dir
        
        reconstruction_output = self.reconstruction_output_dir / self.current_experiment_id
        
        self.get_logger().info("开始三维重建...")
        self.get_logger().info(f"  输入: {image_dir}")
        self.get_logger().info(f"  输出: {reconstruction_output}")
        self.get_logger().info(f"  方法: {self.reconstruction_method}")
        
        batch_recon_path = Path(__file__).parent / 'reconstruction' / 'batch_reconstruction.py'
        
        if not batch_recon_path.exists():
            batch_recon_path = Path(__file__).parent / 'batch_reconstruction.py'
        
        cmd = [
            sys.executable, str(batch_recon_path),
            '--input', str(image_dir),
            '--output', str(reconstruction_output),
            '--method', self.reconstruction_method
        ]
        
        def run_reconstruction():
            try:
                result = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=self.reconstruction_timeout
                )
                
                if result.returncode == 0:
                    self.get_logger().info("重建完成")
                    self._trigger_evaluation_pipeline()
                else:
                    self.get_logger().error(f"重建失败: {result.stderr}")
                    self._set_state(OrchestratorState.ERROR)
                    
            except subprocess.TimeoutExpired:
                self.get_logger().error("重建超时")
                self._set_state(OrchestratorState.ERROR)
            except Exception as e:
                self.get_logger().error(f"重建异常: {e}")
                self._set_state(OrchestratorState.ERROR)
        
        threading.Thread(target=run_reconstruction, daemon=True).start()
    
    def _trigger_evaluation_pipeline(self):
        """触发评估管线"""
        self._set_state(OrchestratorState.RUNNING_EVALUATION)
        
        reconstruction_output = self.reconstruction_output_dir / self.current_experiment_id
        pointcloud_path = reconstruction_output / self.reconstruction_method / 'pointcloud.ply'
        
        if not pointcloud_path.exists():
            pcd_files = list(reconstruction_output.rglob('*.ply')) + list(reconstruction_output.rglob('*.pcd'))
            if pcd_files:
                pointcloud_path = pcd_files[0]
            else:
                self.get_logger().error("未找到重建点云文件")
                self._set_state(OrchestratorState.ERROR)
                return
        
        if not self.ground_truth_path.exists():
            self.get_logger().warn(f"Ground truth 文件不存在: {self.ground_truth_path}")
            self._set_state(OrchestratorState.COMPLETE)
            return
        
        evaluation_output = self.evaluation_report_path.parent / f'{self.current_experiment_id}_report.json'
        
        self.get_logger().info("开始点云评估...")
        self.get_logger().info(f"  重建点云: {pointcloud_path}")
        self.get_logger().info(f"  真实值: {self.ground_truth_path}")
        self.get_logger().info(f"  报告: {evaluation_output}")
        
        pointcloud_eval_path = Path(__file__).parent / 'pointcloud_evaluator.py'
        
        cmd = [
            sys.executable, str(pointcloud_eval_path),
            '-r', str(pointcloud_path),
            '-g', str(self.ground_truth_path),
            '-o', str(evaluation_output),
            '--visualize'
        ]
        
        def run_evaluation():
            try:
                result = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=300
                )
                
                if result.returncode in [0, 1]:
                    self.get_logger().info("评估完成")
                    self._generate_comprehensive_report(evaluation_output)
                    self._set_state(OrchestratorState.COMPLETE)
                else:
                    self.get_logger().error(f"评估失败: {result.stderr}")
                    self._set_state(OrchestratorState.ERROR)
                    
            except subprocess.TimeoutExpired:
                self.get_logger().error("评估超时")
                self._set_state(OrchestratorState.ERROR)
            except Exception as e:
                self.get_logger().error(f"评估异常: {e}")
                self._set_state(OrchestratorState.ERROR)
        
        threading.Thread(target=run_evaluation, daemon=True).start()
    
    def _generate_comprehensive_report(self, evaluation_output: Path):
        """生成综合评估报告"""
        self.get_logger().info("=" * 60)
        self.get_logger().info("综合评估报告")
        self.get_logger().info("=" * 60)
        
        flight_stats = self._compute_flight_stats()
        
        reconstruction_stats = {'method': self.reconstruction_method}
        if evaluation_output.exists():
            try:
                with open(evaluation_output) as f:
                    eval_data = json.load(f)
                    reconstruction_stats.update({
                        'point_count': eval_data.get('reconstructed_phenotype', {}).get('point_count', 0),
                        'coverage_rate': eval_data.get('reconstructed_phenotype', {}).get('coverage_rate', 0)
                    })
            except Exception as e:
                self.get_logger().warn(f"读取评估结果失败: {e}")
        
        evaluation_stats = {}
        composite_score = 0.0
        if evaluation_output.exists():
            try:
                with open(evaluation_output) as f:
                    eval_data = json.load(f)
                    evaluation_stats = {
                        'chamfer_distance': eval_data.get('chamfer_distance', 0),
                        'hausdorff_distance': eval_data.get('hausdorff_distance', 0),
                        'height_error': eval_data.get('height_error', 0),
                        'crown_width_error': eval_data.get('crown_width_error', 0),
                        'biomass_error': eval_data.get('biomass_error', 0)
                    }
                    composite_score = self._compute_composite_score(eval_data)
            except Exception as e:
                self.get_logger().warn(f"读取评估结果失败: {e}")
        
        self.evaluation_result = EvaluationReport(
            experiment_id=self.current_experiment_id,
            timestamp=datetime.now().isoformat(),
            strategy=self.current_strategy or 'unknown',
            flight_stats=flight_stats,
            reconstruction_stats=reconstruction_stats,
            evaluation_stats=evaluation_stats,
            composite_score=composite_score,
            status='COMPLETE'
        )
        
        final_report_path = self.evaluation_report_path
        with open(final_report_path, 'w') as f:
            json.dump(asdict(self.evaluation_result), f, indent=2, ensure_ascii=False)
        
        self._print_comprehensive_report(flight_stats, reconstruction_stats, evaluation_stats, composite_score)
    
    def _compute_flight_stats(self) -> Dict[str, Any]:
        """计算飞行统计数据"""
        if not self.experiment_data:
            return {}
        
        total_waypoints = len(self.experiment_data)
        
        first_time = self.experiment_data[0].timestamp if self.experiment_data else 0
        last_time = self.experiment_data[-1].timestamp if self.experiment_data else 0
        total_time = last_time - first_time
        
        total_distance = 0.0
        max_errors = {'x': 0.0, 'y': 0.0, 'z': 0.0}
        
        for i, data in enumerate(self.experiment_data):
            if i > 0:
                prev = self.experiment_data[i - 1]
                dx = data.target_x - prev.target_x
                dy = data.target_y - prev.target_y
                dz = data.target_z - prev.target_z
                total_distance += math.sqrt(dx*dx + dy*dy + dz*dz)
            
            max_errors['x'] = max(max_errors['x'], abs(data.error_x))
            max_errors['y'] = max(max_errors['y'], abs(data.error_y))
            max_errors['z'] = max(max_errors['z'], abs(data.error_z))
        
        return {
            'total_waypoints': total_waypoints,
            'total_time': total_time,
            'total_path_length': total_distance,
            'max_position_error': max_errors
        }
    
    def _compute_composite_score(self, eval_data: Dict) -> float:
        """计算综合评分"""
        score = 100.0
        
        height_error_pct = abs(eval_data.get('height_error_percent', 0))
        crown_error_pct = abs(eval_data.get('crown_width_error_percent', 0))
        biomass_error_pct = abs(eval_data.get('biomass_error_percent', 0))
        
        score -= min(height_error_pct, 50) * 0.5
        score -= min(crown_error_pct, 50) * 0.3
        score -= min(biomass_error_pct, 50) * 0.2
        
        cd = eval_data.get('chamfer_distance', 0)
        score -= min(cd * 100, 20)
        
        return max(score, 0)
    
    def _print_comprehensive_report(
        self,
        flight_stats: Dict,
        reconstruction_stats: Dict,
        evaluation_stats: Dict,
        composite_score: float
    ):
        """打印综合报告"""
        self.get_logger().info("=" * 60)
        self.get_logger().info("飞行数据统计")
        self.get_logger().info("-" * 40)
        self.get_logger().info(f"  航点数量: {flight_stats.get('total_waypoints', 0)}")
        self.get_logger().info(f"  飞行时间: {flight_stats.get('total_time', 0):.2f}s")
        self.get_logger().info(f"  路径总长: {flight_stats.get('total_path_length', 0):.2f}m")
        self.get_logger().info(f"  最大位置误差: X={flight_stats.get('max_position_error', {}).get('x', 0):.3f}m, "
                              f"Y={flight_stats.get('max_position_error', {}).get('y', 0):.3f}m, "
                              f"Z={flight_stats.get('max_position_error', {}).get('z', 0):.3f}m")
        
        self.get_logger().info("-" * 40)
        self.get_logger().info("重建质量指标")
        self.get_logger().info("-" * 40)
        self.get_logger().info(f"  重建方法: {reconstruction_stats.get('method', 'N/A')}")
        self.get_logger().info(f"  点数: {reconstruction_stats.get('point_count', 'N/A')}")
        self.get_logger().info(f"  覆盖率: {reconstruction_stats.get('coverage_rate', 0)*100:.2f}%" if reconstruction_stats.get('coverage_rate') else "  覆盖率: N/A")
        
        self.get_logger().info("-" * 40)
        self.get_logger().info("表型精度评估")
        self.get_logger().info("-" * 40)
        self.get_logger().info(f"  倒角距离: {evaluation_stats.get('chamfer_distance', 0):.4f}m")
        self.get_logger().info(f"  豪斯多夫距离: {evaluation_stats.get('hausdorff_distance', 0):.4f}m")
        self.get_logger().info(f"  株高误差: {evaluation_stats.get('height_error', 0):.4f}m")
        self.get_logger().info(f"  冠幅误差: {evaluation_stats.get('crown_width_error', 0):.4f}m")
        self.get_logger().info(f"  生物量误差: {evaluation_stats.get('biomass_error', 0):.2f}g")
        
        self.get_logger().info("=" * 60)
        self.get_logger().info(f"综合评分: {composite_score:.2f}/100")
        self.get_logger().info("=" * 60)
    
    def _stop_experiment(self):
        """停止实验"""
        self.is_executing = False
        self.current_waypoints = []
        self.current_waypoint_index = 0
        self.arrival_time = None
        self.flight_timeout_timer.cancel()
        
        if self.orchestrator_state == OrchestratorState.RUNNING_FLIGHT:
            self._set_state(OrchestratorState.IDLE)
        
        self.get_logger().info("实验已停止")
    
    def _generate_strategy_a_waypoints(self) -> List[Dict]:
        """生成策略 A 航点"""
        altitude = self.get_parameter('strategy_a.altitude').get_parameter_value().double_value
        radius = self.get_parameter('strategy_a.radius').get_parameter_value().double_value
        num_waypoints = self.get_parameter('strategy_a.num_waypoints').get_parameter_value().integer_value
        
        waypoints = []
        angle_step = 2 * math.pi / num_waypoints
        
        for i in range(num_waypoints):
            angle = i * angle_step
            x = self.plant_center[0] + radius * math.cos(angle)
            y = self.plant_center[1] + radius * math.sin(angle)
            z = altitude
            waypoints.append({'x': x, 'y': y, 'z': z})
        
        return waypoints
    
    def _generate_strategy_b_waypoints(self) -> List[Dict]:
        """生成策略 B 航点"""
        alt_min = self.get_parameter('strategy_b.altitude_min').get_parameter_value().double_value
        alt_max = self.get_parameter('strategy_b.altitude_max').get_parameter_value().double_value
        rad_min = self.get_parameter('strategy_b.radius_min').get_parameter_value().double_value
        rad_max = self.get_parameter('strategy_b.radius_max').get_parameter_value().double_value
        num_waypoints = self.get_parameter('strategy_b.num_waypoints').get_parameter_value().integer_value
        
        waypoints = []
        
        for i in range(num_waypoints):
            progress = i / (num_waypoints - 1) if num_waypoints > 1 else 0
            angle = progress * 4 * math.pi
            altitude = alt_min + progress * (alt_max - alt_min)
            radius = rad_min + progress * (rad_max - rad_min)
            
            x = self.plant_center[0] + radius * math.cos(angle)
            y = self.plant_center[1] + radius * math.sin(angle)
            z = altitude
            waypoints.append({'x': x, 'y': y, 'z': z})
        
        return waypoints
    
    def _execute_strategy_a_callback(self, request, response):
        """策略 A 服务回调"""
        if self.is_executing:
            response.success = False
            response.message = "已有实验正在执行"
            return response
        
        waypoints = self._generate_strategy_a_waypoints()
        self._start_new_experiment("strategy_a", waypoints)
        
        response.success = True
        response.message = f"策略 A 已启动，共 {len(waypoints)} 个航点"
        return response
    
    def _execute_strategy_b_callback(self, request, response):
        """策略 B 服务回调"""
        if self.is_executing:
            response.success = False
            response.message = "已有实验正在执行"
            return response
        
        waypoints = self._generate_strategy_b_waypoints()
        self._start_new_experiment("strategy_b", waypoints)
        
        response.success = True
        response.message = f"策略 B 已启动，共 {len(waypoints)} 个航点"
        return response
    
    def _execute_strategy_c_callback(self, request, response):
        """策略 C 服务回调"""
        if self.is_executing:
            response.success = False
            response.message = "已有实验正在执行"
            return response
        
        self._start_new_experiment("strategy_c", [])
        
        response.success = True
        response.message = "策略 C 已启动（NBV 自主规划）"
        return response
    
    def _stop_callback(self, request, response):
        """停止服务回调"""
        self._stop_experiment()
        
        response.success = True
        response.message = "实验已停止"
        return response
    
    def _run_full_pipeline_callback(self, request, response):
        """完整流程服务回调"""
        if self.orchestrator_state not in [OrchestratorState.IDLE, OrchestratorState.COMPLETE]:
            response.success = False
            response.message = f"当前状态不允许启动: {self.orchestrator_state.value}"
            return response
        
        self._trigger_reconstruction_pipeline()
        
        response.success = True
        response.message = "完整流程已启动"
        return response
    
    def _trigger_reconstruction_callback(self, request, response):
        """重建触发服务回调"""
        if self.orchestrator_state == OrchestratorState.RUNNING_RECONSTRUCTION:
            response.success = False
            response.message = "重建已在进行中"
            return response
        
        self._trigger_reconstruction_pipeline()
        
        response.success = True
        response.message = "重建已触发"
        return response
    
    def _trigger_evaluation_callback(self, request, response):
        """评估触发服务回调"""
        if self.orchestrator_state in [OrchestratorState.RUNNING_EVALUATION, OrchestratorState.RUNNING_RECONSTRUCTION]:
            response.success = False
            response.message = f"当前状态不允许评估: {self.orchestrator_state.value}"
            return response
        
        self._trigger_evaluation_pipeline()
        
        response.success = True
        response.message = "评估已触发"
        return response
    
    def _get_status_callback(self, request, response):
        """状态查询服务回调"""
        status_info = {
            'state': self.orchestrator_state.value,
            'strategy': self.current_strategy,
            'experiment_id': self.current_experiment_id,
            'waypoint_progress': f"{self.current_waypoint_index}/{len(self.current_waypoints)}" if self.current_waypoints else "N/A",
            'is_executing': self.is_executing
        }
        
        response.success = True
        response.message = json.dumps(status_info)
        return response


import sys

def main(args=None):
    rclpy.init(args=args)
    node = ExperimentManager()
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
