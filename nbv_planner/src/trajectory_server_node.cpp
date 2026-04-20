/**
 * @file trajectory_server_node.cpp
 * @brief 轨迹服务器节点 - 五次多项式 (Minimum Jerk) 轨迹生成器
 * 
 * 功能说明：
 * 1. 订阅 NBV 规划器发布的离散航点 (/planner/target_waypoint)
 * 2. 接收航点后，生成平滑的五次多项式轨迹 (Minimum Jerk)
 * 3. 以 50Hz 频率发布轨迹采样点到 /mavros/setpoint_position/local
 * 
 * 核心算法：五次多项式闭式解 (Minimum Jerk)
 * 
 * 数学原理：
 * 为了保证起点和终点的速度 (v) 和加速度 (a) 均为 0，位置 x(t) 的方程为：
 * x(t) = x0 + (xf - x0) * [ 10(t/T)^3 - 15(t/T)^4 + 6(t/T)^5 ]
 * 
 * 其中 T 是预估的飞行总时间，t 是当前逝去的时间 (0 ≤ t ≤ T)
 * 此公式独立应用于 X, Y, Z 和 Yaw
 * 
 * 预估飞行时间 T 计算：
 * T = max(D / V_max, |ΔYaw| / ω_max, T_min)
 * 其中：V_max = 1.0 m/s, ω_max = 0.5 rad/s, T_min = 2.0 s
 * 
 * @author NBV Planner Team
 * @date 2026-03-29
 */

#include <rclcpp/rclcpp.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <mavros_msgs/msg/state.hpp>
#include <tf2/LinearMath/Quaternion.h>
#include <tf2/LinearMath/Matrix3x3.h>
#include <tf2_geometry_msgs/tf2_geometry_msgs.hpp>
#include <Eigen/Dense>
#include <cmath>
#include <algorithm>

namespace nbv_planner {

/**
 * @class TrajectoryServerNode
 * @brief 轨迹服务器节点类 - 五次多项式轨迹生成器
 * 
 * 负责将离散的 NBV 航点转换为平滑的可执行轨迹
 * 使用 Minimum Jerk 五次多项式保证轨迹的平滑性
 */
class TrajectoryServerNode : public rclcpp::Node {
public:
    TrajectoryServerNode() : Node("trajectory_server") {
        RCLCPP_INFO(this->get_logger(), "========================================");
        RCLCPP_INFO(this->get_logger(), "🚀 轨迹平滑控制节点已启动 (Quintic Polynomial)!");
        RCLCPP_INFO(this->get_logger(), "📐 Minimum Jerk 五次多项式已激活");
        RCLCPP_INFO(this->get_logger(), "========================================");
        
        // 1. 声明和获取参数
        double v_max = this->declare_parameter<double>("trajectory.v_max", 1.0);
        double omega_max = this->declare_parameter<double>("trajectory.omega_max", 0.5);
        double t_min = this->declare_parameter<double>("trajectory.t_min", 2.0);
        
        // 存储参数
        v_max_ = v_max;
        omega_max_ = omega_max;
        t_min_ = t_min;
        
        // 2. 初始化状态变量
        start_pose_.resize(4);   // [x0, y0, z0, yaw0]
        end_pose_.resize(4);     // [xf, yf, zf, yawf]
        start_pose_ << 0.0, 0.0, 0.0, 0.0;
        end_pose_ << 0.0, 0.0, 0.0, 0.0;
        
        current_pose_.resize(4); // 当前真实位姿
        current_pose_ << 0.0, 0.0, 0.0, 0.0;
        
        is_executing_ = false;
        has_pose_ = false;
        trajectory_time_ = 0.0;
        trajectory_duration_ = 0.0;
        
        // 3. 初始化订阅者
        waypoint_sub_ = this->create_subscription<geometry_msgs::msg::PoseStamped>(
            "/planner/target_waypoint", 10,
            std::bind(&TrajectoryServerNode::waypoint_callback, this, std::placeholders::_1));
            
        pose_sub_ = this->create_subscription<geometry_msgs::msg::PoseStamped>(
            "/mavros/local_position/pose", 10,
            std::bind(&TrajectoryServerNode::pose_callback, this, std::placeholders::_1));
            
        // 4. 初始化发布者 (50Hz MAVROS Setpoint)
        setpoint_pub_ = this->create_publisher<geometry_msgs::msg::PoseStamped>(
            "/mavros/setpoint_position/local", 10);
            
        // 5. 50Hz 控制循环 (20ms 周期)
        timer_ = this->create_wall_timer(
            std::chrono::milliseconds(20), // 50Hz
            std::bind(&TrajectoryServerNode::control_loop, this));
        
        RCLCPP_INFO(this->get_logger(), "📡 订阅话题:");
        RCLCPP_INFO(this->get_logger(), "   - /planner/target_waypoint (目标航点)");
        RCLCPP_INFO(this->get_logger(), "   - /mavros/local_position/pose (当前位姿)");
        RCLCPP_INFO(this->get_logger(), "📤 发布话题:");
        RCLCPP_INFO(this->get_logger(), "   - /mavros/setpoint_position/local (轨迹设定点)");
        RCLCPP_INFO(this->get_logger(), "⚙️  参数:");
        RCLCPP_INFO(this->get_logger(), "   - 最大速度 V_max: %.1f m/s", v_max_);
        RCLCPP_INFO(this->get_logger(), "   - 最大角速度 ω_max: %.1f rad/s", omega_max_);
        RCLCPP_INFO(this->get_logger(), "   - 最小飞行时间 T_min: %.1f s", t_min_);
        RCLCPP_INFO(this->get_logger(), "   - 控制频率：50 Hz");
        RCLCPP_INFO(this->get_logger(), "========================================");
    }

private:
    /**
     * @brief 计算欧氏距离
     */
    double calculate_distance(const Eigen::Vector3d& p1, const Eigen::Vector3d& p2) {
        return (p2 - p1).norm();
    }
    
    /**
     * @brief 计算偏航角差值 (规范化到 [-π, π])
     */
    double calculate_yaw_difference(double yaw_start, double yaw_end) {
        double diff = yaw_end - yaw_start;
        // 规范化到 [-π, π]
        while (diff > M_PI) diff -= 2.0 * M_PI;
        while (diff < -M_PI) diff += 2.0 * M_PI;
        return diff;
    }
    
    /**
     * @brief 计算预估飞行时间 T
     * T = max(D / V_max, |ΔYaw| / ω_max, T_min)
     */
    double calculate_duration(const Eigen::Vector3d& start_pos, const Eigen::Vector3d& end_pos,
                             double yaw_start, double yaw_end) {
        // 计算距离
        double distance = calculate_distance(start_pos, end_pos);
        
        // 计算偏航角差
        double yaw_diff = std::abs(calculate_yaw_difference(yaw_start, yaw_end));
        
        // 计算基于距离的时间
        double t_distance = distance / v_max_;
        
        // 计算基于偏航角的时间
        double t_yaw = yaw_diff / omega_max_;
        
        // 取最大值，并确保不小于最小时间
        double duration = std::max({t_distance, t_yaw, t_min_});
        
        return duration;
    }
    
    /**
     * @brief 五次多项式尺度函数 (Minimum Jerk)
     * S(τ) = 10τ³ - 15τ⁴ + 6τ⁵, 其中 τ = t/T ∈ [0, 1]
     */
    double quintic_scale_function(double tau) {
        // 限制 tau 在 [0, 1] 范围内
        tau = std::max(0.0, std::min(1.0, tau));
        
        double tau2 = tau * tau;
        double tau3 = tau2 * tau;
        double tau4 = tau3 * tau;
        double tau5 = tau4 * tau;
        
        return 10.0 * tau3 - 15.0 * tau4 + 6.0 * tau5;
    }
    
    /**
     * @brief 接收新航点的回调函数
     */
    void waypoint_callback(const geometry_msgs::msg::PoseStamped::SharedPtr msg) {
        RCLCPP_INFO(this->get_logger(), "🎯 收到新目标航点!");
        
        // 1. 将当前真实位姿设为轨迹起点
        start_pose_(0) = current_pose_(0);
        start_pose_(1) = current_pose_(1);
        start_pose_(2) = current_pose_(2);
        start_pose_(3) = current_pose_(3);
        
        // 2. 将 msg 解析为轨迹终点
        end_pose_(0) = msg->pose.position.x;
        end_pose_(1) = msg->pose.position.y;
        end_pose_(2) = msg->pose.position.z;
        
        // 从四元数提取 yaw 角
        tf2::Quaternion q;
        tf2::fromMsg(msg->pose.orientation, q);
        double roll, pitch, yaw;
        tf2::Matrix3x3(q).getRPY(roll, pitch, yaw);
        end_pose_(3) = yaw;
        
        RCLCPP_INFO(this->get_logger(), "   起点位置：[%.2f, %.2f, %.2f]", 
                    start_pose_(0), start_pose_(1), start_pose_(2));
        RCLCPP_INFO(this->get_logger(), "   起点偏航：%.2f rad (%.1f°)", 
                    start_pose_(3), start_pose_(3) * 180.0 / M_PI);
        RCLCPP_INFO(this->get_logger(), "   终点位置：[%.2f, %.2f, %.2f]", 
                    end_pose_(0), end_pose_(1), end_pose_(2));
        RCLCPP_INFO(this->get_logger(), "   终点偏航：%.2f rad (%.1f°)", 
                    end_pose_(3), end_pose_(3) * 180.0 / M_PI);
        
        // 3. 计算飞行时间 T
        Eigen::Vector3d start_pos(start_pose_(0), start_pose_(1), start_pose_(2));
        Eigen::Vector3d end_pos(end_pose_(0), end_pose_(1), end_pose_(2));
        
        trajectory_duration_ = calculate_duration(start_pos, end_pos, 
                                                  start_pose_(3), end_pose_(3));
        
        RCLCPP_INFO(this->get_logger(), "   飞行距离：%.2f m", 
                    calculate_distance(start_pos, end_pos));
        RCLCPP_INFO(this->get_logger(), "   偏航角差：%.2f rad", 
                    calculate_yaw_difference(start_pose_(3), end_pose_(3)));
        RCLCPP_INFO(this->get_logger(), "   预估时间 T: %.2f s", trajectory_duration_);
        
        // 4. 重置轨迹时间 t = 0，并标记 is_executing_ = true
        trajectory_time_ = 0.0;
        is_executing_ = true;
        
        RCLCPP_INFO(this->get_logger(), "✅ 五次多项式轨迹开始执行!");
    }
    
    /**
     * @brief 当前位姿回调函数
     */
    void pose_callback(const geometry_msgs::msg::PoseStamped::SharedPtr msg) {
        current_pose_(0) = msg->pose.position.x;
        current_pose_(1) = msg->pose.position.y;
        current_pose_(2) = msg->pose.position.z;
        
        tf2::Quaternion q;
        tf2::fromMsg(msg->pose.orientation, q);
        double roll, pitch, yaw;
        tf2::Matrix3x3(q).getRPY(roll, pitch, yaw);
        current_pose_(3) = yaw;
        
        has_pose_ = true;
    }
    
    /**
     * @brief 50Hz 控制循环回调函数
     */
    void control_loop() {
        if (!has_pose_) {
            return;
        }

        geometry_msgs::msg::PoseStamped setpoint;
        setpoint.header.stamp = this->now();
        setpoint.header.frame_id = "map";

        if (is_executing_) {
            // 正在执行轨迹
            // 1. 累加时间 dt (0.02s) 到 t
            trajectory_time_ += 0.02; // 50Hz 定时器，每周期 0.02 秒
            
            // 2. 如果 t >= T，设定 is_executing_ = false，输出到达日志
            if (trajectory_time_ >= trajectory_duration_) {
                trajectory_time_ = trajectory_duration_;
                is_executing_ = false;
                
                // 发送最终位置
                setpoint.pose.position.x = end_pose_(0);
                setpoint.pose.position.y = end_pose_(1);
                setpoint.pose.position.z = end_pose_(2);
                
                tf2::Quaternion q;
                q.setRPY(0.0, 0.0, end_pose_(3));
                setpoint.pose.orientation = tf2::toMsg(q);
                
                setpoint_pub_->publish(setpoint);
                
                RCLCPP_INFO(this->get_logger(), "✅ 轨迹执行完成！已到达目标点");
                RCLCPP_INFO(this->get_logger(), "   最终位置：[%.2f, %.2f, %.2f]", 
                            end_pose_(0), end_pose_(1), end_pose_(2));
                return;
            }
            
            // 3. 使用五次多项式公式计算当前时刻的 x, y, z, yaw
            double tau = trajectory_time_ / trajectory_duration_;
            double scale = quintic_scale_function(tau);
            
            // 计算位置
            double pos_x = start_pose_(0) + (end_pose_(0) - start_pose_(0)) * scale;
            double pos_y = start_pose_(1) + (end_pose_(1) - start_pose_(1)) * scale;
            double pos_z = start_pose_(2) + (end_pose_(2) - start_pose_(2)) * scale;
            
            // 计算 yaw (使用规范化后的角度差)
            double yaw_diff = calculate_yaw_difference(start_pose_(3), end_pose_(3));
            double pos_yaw = start_pose_(3) + yaw_diff * scale;
            
            // 4. 将计算结果打包进 setpoint
            setpoint.pose.position.x = pos_x;
            setpoint.pose.position.y = pos_y;
            setpoint.pose.position.z = pos_z;
            
            tf2::Quaternion q;
            q.setRPY(0.0, 0.0, pos_yaw);
            setpoint.pose.orientation = tf2::toMsg(q);
            
            // 发布设定点
            setpoint_pub_->publish(setpoint);
            
            // 定期输出调试信息 (每 10 次发布一次)
            static int counter = 0;
            if (++counter % 25 == 0) { // 每 0.5 秒输出一次
                RCLCPP_DEBUG(this->get_logger(), 
                            "[轨迹跟踪] t=%.2f/%.2f s, pos=[%.3f, %.3f, %.3f], yaw=%.3f",
                            trajectory_time_, trajectory_duration_,
                            pos_x, pos_y, pos_z, pos_yaw);
            }
        } else {
            // 悬停状态 - 保持当前目标位置
            setpoint.pose.position.x = end_pose_(0);
            setpoint.pose.position.y = end_pose_(1);
            setpoint.pose.position.z = end_pose_(2);
            
            tf2::Quaternion q;
            q.setRPY(0.0, 0.0, end_pose_(3));
            setpoint.pose.orientation = tf2::toMsg(q);
            
            setpoint_pub_->publish(setpoint);
        }
    }

    // --- 成员变量声明 ---
    
    // 订阅者
    rclcpp::Subscription<geometry_msgs::msg::PoseStamped>::SharedPtr waypoint_sub_;
    rclcpp::Subscription<geometry_msgs::msg::PoseStamped>::SharedPtr pose_sub_;
    
    // 发布者
    rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr setpoint_pub_;
    
    // 定时器
    rclcpp::TimerBase::SharedPtr timer_;
    
    // 状态标志
    bool is_executing_;   // 是否正在执行轨迹
    bool has_pose_;       // 是否已获取当前位姿
    
    // 轨迹参数
    double trajectory_time_;      // 当前轨迹时间 t
    double trajectory_duration_;  // 总飞行时间 T
    
    // 位姿数据 [x, y, z, yaw]
    Eigen::Vector4d start_pose_;  // 轨迹起点
    Eigen::Vector4d end_pose_;    // 轨迹终点
    Eigen::Vector4d current_pose_; // 当前真实位姿
    
    // 飞行限制参数
    double v_max_;      // 最大速度 (m/s)
    double omega_max_;  // 最大角速度 (rad/s)
    double t_min_;      // 最小飞行时间 (s)
};

} // namespace nbv_planner

int main(int argc, char **argv) {
    rclcpp::init(argc, argv);
    RCLCPP_INFO(rclcpp::get_logger("rclcpp"), "========================================");
    RCLCPP_INFO(rclcpp::get_logger("rclcpp"), "🛰️  NBV Planner - 轨迹服务器启动中...");
    RCLCPP_INFO(rclcpp::get_logger("rclcpp"), "========================================");
    
    rclcpp::spin(std::make_shared<nbv_planner::TrajectoryServerNode>());
    rclcpp::shutdown();
    return 0;
}
