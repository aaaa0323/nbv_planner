#include "rclcpp/rclcpp.hpp"
#include "geometry_msgs/msg/pose_stamped.hpp"
#include "visualization_msgs/msg/marker_array.hpp"
#include "visualization_msgs/msg/marker.hpp"
#include "octomap_msgs/msg/octomap.hpp"
#include "std_srvs/srv/trigger.hpp"
#include <cmath>
#include <octomap_msgs/conversions.h>
#include <octomap/octomap.h>
#include <tf2/LinearMath/Quaternion.h>
#include <tf2/LinearMath/Transform.h>
#include <tf2/LinearMath/Vector3.h>
#include "nbv_planner/octomap_manager.h"
#include "nbv_planner/nbv_planner_core.h"
#include "nbv_planner/fov_simulator.h"
#include "nbv_planner/energy_model.h"
#include "nbv_planner/cost_function.h"
#include "nbv_planner/pso_optimizer.h"

class NbvPlannerNode : public rclcpp::Node
{
public:
    NbvPlannerNode() : Node("nbv_planner")
    {
        RCLCPP_INFO(this->get_logger(), "🧠 NBV 决策大脑已启动 (ROS 2 Jazzy)！");

        // 从参数服务器获取相机参数
        double fov_horizontal = this->declare_parameter<double>("camera.fov_horizontal", 60.0);
        double fov_vertical = this->declare_parameter<double>("camera.fov_vertical", 45.0);
        double camera_max_range = this->declare_parameter<double>("camera.max_range", 5.0);
        int ray_density = this->declare_parameter<int>("camera.ray_density", 2);

        double hover_power = this->declare_parameter<double>("energy.hover_power", 500.0);
        double cruise_speed = this->declare_parameter<double>("energy.cruise_speed", 5.0);
        double cruise_power_per_speed = this->declare_parameter<double>("energy.cruise_power_per_speed", 100.0);
        double battery_capacity = this->declare_parameter<double>("energy.battery_capacity", 15000.0);

        // 运动约束参数
        double max_speed = this->declare_parameter<double>("motion.max_speed", 5.0);
        double max_acceleration = this->declare_parameter<double>("motion.max_acceleration", 3.0);
        double min_safe_distance = this->declare_parameter<double>("motion.min_safe_distance", 2.0);

        // 植物中心位置 (可配置)
        plant_center_ = Eigen::Vector3f(
            this->declare_parameter<double>("plant.center_x", 0.0f),
            this->declare_parameter<double>("plant.center_y", 0.0f),
            this->declare_parameter<double>("plant.center_z", 0.3f)
        );

        // 初始化地图管理器
        map_manager_ = std::make_shared<nbv_planner::OctoMapManager>(0.1f, static_cast<float>(camera_max_range));

        // 初始化 FOV 模拟器
        fov_sim_ = std::make_shared<nbv_planner::FOVSimulator>(
            static_cast<float>(fov_horizontal),
            static_cast<float>(fov_vertical),
            static_cast<float>(camera_max_range),
            ray_density
        );

        // 初始化能耗模型
        energy_model_ = std::make_shared<nbv_planner::EnergyModel>(
            static_cast<float>(hover_power),
            static_cast<float>(cruise_speed),
            static_cast<float>(cruise_power_per_speed),
            static_cast<float>(battery_capacity),
            static_cast<float>(max_speed)
        );

        // 初始化代价函数
        cost_function_ = std::make_shared<nbv_planner::CostFunction>(
            0.7f,
            0.3f,
            0.0f,
            true
        );

        // 初始化 NBV 规划器
        nbv_planner_ = std::make_shared<nbv_planner::NBVPlanner>(
            map_manager_,
            fov_sim_,
            energy_model_,
            cost_function_,
            100,
            2.0f
        );

        // 初始化 PSO 优化器
        nbv_planner::PSOParams pso_params;
        pso_params.num_particles = this->declare_parameter<int>("pso_optimizer.num_particles", 30);
        pso_params.max_iterations = this->declare_parameter<int>("pso_optimizer.max_iterations", 40);
        pso_params.inertia_weight = this->declare_parameter<double>("pso_optimizer.inertia_weight", 0.729);
        pso_params.cognitive_coefficient = this->declare_parameter<double>("pso_optimizer.cognitive_coefficient", 1.494);
        pso_params.social_coefficient = this->declare_parameter<double>("pso_optimizer.social_coefficient", 1.494);
        pso_params.max_velocity = this->declare_parameter<double>("pso_optimizer.max_velocity", 2.0);

        pso_optimizer_ = std::make_shared<nbv_planner::PSOOptimizer>(
            map_manager_,
            fov_sim_,
            energy_model_,
            cost_function_,
            pso_params,
            plant_center_
        );

        // 发布目标点
        goal_pub_ = this->create_publisher<geometry_msgs::msg::PoseStamped>("/planner/target_waypoint", 10);

        // 发布可视化 Marker
        marker_pub_ = this->create_publisher<visualization_msgs::msg::MarkerArray>("/planner/visualization_markers", 10);

        // 定时器频率 10Hz
        timer_ = this->create_wall_timer(
            std::chrono::milliseconds(100),
            std::bind(&NbvPlannerNode::state_machine_tick, this));

        // 订阅地图
        map_sub_ = this->create_subscription<octomap_msgs::msg::Octomap>(
            "/octomap_full", 10,
            std::bind(&NbvPlannerNode::map_callback, this, std::placeholders::_1));

        // 订阅位姿
        pose_sub_ = this->create_subscription<geometry_msgs::msg::PoseStamped>(
            "/mavros/local_position/pose", 10,
            std::bind(&NbvPlannerNode::pose_callback, this, std::placeholders::_1));

        // 获取优化模式选择
        use_pso_ = this->declare_parameter<bool>("optimization.use_pso", true);

        // ==================== 实验策略参数 ====================

        // 策略 A: 水平环绕
        strategy_a_altitude_ = this->declare_parameter<double>("strategy_a.altitude", 10.0);
        strategy_a_radius_ = this->declare_parameter<double>("strategy_a.radius", 3.0);
        strategy_a_num_waypoints_ = this->declare_parameter<int>("strategy_a.num_waypoints", 12);

        // 策略 B: 变半径螺旋
        strategy_b_altitude_min_ = this->declare_parameter<double>("strategy_b.altitude_min", 5.0);
        strategy_b_altitude_max_ = this->declare_parameter<double>("strategy_b.altitude_max", 12.0);
        strategy_b_radius_min_ = this->declare_parameter<double>("strategy_b.radius_min", 2.0);
        strategy_b_radius_max_ = this->declare_parameter<double>("strategy_b.radius_max", 4.0);
        strategy_b_num_waypoints_ = this->declare_parameter<int>("strategy_b.num_waypoints", 20);

        // 通用参数
        hover_duration_ = this->declare_parameter<double>("hover_duration", 1.5);
        arrival_threshold_ = this->declare_parameter<double>("arrival_threshold", 0.3);

        // ==================== ROS 2 服务端接口 ====================

        // 策略 A: 水平环绕
        srv_strategy_a_ = this->create_service<std_srvs::srv::Trigger>(
            "/experiment/strategy_a",
            std::bind(&NbvPlannerNode::handle_strategy_a, this,
                     std::placeholders::_1, std::placeholders::_2));

        // 策略 B: 变半径螺旋
        srv_strategy_b_ = this->create_service<std_srvs::srv::Trigger>(
            "/experiment/strategy_b",
            std::bind(&NbvPlannerNode::handle_strategy_b, this,
                     std::placeholders::_1, std::placeholders::_2));

        // 策略 C: NBV 信息增益驱动
        srv_strategy_c_ = this->create_service<std_srvs::srv::Trigger>(
            "/experiment/strategy_c",
            std::bind(&NbvPlannerNode::handle_strategy_c, this,
                     std::placeholders::_1, std::placeholders::_2));

        // 停止实验
        srv_stop_ = this->create_service<std_srvs::srv::Trigger>(
            "/experiment/stop",
            std::bind(&NbvPlannerNode::handle_stop, this,
                     std::placeholders::_1, std::placeholders::_2));

        // 启动实验服务（通用）
        srv_start_ = this->create_service<std_srvs::srv::Trigger>(
            "/experiment/start",
            std::bind(&NbvPlannerNode::handle_start, this,
                     std::placeholders::_1, std::placeholders::_2));

        RCLCPP_INFO(this->get_logger(), "📡 监听：地图 (/octomap_full) 和 位姿 (/mavros/local_position/pose)");
        RCLCPP_INFO(this->get_logger(), "🌱 植物中心：[%.2f, %.2f, %.2f]",
                    plant_center_.x(), plant_center_.y(), plant_center_.z());
        RCLCPP_INFO(this->get_logger(), "📷 相机 FOV: %.1f° x %.1f°, 最大射程：%.1fm",
                    fov_horizontal, fov_vertical, camera_max_range);
        RCLCPP_INFO(this->get_logger(), "⚡ 运动约束：max_speed=%.1fm/s, max_accel=%.1fm/s², min_safe_dist=%.1fm",
                    max_speed, max_acceleration, min_safe_distance);
        RCLCPP_INFO(this->get_logger(), "🔧 优化模式：%s", use_pso_ ? "PSO" : "网格采样");
        RCLCPP_INFO(this->get_logger(), "=");
        RCLCPP_INFO(this->get_logger(), "🧪 可用服务:");
        RCLCPP_INFO(this->get_logger(), "   - /experiment/start (通用启动)");
        RCLCPP_INFO(this->get_logger(), "   - /experiment/strategy_a (水平环绕)");
        RCLCPP_INFO(this->get_logger(), "   - /experiment/strategy_b (变半径螺旋)");
        RCLCPP_INFO(this->get_logger(), "   - /experiment/strategy_c (NBV 规划)");
        RCLCPP_INFO(this->get_logger(), "   - /experiment/stop (停止执行)");
        RCLCPP_INFO(this->get_logger(), "=");
    }

private:
    // ==================== 状态机核心 ====================

    void state_machine_tick()
    {
        if (!has_map_) return;

        switch (current_state_)
        {
            case State::INIT:
                RCLCPP_INFO(this->get_logger(), "⚙️ 状态：初始化完成 -> 进入待机");
                current_state_ = State::IDLE;
                break;

            case State::IDLE:
                break;

            case State::HORIZONTAL_ORBIT:
                execute_horizontal_orbit();
                break;

            case State::VARIABLE_RADIUS_SPIRAL:
                execute_spiral();
                break;

            case State::INFORMATION_GAIN:
                execute_nbv_planning();
                break;

            case State::EMERGENCY_STOP:
                handle_emergency_stop();
                break;
        }
    }

    // ==================== 水平环绕策略 ====================

    void generate_horizontal_orbit_waypoints()
    {
        orbit_waypoints_.clear();
        float angle_step = 2.0f * M_PI / strategy_a_num_waypoints_;

        for (int i = 0; i < strategy_a_num_waypoints_; ++i)
        {
            float angle = i * angle_step;
            float x = plant_center_.x() + strategy_a_radius_ * std::cos(angle);
            float y = plant_center_.y() + strategy_a_radius_ * std::sin(angle);
            float z = strategy_a_altitude_;

            Eigen::Vector3f pos(x, y, z);
            orbit_waypoints_.push_back(pos);
        }

        current_waypoint_index_ = 0;
        RCLCPP_INFO(this->get_logger(), "🔄 生成水平环绕航点: %zu 个, 半径=%.1fm, 高度=%.1fm",
                    orbit_waypoints_.size(), strategy_a_radius_, strategy_a_altitude_);
    }

    void execute_horizontal_orbit()
    {
        if (orbit_waypoints_.empty())
        {
            generate_horizontal_orbit_waypoints();
            if (orbit_waypoints_.empty()) return;
        }

        if (current_waypoint_index_ >= orbit_waypoints_.size())
        {
            RCLCPP_INFO(this->get_logger(), "✅ 水平环绕完成!");
            current_state_ = State::IDLE;
            return;
        }

        switch (orbit_sub_state_)
        {
            case OrbitSubState::MOVING:
            {
                const auto& target = orbit_waypoints_[current_waypoint_index_];
                double dx = current_x_ - target.x();
                double dy = current_y_ - target.y();
                double dz = current_z_ - target.z();
                double distance = std::sqrt(dx * dx + dy * dy + dz * dz);

                if (distance < arrival_threshold_)
                {
                    RCLCPP_INFO(this->get_logger(), "🛑 到达航点 %d/%zu", current_waypoint_index_ + 1, orbit_waypoints_.size());
                    hover_start_time_ = this->now();
                    orbit_sub_state_ = OrbitSubState::HOVERING;
                }
                else if (!target_set_ || target_changed_)
                {
                    publish_waypoint(target);
                    target_changed_ = false;
                }
                break;
            }

            case OrbitSubState::HOVERING:
            {
                double hover_duration = (this->now() - hover_start_time_).seconds();

                if (hover_duration >= hover_duration_)
                {
                    RCLCPP_INFO(this->get_logger(), "📸 悬停完成, 准备下一航点");
                    current_waypoint_index_++;
                    orbit_sub_state_ = OrbitSubState::MOVING;
                    target_changed_ = true;
                }
                break;
            }
        }
    }

    // ==================== 变半径螺旋策略 ====================

    void generate_spiral_waypoints()
    {
        spiral_waypoints_.clear();

        for (int i = 0; i < strategy_b_num_waypoints_; ++i)
        {
            float progress = static_cast<float>(i) / static_cast<float>(strategy_b_num_waypoints_ - 1);
            float angle = progress * 4.0f * M_PI;  // 螺旋 2 圈

            float altitude = strategy_b_altitude_min_ + progress * (strategy_b_altitude_max_ - strategy_b_altitude_min_);
            float radius = strategy_b_radius_min_ + progress * (strategy_b_radius_max_ - strategy_b_radius_min_);

            float x = plant_center_.x() + radius * std::cos(angle);
            float y = plant_center_.y() + radius * std::sin(angle);
            float z = altitude;

            Eigen::Vector3f pos(x, y, z);
            spiral_waypoints_.push_back(pos);
        }

        current_waypoint_index_ = 0;
        RCLCPP_INFO(this->get_logger(), "🔄 生成螺旋航点: %zu 个, 半径范围=[%.1f, %.1f]m, 高度范围=[%.1f, %.1f]m",
                    spiral_waypoints_.size(), strategy_b_radius_min_, strategy_b_radius_max_,
                    strategy_b_altitude_min_, strategy_b_altitude_max_);
    }

    void execute_spiral()
    {
        if (spiral_waypoints_.empty())
        {
            generate_spiral_waypoints();
            if (spiral_waypoints_.empty()) return;
        }

        if (current_waypoint_index_ >= spiral_waypoints_.size())
        {
            RCLCPP_INFO(this->get_logger(), "✅ 螺旋航线完成!");
            current_state_ = State::IDLE;
            return;
        }

        switch (orbit_sub_state_)
        {
            case OrbitSubState::MOVING:
            {
                const auto& target = spiral_waypoints_[current_waypoint_index_];
                double dx = current_x_ - target.x();
                double dy = current_y_ - target.y();
                double dz = current_z_ - target.z();
                double distance = std::sqrt(dx * dx + dy * dy + dz * dz);

                if (distance < arrival_threshold_)
                {
                    RCLCPP_INFO(this->get_logger(), "🛑 到达螺旋航点 %d/%zu", current_waypoint_index_ + 1, spiral_waypoints_.size());
                    hover_start_time_ = this->now();
                    orbit_sub_state_ = OrbitSubState::HOVERING;
                }
                else if (!target_set_ || target_changed_)
                {
                    publish_waypoint(target);
                    target_changed_ = false;
                }
                break;
            }

            case OrbitSubState::HOVERING:
            {
                double hover_duration = (this->now() - hover_start_time_).seconds();

                if (hover_duration >= hover_duration_)
                {
                    RCLCPP_INFO(this->get_logger(), "📸 悬停完成, 准备下一螺旋航点");
                    current_waypoint_index_++;
                    orbit_sub_state_ = OrbitSubState::MOVING;
                    target_changed_ = true;
                }
                break;
            }
        }
    }

    // ==================== NBV 信息增益驱动策略 ====================

    void execute_nbv_planning()
    {
        switch (nbv_sub_state_)
        {
            case NBVSubState::PLANNING:
            {
                RCLCPP_INFO(this->get_logger(), "🤔 正在计算下一个最佳视点...");

                float search_radius = 5.0f;
                float min_height = 5.0f;
                float max_height = 12.0f;

                Eigen::Vector3f min_corner(
                    plant_center_.x() - search_radius,
                    plant_center_.y() - search_radius,
                    min_height
                );
                Eigen::Vector3f max_corner(
                    plant_center_.x() + search_radius,
                    plant_center_.y() + search_radius,
                    max_height
                );

                std::pair<Eigen::Vector3f, Eigen::Vector3f> region_bounds(min_corner, max_corner);
                std::shared_ptr<nbv_planner::Viewpoint> next_vp;

                if (use_pso_)
                {
                    RCLCPP_INFO(this->get_logger(), "🐦 使用 PSO 优化器搜索最优视点...");

                    Eigen::Vector3f current_pos(current_x_, current_y_, current_z_);
                    auto optimized_vp = pso_optimizer_->optimize(
                        current_pos,
                        2.0f,
                        search_radius,
                        min_height,
                        max_height
                    );

                    next_vp = std::make_shared<nbv_planner::Viewpoint>(optimized_vp);
                }
                else
                {
                    RCLCPP_INFO(this->get_logger(), "📊 使用网格采样搜索最优视点...");

                    auto candidates = nbv_planner_->generate_candidate_viewpoints(
                        region_bounds,
                        {min_height, max_height},
                        plant_center_);

                    if (candidates.empty())
                    {
                        RCLCPP_WARN(this->get_logger(), "⚠️ 未生成候选视点!");
                        stop_experiment();
                        return;
                    }

                    RCLCPP_INFO(this->get_logger(), "📊 生成 %zu 个候选视点", candidates.size());

                    Eigen::Vector3f current_pos(current_x_, current_y_, current_z_);
                    next_vp = nbv_planner_->select_next_best_view(current_pos, candidates, 50);
                }

                if (!next_vp)
                {
                    RCLCPP_WARN(this->get_logger(), "⚠️ 未找到有效视点!");
                    stop_experiment();
                    return;
                }

                publish_waypoint(next_vp->position);
                target_x_ = next_vp->position.x();
                target_y_ = next_vp->position.y();
                target_z_ = next_vp->position.z();
                target_set_ = true;
                nbv_sub_state_ = NBVSubState::MOVING;

                RCLCPP_INFO(this->get_logger(), "✅ 发布 NBV 目标点：[X:%.2f, Y:%.2f, Z:%.2f]",
                            next_vp->position.x(), next_vp->position.y(), next_vp->position.z());
                RCLCPP_INFO(this->get_logger(), "   信息增益：%.2f, 能耗成本：%.2f Wh",
                            next_vp->information_gain, next_vp->energy_cost);

                publish_visualization_markers(
                    Eigen::Vector3f(current_x_, current_y_, current_z_),
                    next_vp->position,
                    next_vp->yaw,
                    next_vp->pitch
                );

                nbv_waypoint_count_++;
                break;
            }

            case NBVSubState::MOVING:
            {
                if (target_set_)
                {
                    double dx = current_x_ - target_x_;
                    double dy = current_y_ - target_y_;
                    double dz = current_z_ - target_z_;
                    double distance = std::sqrt(dx * dx + dy * dy + dz * dz);

                    if (distance < arrival_threshold_)
                    {
                        RCLCPP_INFO(this->get_logger(), "🛑 抵达 NBV 目标 (误差：%.2fm)，开始悬停...", distance);
                        hover_start_time_ = this->now();
                        nbv_sub_state_ = NBVSubState::HOVERING;
                    }
                }
                break;
            }

            case NBVSubState::HOVERING:
            {
                double hover_duration = (this->now() - hover_start_time_).seconds();

                if (hover_duration >= hover_duration_)
                {
                    RCLCPP_INFO(this->get_logger(), "📸 悬停完成！已规划 %d 个视点", nbv_waypoint_count_);

                    if (nbv_waypoint_count_ >= max_nbv_waypoints_)
                    {
                        RCLCPP_INFO(this->get_logger(), "✅ NBV 规划达到最大视点数，停止实验");
                        stop_experiment();
                    }
                    else
                    {
                        nbv_sub_state_ = NBVSubState::PLANNING;
                    }
                }
                break;
            }
        }
    }

    // ==================== 紧急停止处理 ====================

    void handle_emergency_stop()
    {
        RCLCPP_WARN(this->get_logger(), "🚨 紧急停止!");
        target_set_ = false;
        orbit_waypoints_.clear();
        spiral_waypoints_.clear();
        current_waypoint_index_ = 0;
        nbv_waypoint_count_ = 0;

        auto emergency_msg = geometry_msgs::msg::PoseStamped();
        emergency_msg.header.stamp = this->now();
        emergency_msg.header.frame_id = "map";
        emergency_msg.pose.position.x = current_x_;
        emergency_msg.pose.position.y = current_y_;
        emergency_msg.pose.position.z = current_z_;
        emergency_msg.pose.orientation.w = 1.0;

        goal_pub_->publish(emergency_msg);
    }

    // ==================== 辅助函数 ====================

    void publish_waypoint(const Eigen::Vector3f& position)
    {
        auto target_msg = geometry_msgs::msg::PoseStamped();
        target_msg.header.stamp = this->now();
        target_msg.header.frame_id = "map";

        target_msg.pose.position.x = position.x();
        target_msg.pose.position.y = position.y();
        target_msg.pose.position.z = position.z();

        float dx = plant_center_.x() - position.x();
        float dy = plant_center_.y() - position.y();
        float dz = plant_center_.z() - position.z();

        float yaw = std::atan2(dy, dx);
        float pitch = -std::atan2(std::abs(dz), std::sqrt(dx * dx + dy * dy));

        tf2::Quaternion q;
        q.setRPY(0.0, pitch, yaw);
        target_msg.pose.orientation.x = q.x();
        target_msg.pose.orientation.y = q.y();
        target_msg.pose.orientation.z = q.z();
        target_msg.pose.orientation.w = q.w();

        goal_pub_->publish(target_msg);
        target_set_ = true;
    }

    void publish_visualization_markers(
        const Eigen::Vector3f& current_pos,
        const Eigen::Vector3f& target_pos,
        float yaw,
        float pitch)
    {
        auto marker_array = visualization_msgs::msg::MarkerArray();

        auto plant_marker = visualization_msgs::msg::Marker();
        plant_marker.header.stamp = this->now();
        plant_marker.header.frame_id = "map";
        plant_marker.ns = "plant_center";
        plant_marker.id = 0;
        plant_marker.type = visualization_msgs::msg::Marker::SPHERE;
        plant_marker.action = visualization_msgs::msg::Marker::ADD;
        plant_marker.pose.position.x = plant_center_.x();
        plant_marker.pose.position.y = plant_center_.y();
        plant_marker.pose.position.z = plant_center_.z();
        plant_marker.pose.orientation.w = 1.0;
        plant_marker.scale.x = 0.5;
        plant_marker.scale.y = 0.5;
        plant_marker.scale.z = 0.5;
        plant_marker.color.a = 1.0;
        plant_marker.color.r = 0.0;
        plant_marker.color.g = 1.0;
        plant_marker.color.b = 0.0;
        plant_marker.lifetime = rclcpp::Duration::from_seconds(0.0);
        marker_array.markers.push_back(plant_marker);

        auto arrow_marker = visualization_msgs::msg::Marker();
        arrow_marker.header.stamp = this->now();
        arrow_marker.header.frame_id = "map";
        arrow_marker.ns = "flight_path";
        arrow_marker.id = 1;
        arrow_marker.type = visualization_msgs::msg::Marker::ARROW;
        arrow_marker.action = visualization_msgs::msg::Marker::ADD;
        arrow_marker.pose.orientation.w = 1.0;
        arrow_marker.scale.x = 0.1;
        arrow_marker.scale.y = 0.3;
        arrow_marker.scale.z = 0.3;
        arrow_marker.color.a = 1.0;
        arrow_marker.color.r = 1.0;
        arrow_marker.color.g = 0.0;
        arrow_marker.color.b = 0.0;
        arrow_marker.lifetime = rclcpp::Duration::from_seconds(0.0);

        arrow_marker.points.resize(2);
        arrow_marker.points[0].x = current_pos.x();
        arrow_marker.points[0].y = current_pos.y();
        arrow_marker.points[0].z = current_pos.z();
        arrow_marker.points[1].x = target_pos.x();
        arrow_marker.points[1].y = target_pos.y();
        arrow_marker.points[1].z = target_pos.z();
        marker_array.markers.push_back(arrow_marker);

        marker_pub_->publish(marker_array);
    }

    void stop_experiment()
    {
        RCLCPP_INFO(this->get_logger(), "⏹️ 实验停止，恢复待机状态");
        current_state_ = State::IDLE;
        target_set_ = false;
        orbit_waypoints_.clear();
        spiral_waypoints_.clear();
        current_waypoint_index_ = 0;
        nbv_waypoint_count_ = 0;
        orbit_sub_state_ = OrbitSubState::MOVING;
        nbv_sub_state_ = NBVSubState::PLANNING;
    }

    // ==================== 服务回调函数 ====================

    void handle_start(const std::shared_ptr<std_srvs::srv::Trigger::Request> request,
                      std::shared_ptr<std_srvs::srv::Trigger::Response> response)
    {
        (void)request;
        RCLCPP_INFO(this->get_logger(), "📡 收到 /experiment/start 请求");
        response->success = true;
        response->message = "节点已准备好接收策略请求";
    }

    void handle_strategy_a(const std::shared_ptr<std_srvs::srv::Trigger::Request> request,
                          std::shared_ptr<std_srvs::srv::Trigger::Response> response)
    {
        (void)request;

        if (current_state_ == State::EMERGENCY_STOP)
        {
            response->success = false;
            response->message = "紧急停止状态中，请先解除紧急状态";
            return;
        }

        RCLCPP_INFO(this->get_logger(), "🔄 启动策略 A: 水平环绕");
        current_state_ = State::HORIZONTAL_ORBIT;
        orbit_sub_state_ = OrbitSubState::MOVING;
        target_changed_ = true;

        response->success = true;
        response->message = "策略 A 已启动，共 " + std::to_string(strategy_a_num_waypoints_) + " 个航点";
    }

    void handle_strategy_b(const std::shared_ptr<std_srvs::srv::Trigger::Request> request,
                          std::shared_ptr<std_srvs::srv::Trigger::Response> response)
    {
        (void)request;

        if (current_state_ == State::EMERGENCY_STOP)
        {
            response->success = false;
            response->message = "紧急停止状态中，请先解除紧急状态";
            return;
        }

        RCLCPP_INFO(this->get_logger(), "🔄 启动策略 B: 变半径螺旋");
        current_state_ = State::VARIABLE_RADIUS_SPIRAL;
        orbit_sub_state_ = OrbitSubState::MOVING;
        target_changed_ = true;

        response->success = true;
        response->message = "策略 B 已启动，共 " + std::to_string(strategy_b_num_waypoints_) + " 个航点";
    }

    void handle_strategy_c(const std::shared_ptr<std_srvs::srv::Trigger::Request> request,
                          std::shared_ptr<std_srvs::srv::Trigger::Response> response)
    {
        (void)request;

        if (current_state_ == State::EMERGENCY_STOP)
        {
            response->success = false;
            response->message = "紧急停止状态中，请先解除紧急状态";
            return;
        }

        RCLCPP_INFO(this->get_logger(), "🔄 启动策略 C: NBV 信息增益驱动");
        current_state_ = State::INFORMATION_GAIN;
        nbv_sub_state_ = NBVSubState::PLANNING;
        nbv_waypoint_count_ = 0;

        response->success = true;
        response->message = "策略 C 已启动 (NBV 自主规划)";
    }

    void handle_stop(const std::shared_ptr<std_srvs::srv::Trigger::Request> request,
                     std::shared_ptr<std_srvs::srv::Trigger::Response> response)
    {
        (void)request;
        RCLCPP_INFO(this->get_logger(), "⏹️ 收到停止请求");

        if (current_state_ == State::EMERGENCY_STOP)
        {
            current_state_ = State::IDLE;
            response->success = true;
            response->message = "已解除紧急停止，恢复待机状态";
        }
        else
        {
            stop_experiment();
            response->success = true;
            response->message = "实验已停止";
        }
    }

    // ==================== 回调函数 ====================

    void map_callback(const octomap_msgs::msg::Octomap::SharedPtr msg)
    {
        octomap::AbstractOcTree* tree = octomap_msgs::msgToMap(*msg);
        octomap::OcTree* octree = dynamic_cast<octomap::OcTree*>(tree);

        if (octree)
        {
            auto tree_ptr = std::shared_ptr<octomap::OcTree>(octree);
            map_manager_->updateMap(tree_ptr);
            has_map_ = true;
        }
        else
        {
            if (tree) delete tree;
        }
    }

    void pose_callback(const geometry_msgs::msg::PoseStamped::SharedPtr msg)
    {
        current_x_ = msg->pose.position.x;
        current_y_ = msg->pose.position.y;
        current_z_ = msg->pose.position.z;
    }

    // ==================== 成员变量 ====================

    rclcpp::Subscription<octomap_msgs::msg::Octomap>::SharedPtr map_sub_;
    rclcpp::Subscription<geometry_msgs::msg::PoseStamped>::SharedPtr pose_sub_;
    rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr goal_pub_;
    rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr marker_pub_;
    rclcpp::TimerBase::SharedPtr timer_;

    rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr srv_start_;
    rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr srv_strategy_a_;
    rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr srv_strategy_b_;
    rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr srv_strategy_c_;
    rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr srv_stop_;

    bool has_map_ = false;
    bool target_set_ = false;
    bool target_changed_ = false;
    bool use_pso_ = true;

    std::shared_ptr<nbv_planner::OctoMapManager> map_manager_;
    std::shared_ptr<nbv_planner::FOVSimulator> fov_sim_;
    std::shared_ptr<nbv_planner::EnergyModel> energy_model_;
    std::shared_ptr<nbv_planner::CostFunction> cost_function_;
    std::shared_ptr<nbv_planner::NBVPlanner> nbv_planner_;
    std::shared_ptr<nbv_planner::PSOOptimizer> pso_optimizer_;

    Eigen::Vector3f plant_center_ = Eigen::Vector3f::Zero();

    double current_x_ = 0.0;
    double current_y_ = 0.0;
    double current_z_ = 0.0;

    // 策略参数
    double strategy_a_altitude_ = 10.0;
    double strategy_a_radius_ = 3.0;
    int strategy_a_num_waypoints_ = 12;

    double strategy_b_altitude_min_ = 5.0;
    double strategy_b_altitude_max_ = 12.0;
    double strategy_b_radius_min_ = 2.0;
    double strategy_b_radius_max_ = 4.0;
    int strategy_b_num_waypoints_ = 20;

    double hover_duration_ = 1.5;
    double arrival_threshold_ = 0.3;
    int max_nbv_waypoints_ = 20;

    // 航线数据
    std::vector<Eigen::Vector3f> orbit_waypoints_;
    std::vector<Eigen::Vector3f> spiral_waypoints_;
    size_t current_waypoint_index_ = 0;
    int nbv_waypoint_count_ = 0;

    // 目标位置
    double target_x_ = 0.0;
    double target_y_ = 0.0;
    double target_z_ = 0.0;

    rclcpp::Time hover_start_time_;

    // 状态机
    enum class State {
        INIT,
        IDLE,
        HORIZONTAL_ORBIT,
        VARIABLE_RADIUS_SPIRAL,
        INFORMATION_GAIN,
        EMERGENCY_STOP
    };
    State current_state_ = State::INIT;

    enum class OrbitSubState { MOVING, HOVERING };
    OrbitSubState orbit_sub_state_ = OrbitSubState::MOVING;

    enum class NBVSubState { PLANNING, MOVING, HOVERING };
    NBVSubState nbv_sub_state_ = NBVSubState::PLANNING;
};

int main(int argc, char **argv)
{
    rclcpp::init(argc, argv);
    auto node = std::make_shared<NbvPlannerNode>();
    rclcpp::spin(node);
    rclcpp::shutdown();
    return 0;
}
