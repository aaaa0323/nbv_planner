#include "nbv_planner/nbv_planner_core.h"
#include "nbv_planner/octomap_manager.h"
#include "nbv_planner/information_gain_calculator.h"
#include <algorithm>
#include <random>
#include <iomanip>
#include <iostream>
#include <cmath>

namespace nbv_planner {

NBVPlanner::NBVPlanner(std::shared_ptr<OctoMapManager> octomap,
                      std::shared_ptr<FOVSimulator> fov_sim,
                      std::shared_ptr<EnergyModel> energy_model,
                      std::shared_ptr<CostFunction> cost_function,
                      int max_iterations,
                      float viewpoint_grid_size)
    : octomap_(octomap),
      fov_sim_(fov_sim),
      energy_model_(energy_model),
      cost_function_(cost_function),
      info_calc_(std::make_shared<InformationGainCalculator>()),
      max_iterations_(max_iterations),
      viewpoint_grid_size_(viewpoint_grid_size),
      target_coverage_(0.8f) {}

// ============================================================================
// 圆柱坐标系网格采样算法
// ============================================================================
// 在围绕植物的圆柱空间内，以规则的网格方式生成候选视点
// 每个视点都精确对准植物中心，确保观测质量
// ============================================================================
std::vector<Viewpoint> NBVPlanner::generate_candidate_viewpoints(
    const std::pair<Eigen::Vector3f, Eigen::Vector3f>& region_bounds,
    const std::pair<float, float>& altitude_range,
    const Eigen::Vector3f& plant_center,
    const std::pair<float, float>& radius_range,
    float angle_step,
    float height_step,
    float radius_step) {
    
    std::vector<Viewpoint> candidates;
    
    // 参数有效性检查
    if (radius_range.first < 0.5f || radius_range.second <= radius_range.first) {
        std::cerr << "[NBVPlanner] Warning: Invalid radius range!" << std::endl;
        return candidates;
    }
    if (altitude_range.first >= altitude_range.second) {
        std::cerr << "[NBVPlanner] Warning: Invalid altitude range!" << std::endl;
        return candidates;
    }
    if (angle_step <= 0.0f || angle_step > 90.0f) {
        std::cerr << "[NBVPlanner] Warning: Invalid angle step!" << std::endl;
        return candidates;
    }
    
    // 将角度步长转换为弧度
    float angle_step_rad = angle_step * M_PI / 180.0f;
    
    // 计算角度采样数量（360 度 / 角度步长）
    int num_angles = static_cast<int>(2.0f * M_PI / angle_step_rad);
    if (num_angles < 1) num_angles = 1;
    
    // 计算半径采样数量
    int num_radii = static_cast<int>((radius_range.second - radius_range.first) / radius_step) + 1;
    if (num_radii < 1) num_radii = 1;
    
    // 计算高度采样数量
    int num_heights = static_cast<int>((altitude_range.second - altitude_range.first) / height_step) + 1;
    if (num_heights < 1) num_heights = 1;
    
    std::cout << "[NBVPlanner] Generating candidate viewpoints with cylindrical grid sampling:" << std::endl;
    std::cout << "  - Angles: " << num_angles << " (step: " << angle_step << "°)" << std::endl;
    std::cout << "  - Radii: " << num_radii << " (range: " << radius_range.first 
              << "m ~ " << radius_range.second << "m, step: " << radius_step << "m)" << std::endl;
    std::cout << "  - Heights: " << num_heights << " (range: " << altitude_range.first 
              << "m ~ " << altitude_range.second << "m, step: " << height_step << "m)" << std::endl;
    
    // 三重循环：角度 × 半径 × 高度
    for (int i = 0; i < num_angles; ++i) {
        // 计算当前角度（均匀分布在 0 ~ 2π 范围内）
        float theta = static_cast<float>(i) * 2.0f * M_PI / num_angles;
        
        for (int j = 0; j < num_radii; ++j) {
            // 计算当前半径（线性插值）
            float r = radius_range.first + static_cast<float>(j) * radius_step;
            if (r > radius_range.second) r = radius_range.second;
            
            for (int k = 0; k < num_heights; ++k) {
                // 计算当前高度（线性插值）
                float z = altitude_range.first + static_cast<float>(k) * height_step;
                if (z > altitude_range.second) z = altitude_range.second;
                
                // 计算视点位置（圆柱坐标转笛卡尔坐标）
                float x = plant_center.x() + r * std::cos(theta);
                float y = plant_center.y() + r * std::sin(theta);
                Eigen::Vector3f pos(x, y, z);
                
                // ========== 关键：强制计算朝向，使相机主光轴对准植物中心 ==========
                
                // 计算从视点到植物中心的水平向量
                float dx = plant_center.x() - x;
                float dy = plant_center.y() - y;
                float dz = plant_center.z() - z;
                float horizontal_dist = std::sqrt(dx * dx + dy * dy);
                
                // 偏航角 (Yaw)：绕 Z 轴旋转，使相机水平方向对准植物中心
                float yaw = std::atan2(dy, dx);
                
                // 俯仰角 (Pitch)：绕 Y 轴旋转，使相机垂直方向对准植物中心
                // 负值表示向下倾斜（相机朝下看植物）
                float pitch = -std::atan2(std::abs(dz), horizontal_dist);
                
                // 创建视点并设置朝向
                Viewpoint vp(pos, yaw, pitch);
                
                // 计算从当前位置到该视点的距离（用于后续代价计算）
                vp.energy_cost = 0.0f;
                vp.information_gain = 0.0f;
                vp.combined_cost = 0.0f;
                
                candidates.push_back(vp);
            }
        }
    }
    
    std::cout << "[NBVPlanner] Generated " << candidates.size() << " candidate viewpoints." << std::endl;
    
    return candidates;
}

// ============================================================================
// 贪心选择下一个最优观测点
// ============================================================================
// 对候选视点进行评估，选择综合效用最高的视点
// 评估指标：信息增益 - 飞行代价（加权）
// 注意：此函数仅进行评估，不会修改 OctoMap！
// ============================================================================
std::shared_ptr<Viewpoint> NBVPlanner::select_next_best_view(
    const Eigen::Vector3f& current_pos,
    const std::vector<Viewpoint>& candidates,
    int max_candidates) {
    
    // 过滤：只保留距离当前点在合理范围内的候选点（安全距离约束）
    std::vector<Viewpoint> feasible;
    const float max_distance = 15.0f;  // 单次飞行最大距离限制
    
    for (const auto& vp : candidates) {
        float dist = (vp.position - current_pos).norm();
        if (dist < max_distance && dist > 0.1f) {  // 排除过近的点
            feasible.push_back(vp);
        }
    }
    
    if (feasible.empty()) {
        std::cout << "[NBVPlanner] No feasible candidates within range!" << std::endl;
        return nullptr;
    }
    
    // 如果候选点过多，随机采样一部分进行评估（提高计算效率）
    std::vector<Viewpoint> to_evaluate = feasible;
    if (static_cast<int>(feasible.size()) > max_candidates) {
        std::shuffle(to_evaluate.begin(), to_evaluate.end(), 
                     std::mt19937(std::random_device()()));
        to_evaluate.resize(max_candidates);
    }
    
    // 选择效用最高的视点
    // 效用函数：utility = α * 信息增益 - β * 飞行代价
    const float alpha = 0.7f;  // 信息增益权重
    const float beta = 0.3f;   // 飞行代价权重
    
    std::shared_ptr<Viewpoint> best_vp = nullptr;
    float best_utility = -std::numeric_limits<float>::max();
    
    for (auto& vp : to_evaluate) {
        // ========== 核心：仅通过 FOV 模拟器计算信息增益，不修改地图 ==========
        float ig = InformationGainCalculator::calculate_information_gain(
            vp, *octomap_, *fov_sim_, 1.0f, 0.5f);
        
        // 计算飞行代价（距离 + 高度变化惩罚）
        float distance = (vp.position - current_pos).norm();
        float height_diff = vp.position.z() - current_pos.z();
        
        // 爬升比水平飞行更耗能（重力做功）
        float height_penalty = (height_diff > 0) ? height_diff * 1.5f : 0.0f;
        float cost = distance + height_penalty;
        
        // 计算综合效用
        float utility = alpha * ig - beta * cost;
        
        // 更新最优视点
        if (utility > best_utility) {
            best_utility = utility;
            best_vp = std::make_shared<Viewpoint>(vp);
            best_vp->information_gain = ig;
            best_vp->energy_cost = cost;
        }
    }
    
    if (best_vp) {
        std::cout << "[NBVPlanner] Best view selected: utility=" << best_utility 
                  << ", IG=" << best_vp->information_gain 
                  << ", cost=" << best_vp->energy_cost << std::endl;
    }
    
    return best_vp;
}

// ============================================================================
// 路径规划主函数
// ============================================================================
// 迭代生成候选视点，贪心选择最优视点，直到达到目标覆盖率或能量耗尽
// 注意：规划过程中不会修改 OctoMap（地图由传感器数据实时更新）
// ============================================================================
PathPlanningResult NBVPlanner::plan_path(
    const Eigen::Vector3f& start_pos,
    const std::pair<Eigen::Vector3f, Eigen::Vector3f>& region_bounds,
    float target_coverage) {
    
    PathPlanningResult result;
    result.total_distance = 0.0f;
    result.total_energy = 0.0f;
    result.total_iterations = 0;
    result.final_coverage = 0.0f;
    result.final_remaining_energy = 1.0f;
    
    Eigen::Vector3f current_pos = start_pos;
    
    // 使用默认的植物中心（区域中心）
    Eigen::Vector3f plant_center = (region_bounds.first + region_bounds.second) / 2.0f;
    plant_center.z() = 0.3f;  // 苜蓿中心高度约 30cm
    
    // 设置搜索区域
    octomap_->set_search_bounds(region_bounds.first, region_bounds.second);
    
    std::cout << "\n========================================" << std::endl;
    std::cout << "[NBVPlanner] Starting NBV Path Planning" << std::endl;
    std::cout << "========================================" << std::endl;
    std::cout << "[NBVPlanner] Start position: [" << start_pos.x() << ", " 
              << start_pos.y() << ", " << start_pos.z() << "]" << std::endl;
    std::cout << "[NBVPlanner] Plant center: [" << plant_center.x() << ", " 
              << plant_center.y() << ", " << plant_center.z() << "]" << std::endl;
    std::cout << "[NBVPlanner] Target coverage: " << target_coverage * 100 << "%" << std::endl;
    std::cout << "========================================" << std::endl << std::endl;
    
    // 主规划循环
    for (int iter = 0; iter < max_iterations_; ++iter) {
        result.total_iterations = iter + 1;
        
        // 检查是否已达到目标覆盖率
        float current_coverage = octomap_->get_coverage_percentage();
        std::cout << "[NBVPlanner] Iter " << iter << ": Coverage = " 
                  << current_coverage * 100 << "%" << std::endl;
        
        if (current_coverage >= target_coverage) {
            std::cout << "[NBVPlanner] Target coverage (" << target_coverage * 100 
                      << "%) reached!" << std::endl;
            result.final_coverage = current_coverage;
            break;
        }
        
        // 检查剩余能量（低于 15% 停止规划）
        float remaining_energy = energy_model_->get_remaining_energy_percentage();
        if (remaining_energy < 0.15f) {
            std::cout << "[NBVPlanner] Low battery! Remaining: " 
                      << remaining_energy * 100 << "%" << std::endl;
            break;
        }
        
        // 生成候选视点（圆柱网格采样）
        std::pair<float, float> altitude_range = {region_bounds.first.z(), region_bounds.second.z()};
        auto candidates = generate_candidate_viewpoints(
            region_bounds, altitude_range, plant_center);
        
        if (candidates.empty()) {
            std::cout << "[NBVPlanner] Error: No candidates generated!" << std::endl;
            break;
        }
        
        // 选择最优视点
        auto next_vp = select_next_best_view(current_pos, candidates, 50);
        
        if (!next_vp) {
            std::cout << "[NBVPlanner] No valid next view found. Stopping." << std::endl;
            break;
        }
        
        // 计算运动距离和能耗
        float distance = (next_vp->position - current_pos).norm();
        float movement_energy = energy_model_->get_movement_cost(distance);
        float observation_energy = energy_model_->get_observation_cost(1.0f);  // 悬停 1 秒观测
        float total_step_energy = movement_energy + observation_energy;
        
        // 更新能量状态
        energy_model_->consume_energy(total_step_energy);
        result.total_energy += total_step_energy;
        result.energy_consumption.push_back(total_step_energy);
        
        // 更新路径
        result.total_distance += distance;
        result.path.push_back(*next_vp);
        result.final_remaining_energy = energy_model_->get_remaining_energy_percentage();
        
        // 输出当前迭代信息
        std::cout << "[NBVPlanner] -> Selected: pos=[" << next_vp->position.x() << ", " 
                  << next_vp->position.y() << ", " << next_vp->position.z() << "], "
                  << "dist=" << distance << "m, "
                  << "energy=" << total_step_energy << "Wh, "
                  << "IG=" << next_vp->information_gain << std::endl;
        
        // 更新当前位置（注意：不修改 OctoMap！）
        current_pos = next_vp->position;
    }
    
    // 计算最终覆盖率
    result.final_coverage = octomap_->get_coverage_percentage();
    
    // 打印统计信息
    print_statistics_(result);
    
    return result;
}

// ============================================================================
// 打印规划统计信息
// ============================================================================
void NBVPlanner::print_statistics_(const PathPlanningResult& result) {
    std::cout << "\n========================================" << std::endl;
    std::cout << "[NBVPlanner] Planning Statistics" << std::endl;
    std::cout << "========================================" << std::endl;
    std::cout << "Total iterations:     " << result.total_iterations << std::endl;
    std::cout << "Total path distance:  " << std::fixed << std::setprecision(2) 
              << result.total_distance << " m" << std::endl;
    std::cout << "Total energy consumed:" << std::fixed << std::setprecision(2) 
              << result.total_energy << " Wh" << std::endl;
    std::cout << "Final coverage:       " << std::fixed << std::setprecision(1) 
              << result.final_coverage * 100 << "%" << std::endl;
    std::cout << "Remaining energy:     " << std::fixed << std::setprecision(1) 
              << result.final_remaining_energy * 100 << "%" << std::endl;
    std::cout << "Waypoints generated:  " << result.path.size() << std::endl;
    std::cout << "========================================" << std::endl << std::endl;
}

} // namespace nbv_planner
