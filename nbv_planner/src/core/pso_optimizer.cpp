/**
 * @file pso_optimizer.cpp
 * @brief 粒子群优化 (PSO) 优化器实现
 * 
 * 核心算法：标准 PSO 公式
 * V_i(t+1) = w * V_i(t) + c1 * r1 * (Pbest_i - P_i(t)) + c2 * r2 * (Gbest - P_i(t))
 * P_i(t+1) = P_i(t) + V_i(t+1)
 * 
 * 适应度函数：信息增益 - 能耗代价
 * 
 * @author NBV Planner Team
 * @date 2026-03-25
 */

#include "nbv_planner/pso_optimizer.h"
#include "nbv_planner/octomap_manager.h"
#include "nbv_planner/fov_simulator.h"
#include "nbv_planner/energy_model.h"
#include "nbv_planner/cost_function.h"
#include "nbv_planner/nbv_planner.h"
#include "nbv_planner/information_gain_calculator.h"
#include <iostream>
#include <cmath>
#include <limits>

namespace nbv_planner {

PSOOptimizer::PSOOptimizer(std::shared_ptr<OctoMapManager> octomap,
                          std::shared_ptr<FOVSimulator> fov_sim,
                          std::shared_ptr<EnergyModel> energy_model,
                          std::shared_ptr<CostFunction> cost_function,
                          const PSOParams& params,
                          const Eigen::Vector3f& plant_center)
    : octomap_(octomap),
      fov_sim_(fov_sim),
      energy_model_(energy_model),
      cost_function_(cost_function),
      params_(params),
      plant_center_(plant_center),
      random_generator_(std::random_device{}()),
      uniform_dist_(0.0f, 1.0f),
      iteration_count_(0),
      global_best_fitness_(-std::numeric_limits<float>::max()),
      global_best_position_(Eigen::Vector3f::Zero()) {
    
    std::cout << "[PSOOptimizer] Initialized with parameters:" << std::endl;
    std::cout << "  - Particles: " << params_.num_particles << std::endl;
    std::cout << "  - Max iterations: " << params_.max_iterations << std::endl;
    std::cout << "  - Inertia weight (w): " << params_.inertia_weight << std::endl;
    std::cout << "  - Cognitive coeff (c1): " << params_.cognitive_coefficient << std::endl;
    std::cout << "  - Social coeff (c2): " << params_.social_coefficient << std::endl;
}

/**
 * @brief 初始化粒子群
 * 
 * 在圆柱形搜索空间内随机初始化粒子位置
 * 粒子位置围绕植物中心呈圆柱分布
 */
void PSOOptimizer::initialize_particles(
    const Eigen::Vector3f& current_pos,
    float radius_min,
    float radius_max,
    float altitude_min,
    float altitude_max) {
    
    particles_.clear();
    particles_.reserve(params_.num_particles);
    
    std::uniform_real_distribution<float> radius_dist(radius_min, radius_max);
    std::uniform_real_distribution<float> angle_dist(0.0f, 2.0f * M_PI);
    std::uniform_real_distribution<float> height_dist(altitude_min, altitude_max);
    
    for (int i = 0; i < params_.num_particles; ++i) {
        Particle particle;
        
        // 圆柱坐标随机采样
        float r = radius_dist(random_generator_);
        float theta = angle_dist(random_generator_);
        float z = height_dist(random_generator_);
        
        // 转换为笛卡尔坐标（围绕植物中心）
        particle.position.x() = plant_center_.x() + r * std::cos(theta);
        particle.position.y() = plant_center_.y() + r * std::sin(theta);
        particle.position.z() = z;
        
        // 初始化速度（小随机值）
        std::uniform_real_distribution<float> vel_dist(-0.5f, 0.5f);
        particle.velocity.x() = vel_dist(random_generator_);
        particle.velocity.y() = vel_dist(random_generator_);
        particle.velocity.z() = vel_dist(random_generator_);
        
        // 初始历史最优就是当前位置
        particle.best_position = particle.position;
        particle.best_fitness = -std::numeric_limits<float>::max();
        
        particles_.push_back(particle);
    }
    
    // 重置全局最优
    global_best_fitness_ = -std::numeric_limits<float>::max();
    global_best_position_ = Eigen::Vector3f::Zero();
}

/**
 * @brief 计算粒子的适应度值
 * 
 * 适应度函数设计：
 * fitness = α * 信息增益 - β * 飞行代价
 * 
 * 其中：
 * - 信息增益：通过 FOV 模拟器计算 Shannon 熵
 * - 飞行代价：距离 + 高度变化惩罚
 */
float PSOOptimizer::calculate_fitness(const Particle& particle,
                                     const Eigen::Vector3f& current_pos) {
    
    // 1. 构建视点（强制朝向植物中心）
    float yaw = calculate_yaw(particle.position);
    float pitch = calculate_pitch(particle.position);
    
    Viewpoint vp(particle.position, yaw, pitch);
    
    // 2. 计算信息增益（通过 FOV 模拟器）
    float info_gain = InformationGainCalculator::calculate_information_gain(
        vp, *octomap_, *fov_sim_, 1.0f, 0.5f);
    
    // 3. 计算飞行代价
    float distance = (particle.position - current_pos).norm();
    float height_diff = particle.position.z() - current_pos.z();
    float height_penalty = (height_diff > 0) ? height_diff * 1.5f : 0.0f;
    float flight_cost = distance + height_penalty;
    
    // 4. 综合适应度（α=0.7, β=0.3）
    const float alpha = 0.7f;
    const float beta = 0.3f;
    
    float fitness = alpha * info_gain - beta * flight_cost;
    
    return fitness;
}

/**
 * @brief 约束粒子位置在搜索空间内
 */
void PSOOptimizer::constrain_position(Particle& particle,
                                     float radius_min,
                                     float radius_max,
                                     float altitude_min,
                                     float altitude_max) {
    
    // 计算相对于植物中心的水平距离
    float dx = particle.position.x() - plant_center_.x();
    float dy = particle.position.y() - plant_center_.y();
    float horizontal_dist = std::sqrt(dx * dx + dy * dy);
    
    // 约束半径
    if (horizontal_dist < radius_min) {
        // 按比例缩放到最小半径
        float scale = radius_min / std::max(horizontal_dist, 0.01f);
        particle.position.x() = plant_center_.x() + dx * scale;
        particle.position.y() = plant_center_.y() + dy * scale;
    } else if (horizontal_dist > radius_max) {
        // 按比例缩放到最大半径
        float scale = radius_max / horizontal_dist;
        particle.position.x() = plant_center_.x() + dx * scale;
        particle.position.y() = plant_center_.y() + dy * scale;
    }
    
    // 约束高度
    particle.position.z() = std::max(altitude_min, 
                                     std::min(altitude_max, particle.position.z()));
}

/**
 * @brief 约束粒子速度
 */
void PSOOptimizer::constrain_velocity(Particle& particle) {
    float speed = particle.velocity.norm();
    if (speed > params_.max_velocity) {
        particle.velocity *= params_.max_velocity / speed;
    }
}

/**
 * @brief 计算视点 yaw 角（强制对准植物中心）
 */
float PSOOptimizer::calculate_yaw(const Eigen::Vector3f& position) const {
    float dx = plant_center_.x() - position.x();
    float dy = plant_center_.y() - position.y();
    return std::atan2(dy, dx);
}

/**
 * @brief 计算视点俯仰角（强制对准植物中心）
 */
float PSOOptimizer::calculate_pitch(const Eigen::Vector3f& position) const {
    float dx = plant_center_.x() - position.x();
    float dy = plant_center_.y() - position.y();
    float dz = plant_center_.z() - position.z();
    float horizontal_dist = std::sqrt(dx * dx + dy * dy);
    
    // 保留 dz 的正负号：
    // - dz > 0（植物在上方）：pitch > 0，向上仰
    // - dz < 0（植物在下方）：pitch < 0，向下俯
    return std::atan2(dz, horizontal_dist);
}

/**
 * @brief 执行 PSO 优化
 */
Viewpoint PSOOptimizer::optimize(
    const Eigen::Vector3f& current_pos,
    float search_radius_min,
    float search_radius_max,
    float altitude_min,
    float altitude_max) {
    
    std::cout << "\n[PSOOptimizer] Starting optimization..." << std::endl;
    std::cout << "[PSOOptimizer] Search space: r=[" << search_radius_min 
              << ", " << search_radius_max << "]m, z=[" 
              << altitude_min << ", " << altitude_max << "]m" << std::endl;
    
    // 1. 初始化粒子群
    initialize_particles(current_pos, search_radius_min, search_radius_max,
                        altitude_min, altitude_max);
    
    // 2. 评估初始适应度
    for (auto& particle : particles_) {
        float fitness = calculate_fitness(particle, current_pos);
        particle.best_fitness = fitness;
        
        if (fitness > global_best_fitness_) {
            global_best_fitness_ = fitness;
            global_best_position_ = particle.position;
        }
    }
    
    iteration_count_ = 0;
    
    // 3. PSO 主循环
    for (int iter = 0; iter < params_.max_iterations; ++iter) {
        iteration_count_ = iter + 1;
        
        for (auto& particle : particles_) {
            // ========== PSO 速度更新公式 ==========
            // V(t+1) = w * V(t) + c1 * r1 * (Pbest - P(t)) + c2 * r2 * (Gbest - P(t))
            
            // 生成随机数 r1, r2 ~ U(0, 1)
            float r1 = uniform_dist_(random_generator_);
            float r2 = uniform_dist_(random_generator_);
            
            // 认知部分：粒子向自己的历史最优移动
            Eigen::Vector3f cognitive = particle.best_position - particle.position;
            
            // 社会部分：粒子向全局最优移动
            Eigen::Vector3f social = global_best_position_ - particle.position;
            
            // 更新速度
            particle.velocity = params_.inertia_weight * particle.velocity
                              + params_.cognitive_coefficient * r1 * cognitive
                              + params_.social_coefficient * r2 * social;
            
            // 速度约束
            constrain_velocity(particle);
            
            // 位置更新
            particle.position += particle.velocity;
            
            // 位置约束（保持在搜索空间内）
            constrain_position(particle, search_radius_min, search_radius_max,
                              altitude_min, altitude_max);
            
            // 评估新位置的适应度
            float fitness = calculate_fitness(particle, current_pos);
            
            // 更新历史最优（Pbest）
            if (fitness > particle.best_fitness) {
                particle.best_fitness = fitness;
                particle.best_position = particle.position;
            }
            
            // 更新全局最优（Gbest）
            if (fitness > global_best_fitness_) {
                global_best_fitness_ = fitness;
                global_best_position_ = particle.position;
            }
        }
        
        // 输出迭代信息（每 10 次迭代输出一次）
        if ((iter + 1) % 10 == 0 || iter == 0) {
            std::cout << "[PSOOptimizer] Iter " << iter + 1 
                      << ": Gbest_fitness = " << global_best_fitness_
                      << ", Gbest_pos = [" << global_best_position_.x() << ", "
                      << global_best_position_.y() << ", "
                      << global_best_position_.z() << "]" << std::endl;
        }
        
        // 收敛判断（可选）
        // 如果全局最优适应度变化很小，可以提前终止
    }
    
    std::cout << "[PSOOptimizer] Optimization completed after " 
              << iteration_count_ << " iterations." << std::endl;
    std::cout << "[PSOOptimizer] Final Gbest_fitness = " << global_best_fitness_ << std::endl;
    
    // 4. 构建最优视点
    Viewpoint best_viewpoint;
    best_viewpoint.position = global_best_position_;
    best_viewpoint.yaw = calculate_yaw(global_best_position_);
    best_viewpoint.pitch = calculate_pitch(global_best_position_);
    best_viewpoint.information_gain = global_best_fitness_;
    best_viewpoint.energy_cost = (global_best_position_ - current_pos).norm();
    
    return best_viewpoint;
}

} // namespace nbv_planner
