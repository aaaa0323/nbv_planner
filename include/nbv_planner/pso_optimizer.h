/**
 * @file pso_optimizer.h
 * @brief 粒子群优化 (PSO) 优化器头文件
 * 
 * 用于在连续空间中搜索最优视点，替代暴力网格遍历
 * 适用于 Jetson NX 等边缘计算设备的实时优化
 * 
 * @author NBV Planner Team
 * @date 2026-03-25
 */

#ifndef PSO_OPTIMIZER_H
#define PSO_OPTIMIZER_H

#include <vector>
#include <random>
#include <Eigen/Dense>
#include <memory>

// 前向声明
namespace nbv_planner {
class OctoMapManager;
class FOVSimulator;
class EnergyModel;
class CostFunction;
struct Viewpoint;
}

namespace nbv_planner {

/**
 * @struct Particle
 * @brief 粒子数据结构
 * 
 * 每个粒子代表一个候选视点位置 (x, y, z)
 * 包含位置、速度、历史最优等信息
 */
struct Particle {
    Eigen::Vector3f position;       // 当前位置 [x, y, z]
    Eigen::Vector3f velocity;       // 当前速度 [vx, vy, vz]
    Eigen::Vector3f best_position;  // 历史最优位置 (pbest)
    float best_fitness;             // 历史最优适应度值
    
    Particle() 
        : position(Eigen::Vector3f::Zero()),
          velocity(Eigen::Vector3f::Zero()),
          best_position(Eigen::Vector3f::Zero()),
          best_fitness(-std::numeric_limits<float>::max()) {}
    
    Particle(const Eigen::Vector3f& pos)
        : position(pos),
          velocity(Eigen::Vector3f::Zero()),
          best_position(pos),
          best_fitness(-std::numeric_limits<float>::max()) {}
};

/**
 * @struct PSOParams
 * @brief PSO 算法参数配置
 */
struct PSOParams {
    int num_particles;              // 粒子数量，默认 30
    int max_iterations;             // 最大迭代次数，默认 40
    float inertia_weight;           // 惯性权重 w，默认 0.729
    float cognitive_coefficient;    // 认知系数 c1，默认 1.494
    float social_coefficient;       // 社会系数 c2，默认 1.494
    float max_velocity;             // 最大速度限制，默认 2.0 m/s
    float convergence_threshold;    // 收敛阈值，默认 0.001
    
    PSOParams() 
        : num_particles(30),
          max_iterations(40),
          inertia_weight(0.729f),
          cognitive_coefficient(1.494f),
          social_coefficient(1.494f),
          max_velocity(2.0f),
          convergence_threshold(0.001f) {}
};

/**
 * @class PSOOptimizer
 * @brief 粒子群优化器
 * 
 * 在圆柱形搜索空间内，通过 PSO 算法寻找最优视点位置
 * 适应度函数：信息增益 - 能耗代价（复合优化目标）
 */
class PSOOptimizer {
public:
    /**
     * @brief 构造函数
     * @param octomap OctoMap 管理器
     * @param fov_sim FOV 模拟器
     * @param energy_model 能耗模型
     * @param cost_function 代价函数
     * @param params PSO 参数配置
     * @param plant_center 植物中心坐标（用于计算视点朝向）
     */
    PSOOptimizer(std::shared_ptr<OctoMapManager> octomap,
                std::shared_ptr<FOVSimulator> fov_sim,
                std::shared_ptr<EnergyModel> energy_model,
                std::shared_ptr<CostFunction> cost_function,
                const PSOParams& params = PSOParams(),
                const Eigen::Vector3f& plant_center = Eigen::Vector3f::Zero());
    
    /**
     * @brief 执行 PSO 优化，寻找最优视点
     * @param current_pos 当前位置
     * @param search_radius_min 最小搜索半径
     * @param search_radius_max 最大搜索半径
     * @param altitude_min 最小高度
     * @param altitude_max 最大高度
     * @return 最优视点
     */
    Viewpoint optimize(
        const Eigen::Vector3f& current_pos,
        float search_radius_min = 2.0f,
        float search_radius_max = 5.0f,
        float altitude_min = 5.0f,
        float altitude_max = 12.0f);
    
    /**
     * @brief 获取优化统计信息
     * @return 迭代次数
     */
    int get_iteration_count() const { return iteration_count_; }
    
    /**
     * @brief 获取全局最优适应度
     * @return 最优适应度值
     */
    float get_global_best_fitness() const { return global_best_fitness_; }
    
    /**
     * @brief 设置植物中心坐标
     * @param plant_center 植物中心
     */
    void set_plant_center(const Eigen::Vector3f& plant_center) {
        plant_center_ = plant_center;
    }
    
    /**
     * @brief 设置 PSO 参数
     * @param params 新参数
     */
    void set_params(const PSOParams& params) {
        params_ = params;
    }

private:
    /**
     * @brief 计算粒子的适应度值
     * @param particle 粒子
     * @param current_pos 当前位置（用于计算飞行代价）
     * @return 适应度值（越大越好）
     */
    float calculate_fitness(const Particle& particle, 
                           const Eigen::Vector3f& current_pos);
    
    /**
     * @brief 约束粒子位置在搜索空间内
     * @param particle 粒子
     * @param radius_min 最小半径
     * @param radius_max 最大半径
     * @param altitude_min 最小高度
     * @param altitude_max 最大高度
     */
    void constrain_position(Particle& particle,
                           float radius_min,
                           float radius_max,
                           float altitude_min,
                           float altitude_max);
    
    /**
     * @brief 约束粒子速度
     * @param particle 粒子
     */
    void constrain_velocity(Particle& particle);
    
    /**
     * @brief 初始化粒子群
     * @param current_pos 当前位置
     * @param radius_min 最小半径
     * @param radius_max 最大半径
     * @param altitude_min 最小高度
     * @param altitude_max 最大高度
     */
    void initialize_particles(const Eigen::Vector3f& current_pos,
                             float radius_min,
                             float radius_max,
                             float altitude_min,
                             float altitude_max);
    
    /**
     * @brief 计算视点朝向（强制对准植物中心）
     * @param position 视点位置
     * @return yaw 角 (弧度)
     */
    float calculate_yaw(const Eigen::Vector3f& position) const;
    
    /**
     * @brief 计算视点俯仰角（强制对准植物中心）
     * @param position 视点位置
     * @return pitch 角 (弧度)
     */
    float calculate_pitch(const Eigen::Vector3f& position) const;

private:
    // 依赖组件
    std::shared_ptr<OctoMapManager> octomap_;
    std::shared_ptr<FOVSimulator> fov_sim_;
    std::shared_ptr<EnergyModel> energy_model_;
    std::shared_ptr<CostFunction> cost_function_;
    
    // PSO 参数
    PSOParams params_;
    
    // 粒子群
    std::vector<Particle> particles_;
    
    // 全局最优
    Eigen::Vector3f global_best_position_;
    float global_best_fitness_;
    
    // 植物中心（用于计算视点朝向）
    Eigen::Vector3f plant_center_;
    
    // 随机数生成器
    std::mt19937 random_generator_;
    std::uniform_real_distribution<float> uniform_dist_;
    
    // 统计信息
    int iteration_count_;
};

} // namespace nbv_planner

#endif // PSO_OPTIMIZER_H
