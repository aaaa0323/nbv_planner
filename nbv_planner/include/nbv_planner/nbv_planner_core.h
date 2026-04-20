#ifndef NBV_PLANNER_CORE_H
#define NBV_PLANNER_CORE_H

#include <cmath>
using std::floor;
using std::ceil;
using std::round;

#include "nbv_planner.h"
#include "octomap_manager.h"
#include "fov_simulator.h"
#include "energy_model.h"
#include "cost_function.h"
#include "information_gain_calculator.h"
#include "pso_optimizer.h"  // 新增：PSO 优化器

namespace nbv_planner {

/**
 * @struct PathPlanningResult
 * @brief 路径规划结果
 */
struct PathPlanningResult {
    std::vector<Viewpoint> path;                // 观测点序列
    std::vector<float> energy_consumption;      // 每步能耗
    float total_distance;                       // 总飞行距离
    float total_energy;                         // 总能耗
    float final_coverage;                       // 最终覆盖率
    int total_iterations;                       // 迭代次数
    float final_remaining_energy;               // 最终剩余能量
};

/**
 * @class NBVPlanner
 * @brief 基于Next-Best-View的路径规划器
 * 
 * 采用贪心策略和A*算法混合，实现自适应航线规划
 */
class NBVPlanner {
public:
    /**
     * @brief 构造函数
     * @param octomap OctoMap管理器
     * @param fov_sim FOV模拟器
     * @param energy_model 能耗模型
     * @param cost_function 代价函数
     * @param max_iterations 最大迭代次数
     * @param viewpoint_grid_size 候选观测点网格大小（米）
     */
    NBVPlanner(std::shared_ptr<OctoMapManager> octomap,
              std::shared_ptr<FOVSimulator> fov_sim,
              std::shared_ptr<EnergyModel> energy_model,
              std::shared_ptr<CostFunction> cost_function,
              int max_iterations = 100,
              float viewpoint_grid_size = 2.0f);
    
    /**
     * @brief 规划完整的NBV路径
     * @param start_pos 起始位置
     * @param region_bounds 感兴趣区域边界 {min_corner, max_corner}
     * @param target_coverage 目标覆盖率
     * @return 路径规划结果
     */
    PathPlanningResult plan_path(
        const Eigen::Vector3f& start_pos,
        const std::pair<Eigen::Vector3f, Eigen::Vector3f>& region_bounds,
        float target_coverage = 0.8f);
    
    /**
     * @brief 生成候选观测点（圆柱坐标系网格采样）
     * @param region_bounds 区域边界
     * @param altitude_range 高度范围 {min_altitude, max_altitude}
     * @param plant_center 植物中心坐标（用于计算视点朝向）
     * @param radius_range 半径范围 {min_radius, max_radius}，默认 {2.0f, 5.0f}
     * @param angle_step 角度步长（度），默认 45°
     * @param height_step 高度步长（米），默认 2.0f
     * @param radius_step 半径步长（米），默认 1.5f
     * @return 候选观测点列表
     */
    std::vector<Viewpoint> generate_candidate_viewpoints(
        const std::pair<Eigen::Vector3f, Eigen::Vector3f>& region_bounds,
        const std::pair<float, float>& altitude_range,
        const Eigen::Vector3f& plant_center,
        const std::pair<float, float>& radius_range = {2.0f, 5.0f},
        float angle_step = 45.0f,
        float height_step = 2.0f,
        float radius_step = 1.5f);
    
    /**
     * @brief 贪心选择下一个最优观测点
     * @param current_pos 当前位置
     * @param candidates 候选观测点列表
     * @param max_candidates 最大评估候选点数
     * @return 最优观测点（若无可行点返回nullptr）
     */
    std::shared_ptr<Viewpoint> select_next_best_view(
        const Eigen::Vector3f& current_pos,
        const std::vector<Viewpoint>& candidates,
        int max_candidates = 50);
    
    // 设置参数
    void set_max_iterations(int max_iter) { max_iterations_ = max_iter; }
    void set_viewpoint_grid_size(float size) { viewpoint_grid_size_ = size; }
    void set_target_coverage(float coverage) { target_coverage_ = coverage; }
    
private:
    /**
     * @brief 模拟观测，更新OctoMap中的未知体素
     * @param viewpoint 观测点
     */
    void simulate_observation_(const Viewpoint& viewpoint);
    
    /**
     * @brief 打印规划统计信息
     * @param result 规划结果
     */
    void print_statistics_(const PathPlanningResult& result);
    
private:
    std::shared_ptr<OctoMapManager> octomap_;
    std::shared_ptr<FOVSimulator> fov_sim_;
    std::shared_ptr<EnergyModel> energy_model_;
    std::shared_ptr<CostFunction> cost_function_;
    std::shared_ptr<InformationGainCalculator> info_calc_;
    
    int max_iterations_;
    float viewpoint_grid_size_;
    float target_coverage_;
};

} // namespace nbv_planner

#endif // NBV_PLANNER_CORE_H
