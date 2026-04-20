#ifndef INFORMATION_GAIN_CALCULATOR_H
#define INFORMATION_GAIN_CALCULATOR_H

#include "nbv_planner.h"
#include "octomap_manager.h"
#include "fov_simulator.h"
#include <cmath>

namespace nbv_planner {

/**
 * @class InformationGainCalculator
 * @brief 信息增益计算器
 * 
 * 基于Shannon熵评估观测的信息价值
 */
class InformationGainCalculator {
public:
    /**
     * @brief 计算体素集合的总Shannon熵
     * @param voxels 体素集合
     * @param octomap OctoMap管理器
     * @return 总熵值
     */
    static float calculate_shannon_entropy(const std::set<VoxelKey>& voxels,
                                          const OctoMapManager& octomap);
    
    /**
     * @brief 计算观测点的信息增益
     * 
     * 信息增益 = 熵权重 * 总体熵 + 覆盖权重 * 未知体素比例
     * 
     * @param viewpoint 观测点
     * @param octomap OctoMap管理器
     * @param fov_sim FOV模拟器
     * @param entropy_weight 熵权重
     * @param coverage_weight 覆盖权重
     * @return 信息增益值（越大越好）
     */
    static float calculate_information_gain(
        Viewpoint& viewpoint,
        const OctoMapManager& octomap,
        const FOVSimulator& fov_sim,
        float entropy_weight = 1.0f,
        float coverage_weight = 0.5f);
};

} // namespace nbv_planner

#endif // INFORMATION_GAIN_CALCULATOR_H