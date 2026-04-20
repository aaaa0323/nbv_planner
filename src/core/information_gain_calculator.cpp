#include "nbv_planner/information_gain_calculator.h"
#include <cmath>
#include <unordered_set>
#include <octomap/OcTree.h>
#include <octomap/ColorOcTree.h>

namespace nbv_planner {

// 常量定义
constexpr float LOG2_BASE = std::log(2.0f);  // log₂(e) 的倒数，用于换底公式

/**
 * @brief 计算单个概率值的 Shannon 熵
 * 
 * Shannon 熵公式：H = -p·log₂(p) - (1-p)·log₂(1-p)
 * 
 * @param probability 占据概率 [0, 1]
 * @return float 熵值（0~1 之间，1 表示最大不确定性）
 */
float InformationGainCalculator::calculate_shannon_entropy(const std::set<VoxelKey>& voxels,
                                                           const OctoMapManager& octomap) {
    float total_entropy = 0.0f;
    
    const auto& octree = octomap.getTree();
    if (!octree || voxels.empty()) {
        return 0.0f;
    }
    
    // 遍历所有体素，计算总熵
    for (const auto& voxel_key : voxels) {
        octomap::OcTreeKey key(voxel_key.x, voxel_key.y, voxel_key.z);
        
        // 查询该体素的占据概率
        octomap::OcTreeNode* node = octree->search(key);
        float probability = 0.5f;  // 默认未知区域
        
        if (node) {
            // 使用对数几率转换到概率 (sigmoid 函数)
            float logodds = node->getLogOdds();
            probability = 1.0f / (1.0f + std::exp(-logodds));
        }
        
        // 计算 Shannon 熵
        // H = -p·log₂(p) - (1-p)·log₂(1-p)
        float entropy = 0.0f;
        
        if (probability > 0.0f && probability < 1.0f) {
            // 使用自然对数换底：log₂(x) = ln(x) / ln(2)
            float log_p = std::log(probability) / LOG2_BASE;
            float log_1_minus_p = std::log(1.0f - probability) / LOG2_BASE;
            
            entropy = -probability * log_p - (1.0f - probability) * log_1_minus_p;
        }
        // 如果 probability 为 0 或 1，熵为 0（确定性最高）
        
        total_entropy += entropy;
    }
    
    return total_entropy;
}

/**
 * @brief 计算观测点的信息增益
 * 
 * 信息增益 = 熵权重 × 总体熵 + 覆盖权重 × 未知体素比例
 * 
 * @param viewpoint 观测点（输出：visible_voxels 和 information_gain 会被填充）
 * @param octomap OctoMap 管理器
 * @param fov_sim FOV 模拟器
 * @param entropy_weight 熵权重
 * @param coverage_weight 覆盖权重
 * @return float 信息增益值（越大越好）
 */
float InformationGainCalculator::calculate_information_gain(
    Viewpoint& viewpoint,
    const OctoMapManager& octomap,
    const FOVSimulator& fov_sim,
    float entropy_weight,
    float coverage_weight) {
    
    // 1. 生成 FOV 射线，获取可见体素集合
    viewpoint.visible_voxels = fov_sim.generate_fov_rays(viewpoint, octomap);
    
    if (viewpoint.visible_voxels.empty()) {
        viewpoint.information_gain = 0.0f;
        return 0.0f;
    }
    
    // 2. 计算总熵
    float total_entropy = calculate_shannon_entropy(viewpoint.visible_voxels, octomap);
    
    // 3. 计算未知体素比例（覆盖率）
    // 未知体素：在可见体素中，占据概率接近 0.5 的体素
    int unknown_count = 0;
    const auto& octree = octomap.getTree();
    
    if (octree) {
        for (const auto& voxel_key : viewpoint.visible_voxels) {
            octomap::OcTreeKey key(voxel_key.x, voxel_key.y, voxel_key.z);
            octomap::OcTreeNode* node = octree->search(key);
            
            if (!node) {
                // 节点不存在，属于未知区域
                unknown_count++;
            } else {
                // 使用对数几率转换到概率 (sigmoid 函数)
                float logodds = node->getLogOdds();
                float probability = 1.0f / (1.0f + std::exp(-logodds));
                // 如果概率接近 0.5，认为是未知区域
                if (std::abs(probability - 0.5f) < 0.1f) {
                    unknown_count++;
                }
            }
        }
    }
    
    float unknown_ratio = static_cast<float>(unknown_count) / 
                          static_cast<float>(viewpoint.visible_voxels.size());
    
    // 4. 计算信息增益
    float information_gain = entropy_weight * total_entropy + 
                            coverage_weight * unknown_ratio * total_entropy;
    
    viewpoint.information_gain = information_gain;
    
    return information_gain;
}

} // namespace nbv_planner
