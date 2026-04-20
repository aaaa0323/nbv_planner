#ifndef FOV_SIMULATOR_H
#define FOV_SIMULATOR_H

#include "nbv_planner.h"
#include "octomap_manager.h"
#include <set>
#include <Eigen/Dense>

namespace nbv_planner {

/**
 * @class FOVSimulator
 * @brief 相机视场（FOV）模拟器
 * * 核心逻辑：利用 OctoMap 原生的 castRay 和 computeRayKeys 
 * 模拟真实物理遮挡，计算当前视点能看到的体素集合。
 */
class FOVSimulator {
public:
    /**
     * @param fov_horizontal 水平视场角（度）
     * @param fov_vertical 竖直视场角（度）
     * @param max_range 最大视距（米）
     * @param ray_density 射线密度（每弧度的比例系数）
     */
    FOVSimulator(float fov_horizontal = 60.0f,
                float fov_vertical = 45.0f,
                float max_range = 5.0f,
                int ray_density = 2); // 建议降低密度以适配 Jetson NX
    
    /**
     * @brief 核心函数：生成FOV内的射线，获取可见体素集合
     * @param viewpoint 当前待评估的候选视点
     * @param octomap_mgr 已经更换为 V8 引擎的地图管理器
     */
    std::set<VoxelKey> generate_fov_rays(const Viewpoint& viewpoint,
                                         const OctoMapManager& octomap_mgr) const;

    float fov_h() const { return fov_h_; }
    float fov_v() const { return fov_v_; }
    float max_range() const { return max_range_; }
    
private:
    /**
     * @brief 使用 Eigen 官方库生成旋转矩阵
     */
    Eigen::Matrix3f create_rotation_matrix_(float yaw, float pitch) const;
    
private:
    float fov_h_;          // 水平视场角（弧度）
    float fov_v_;          // 竖直视场角（弧度）
    float max_range_;      // 最大视距
    int ray_density_;      // 射线密度
};

} // namespace nbv_planner

#endif // FOV_SIMULATOR_H