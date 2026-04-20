#ifndef OCTOMAP_MANAGER_H
#define OCTOMAP_MANAGER_H

#include <cmath>
using std::floor;
using std::ceil;
using std::round;

#include "nbv_planner.h"
#include <octomap/octomap.h>
#include <octomap/OcTree.h>
#include <memory>
#include <vector>
#include <Eigen/Dense>

namespace nbv_planner {

/**
 * @class OctoMapManager
 * @brief 真正的 OctoMap 管理器：对接 ROS 2 传来的二进制八叉树
 */
class OctoMapManager {
public:
    /**
     * @brief 构造函数
     * @param resolution 体素分辨率（米）
     */
    OctoMapManager(float resolution = 0.1f, float max_range = 5.0f);
    
    ~OctoMapManager() = default;

    /**
     * @brief 核心接口：接收来自 ROS 节点的最新地图
     * @param new_tree 从 /octomap_binary 话题转换来的真正八叉树
     */
    void updateMap(std::shared_ptr<octomap::OcTree> new_tree);

    /**
     * @brief 暴露底层的八叉树指针 (FOV模拟器用来打射线的关键！)
     */
    std::shared_ptr<octomap::OcTree> getTree() const { return tree_; }

    /**
     * @brief 获取当前地图分辨率
     */
    float resolution() const { return resolution_; }
    
    /**
     * @brief 获取传感器最大探测距离
     */
    float max_range() const { return max_range_; }

    /**
     * @brief 估算未知体素的数量 (用于计算最终覆盖率)
     */
    size_t unknown_voxel_count() const;

    /**
     * @brief 获取已知体素数量
     */
    size_t known_voxel_count() const;

    /**
     * @brief 获取覆盖率百分比
     */
    float get_coverage_percentage() const;

    /**
     * @brief 设置搜索边界框
     */
    void set_search_bounds(const Eigen::Vector3f& min_corner, 
                           const Eigen::Vector3f& max_corner);

    /**
     * @brief 获取搜索边界框
     */
    std::pair<Eigen::Vector3f, Eigen::Vector3f> get_search_bounds() const;

private:
    float resolution_;
    float max_range_;
    
    // 真正的八叉树智能指针！取代了之前 AI 写的 unordered_map
    std::shared_ptr<octomap::OcTree> tree_;
    
    // 搜索边界框 (用于限定覆盖率计算区域)
    Eigen::Vector3f search_min_corner_ = Eigen::Vector3f::Zero();
    Eigen::Vector3f search_max_corner_ = Eigen::Vector3f::Constant(10.0f);
};

} // namespace nbv_planner

#endif // OCTOMAP_MANAGER_H
