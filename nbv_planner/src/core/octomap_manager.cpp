#include "nbv_planner/octomap_manager.h"
#include <iostream>

namespace nbv_planner {

OctoMapManager::OctoMapManager(float resolution, float max_range)
    : resolution_(resolution), max_range_(max_range), tree_(nullptr) {
}

void OctoMapManager::updateMap(std::shared_ptr<octomap::OcTree> new_tree) {
    tree_ = new_tree;
    if (tree_) {
        std::cout << "[OctoMapManager] Map updated! Tree size: " << tree_->size() 
                  << ", resolution: " << tree_->getResolution() << std::endl;
    }
}

size_t OctoMapManager::unknown_voxel_count() const {
    if (!tree_) {
        std::cerr << "[OctoMapManager] Warning: Tree is null!" << std::endl;
        return 0;
    }
    
    // 获取地图的边界框
    double min_x, min_y, min_z;
    tree_->getMetricMin(min_x, min_y, min_z);
    double max_x, max_y, max_z;
    tree_->getMetricMax(max_x, max_y, max_z);
    
    octomap::point3d min(min_x, min_y, min_z);
    octomap::point3d max(max_x, max_y, max_z);
    
    // 创建一个搜索用的 OcTreeKey 范围
    octomap::OcTreeKey min_key, max_key;
    min_key = tree_->coordToKey(min);
    max_key = tree_->coordToKey(max);
    
    size_t unknown_count = 0;
    
    // 遍历 Bounding Box 内的所有体素
    for (int z = min_key[2]; z <= max_key[2]; ++z) {
        for (int y = min_key[1]; y <= max_key[1]; ++y) {
            for (int x = min_key[0]; x <= max_key[0]; ++x) {
                octomap::OcTreeKey key(x, y, z);
                
                // 检查这个 key 是否在树中存在
                octomap::OcTreeNode* node = tree_->search(key);
                
                // 如果节点不存在，说明是未知区域
                if (node == nullptr) {
                    unknown_count++;
                }
            }
        }
    }
    
    return unknown_count;
}

size_t OctoMapManager::known_voxel_count() const {
    if (!tree_) return 0;
    return tree_->size();
}

float OctoMapManager::get_coverage_percentage() const {
    if (!tree_) return 0.0f;
    
    size_t known = tree_->size();
    size_t unknown = unknown_voxel_count();
    size_t total = known + unknown;
    
    if (total == 0) return 0.0f;
    
    return static_cast<float>(known) / static_cast<float>(total);
}

void OctoMapManager::set_search_bounds(const Eigen::Vector3f& min_corner, 
                                       const Eigen::Vector3f& max_corner) {
    search_min_corner_ = min_corner;
    search_max_corner_ = max_corner;
}

std::pair<Eigen::Vector3f, Eigen::Vector3f> OctoMapManager::get_search_bounds() const {
    return {search_min_corner_, search_max_corner_};
}

} // namespace nbv_planner
