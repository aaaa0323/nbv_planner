#ifndef NBV_PLANNER_H
#define NBV_PLANNER_H

#include <Eigen/Dense>
#include <vector>
#include <map>
#include <set>
#include <unordered_map>
#include <memory>
#include <cmath>
#include <algorithm>
#include <iostream>
#include <queue>

namespace nbv_planner {

// ==================== 数据结构定义 ====================

/**
 * @struct Voxel
 * @brief 体素数据结构
 */
struct Voxel {
    int x, y, z;                    // 栅格索引
    float occupancy;                // 占据概率 [0, 1]
    int observation_count;          // 被观测次数
    float entropy;                  // Shannon熵值
    
    Voxel() : x(0), y(0), z(0), occupancy(0.5f), observation_count(0), entropy(1.0f) {}
    
    Voxel(int x_, int y_, int z_, float occ = 0.5f) 
        : x(x_), y(y_), z(z_), occupancy(occ), observation_count(0), entropy(1.0f) {}
    
    bool operator==(const Voxel& other) const {
        return x == other.x && y == other.y && z == other.z;
    }
};

/**
 * @struct VoxelHash
 * @brief 用于哈希表的体素键
 */
struct VoxelHash {
    size_t operator()(const Voxel& v) const {
        return std::hash<int>()(v.x) ^ (std::hash<int>()(v.y) << 1) ^ 
               (std::hash<int>()(v.z) << 2);
    }
};

/**
 * @struct VoxelKey
 * @brief 体素的简化键表示
 */
struct VoxelKey {
    int x, y, z;
    
    VoxelKey() : x(0), y(0), z(0) {}
    VoxelKey(int x_, int y_, int z_) : x(x_), y(y_), z(z_) {}
    
    bool operator==(const VoxelKey& other) const {
        return x == other.x && y == other.y && z == other.z;
    }
    
    bool operator<(const VoxelKey& other) const {
        if (x != other.x) return x < other.x;
        if (y != other.y) return y < other.y;
        return z < other.z;
    }
};

/**
 * @struct VoxelKeyHash
 * @brief VoxelKey的哈希函数
 */
struct VoxelKeyHash {
    size_t operator()(const VoxelKey& k) const {
        return std::hash<int>()(k.x) ^ (std::hash<int>()(k.y) << 1) ^ 
               (std::hash<int>()(k.z) << 2);
    }
};

/**
 * @struct Viewpoint
 * @brief 观测点信息
 */
struct Viewpoint {
    Eigen::Vector3f position;       // 位置 [x, y, z]
    float yaw;                      // 偏航角 (弧度)
    float pitch;                    // 俯仰角 (弧度)
    float roll;                     // 横滚角 (弧度)
    
    float energy_cost;              // 能耗成本 (Wh)
    float information_gain;         // 信息增益
    float combined_cost;            // 复合代价
    
    std::set<VoxelKey> visible_voxels;  // 可见体素集合
    
    Viewpoint() 
        : position(Eigen::Vector3f::Zero()), yaw(0), pitch(-M_PI/4), roll(0),
          energy_cost(0), information_gain(0), combined_cost(0) {}
    
    Viewpoint(const Eigen::Vector3f& pos, float y, float p = -M_PI/4, float r = 0)
        : position(pos), yaw(y), pitch(p), roll(r),
          energy_cost(0), information_gain(0), combined_cost(0) {}
};

/**
 * @enum VoxelState
 * @brief 体素状态枚举
 */
enum class VoxelState {
    UNKNOWN = 0,
    FREE = 1,
    OCCUPIED = 2
};

} // namespace nbv_planner

#endif // NBV_PLANNER_H