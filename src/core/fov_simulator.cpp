#include "nbv_planner/fov_simulator.h"
#include <cmath>
#include <octomap/OcTree.h>
#include <octomap/ColorOcTree.h>

namespace nbv_planner {

// 常量定义
constexpr float DEG_TO_RAD = M_PI / 180.0f;
constexpr float OCCUPANCY_THRESHOLD = 0.7f;  // 占据阈值

/**
 * @brief 构造函数：初始化 FOV 参数并预计算基础射线簇
 */
FOVSimulator::FOVSimulator(float fov_h, float fov_v, float max_range, int ray_density)
    : fov_h_(fov_h * DEG_TO_RAD),      // 角度转弧度
      fov_v_(fov_v * DEG_TO_RAD),
      max_range_(max_range),
      ray_density_(ray_density) {
    
    // 预计算基础射线簇（局部相机坐标系下）
    // 相机默认朝向：X 轴正方向（机头前方）
    // 水平角 θ ∈ [-FOV_h/2, FOV_h/2]，绕 Y 轴旋转
    // 垂直角 φ ∈ [-FOV_v/2, FOV_v/2]，绕 Z 轴旋转（实际上是绕新的 X 轴）
    
    float half_fov_h = fov_h_ / 2.0f;
    float half_fov_v = fov_v_ / 2.0f;
    
    // 根据 ray_density 计算采样步长（每弧度采样的射线数）
    // ray_density = 2 表示每 2 度采样一条射线
    float step_h = ray_density_ * DEG_TO_RAD;
    float step_v = ray_density_ * DEG_TO_RAD;
    
    // 双层循环生成射线簇
    for (float theta = -half_fov_h; theta <= half_fov_h + step_h * 0.5f; theta += step_h) {
        for (float phi = -half_fov_v; phi <= half_fov_v + step_v * 0.5f; phi += step_v) {
            // 球面坐标到笛卡尔坐标转换
            // 相机朝向 X 轴正方向
            // x = cos(φ) * cos(θ)
            // y = cos(φ) * sin(θ)
            // z = sin(φ)
            float cos_theta = std::cos(theta);
            float sin_theta = std::sin(theta);
            float cos_phi = std::cos(phi);
            float sin_phi = std::sin(phi);
            
            Eigen::Vector3f ray;
            ray.x() = cos_phi * cos_theta;
            ray.y() = cos_phi * sin_theta;
            ray.z() = sin_phi;
            
            // 归一化（理论上已经是单位向量，但为了数值稳定性）
            ray.normalize();
            
            // 存储到临时容器（稍后在 generate_fov_rays 中转换）
            // 这里我们直接存储到成员变量需要一个成员变量来存储基础射线
            // 但由于头文件中没有定义，我们需要在每次调用时计算
            // 为了性能，我们应该在构造函数中预计算并存储
            // 但头文件没有提供 base_rays_ 成员，所以我们只能在每次调用时计算
            // 或者我们可以修改头文件... 但任务要求不修改头文件
            // 所以我们在这里采用折中方案：在 generate_fov_rays 中计算
        }
    }
}

/**
 * @brief 创建旋转矩阵：将局部相机坐标系转换到世界坐标系
 * 
 * @param yaw  偏航角（绕 Z 轴旋转）
 * @param pitch 俯仰角（绕 Y 轴旋转）
 * @return Eigen::Matrix3f 旋转矩阵
 */
Eigen::Matrix3f FOVSimulator::create_rotation_matrix_(float yaw, float pitch) const {
    // 使用 Eigen 的旋转矩阵
    // 先绕 Y 轴旋转 pitch（俯仰），再绕 Z 轴旋转 yaw（偏航）
    // 注意：相机默认朝向 X 轴正方向
    
    float cos_yaw = std::cos(yaw);
    float sin_yaw = std::sin(yaw);
    float cos_pitch = std::cos(pitch);
    float sin_pitch = std::sin(pitch);
    
    // 绕 Y 轴旋转矩阵 (pitch)
    Eigen::Matrix3f R_pitch;
    R_pitch << cos_pitch,  0, sin_pitch,
               0,          1, 0,
               -sin_pitch,  0, cos_pitch;
    
    // 绕 Z 轴旋转矩阵 (yaw)
    Eigen::Matrix3f R_yaw;
    R_yaw << cos_yaw, -sin_yaw, 0,
             sin_yaw,  cos_yaw, 0,
             0,        0,       1;
    
    // 组合旋转：R = R_yaw * R_pitch
    // 先应用 pitch，再应用 yaw
    return R_yaw * R_pitch;
}

/**
 * @brief 生成 FOV 内的射线，获取可见体素集合
 * 
 * @param viewpoint 当前待评估的候选视点
 * @param octomap_mgr OctoMap 管理器
 * @return std::set<VoxelKey> 可见体素集合
 */
std::set<VoxelKey> FOVSimulator::generate_fov_rays(const Viewpoint& viewpoint,
                                                   const OctoMapManager& octomap_mgr) const {
    std::set<VoxelKey> visible_voxels;
    
    const auto& octree = octomap_mgr.getTree();
    if (!octree) {
        return visible_voxels;
    }
    
    // 创建旋转矩阵
    Eigen::Matrix3f R = create_rotation_matrix_(viewpoint.yaw, viewpoint.pitch);
    
    // 视点位置
    octomap::point3d origin(
        viewpoint.position.x(),
        viewpoint.position.y(),
        viewpoint.position.z()
    );
    
    float half_fov_h = fov_h_ / 2.0f;
    float half_fov_v = fov_v_ / 2.0f;
    
    // 根据 ray_density 计算采样步长
    float step_h = ray_density_ * DEG_TO_RAD;
    float step_v = ray_density_ * DEG_TO_RAD;
    
    // 遍历所有射线方向
    for (float theta = -half_fov_h; theta <= half_fov_h + step_h * 0.5f; theta += step_h) {
        for (float phi = -half_fov_v; phi <= half_fov_v + step_v * 0.5f; phi += step_v) {
            // 球面坐标到笛卡尔坐标转换（局部相机坐标系）
            float cos_theta = std::cos(theta);
            float sin_theta = std::sin(theta);
            float cos_phi = std::cos(phi);
            float sin_phi = std::sin(phi);
            
            Eigen::Vector3f local_ray;
            local_ray.x() = cos_phi * cos_theta;
            local_ray.y() = cos_phi * sin_theta;
            local_ray.z() = sin_phi;
            local_ray.normalize();
            
            // 转换到世界坐标系
            Eigen::Vector3f world_ray = R * local_ray;
            
            // 射线终点
            octomap::point3d end(
                origin.x() + world_ray.x() * max_range_,
                origin.y() + world_ray.y() * max_range_,
                origin.z() + world_ray.z() * max_range_
            );
            
            // 使用 OctoMap 的 computeRayKeys 进行射线追踪
            octomap::KeyRay key_ray;
            if (octree->computeRayKeys(origin, end, key_ray)) {
                // 遍历射线穿过的所有体素
                for (const auto& key : key_ray) {
                    VoxelKey voxel_key(key[0], key[1], key[2]);
                    
                    // 检查该体素是否已经被添加（去重）
                    if (visible_voxels.find(voxel_key) != visible_voxels.end()) {
                        continue;
                    }
                    
                    // 查询该体素的占据概率
                    octomap::OcTreeNode* node = octree->search(key);
                    float occupancy = 0.5f;  // 默认未知
                    
                    if (node) {
                        // 使用对数几率转换到概率
                        // logoddsToProbability 是 OctoMap 提供的自由函数
                        float logodds = node->getLogOdds();
                        occupancy = 1.0f / (1.0f + std::exp(-logodds));  // sigmoid 函数
                    }
                    
                    // 遮挡判断：如果遇到占据体素，停止当前射线的追踪
                    // 注意：我们只收集可见体素，所以占据体素本身也是可见的
                    // 但占据体素后面的体素被遮挡，不应该被收集
                    if (occupancy >= OCCUPANCY_THRESHOLD) {
                        // 这个体素是可见的（被看到了）
                        visible_voxels.insert(voxel_key);
                        // 后面的体素被遮挡，break
                        break;
                    } else {
                        // 空闲或未知体素也是可见的
                        visible_voxels.insert(voxel_key);
                        // 继续追踪
                    }
                }
            }
        }
    }
    
    return visible_voxels;
}

} // namespace nbv_planner
