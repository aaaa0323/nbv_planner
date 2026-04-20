#include "cost_function.h"
#include <cmath>

namespace nbv_planner {

CostFunction::CostFunction(float energy_weight,
                          float information_weight,
                          float distance_weight,
                          bool adaptive)
    : energy_weight_(energy_weight),
      information_weight_(information_weight),
      distance_weight_(distance_weight),
      adaptive_(adaptive),
      max_energy_cost_(100.0f),
      max_distance_(50.0f) {}

float CostFunction::calculate_cost(Viewpoint& viewpoint,
                                   const Eigen::Vector3f& current_pos,
                                   const EnergyModel& energy_model,
                                   float info_gain,
                                   float remaining_energy_percentage) {
    
    // 计算运动能耗
    float distance = (viewpoint.position - current_pos).norm();
    float energy_cost = energy_model.get_movement_cost(distance) + 
                       energy_model.get_observation_cost();
    
    // 归一化
    float norm_energy_cost = std::min(energy_cost / max_energy_cost_, 1.0f);
    float norm_info_gain = std::min(info_gain / 100.0f, 1.0f);
    float norm_distance = std::min(distance / max_distance_, 1.0f);
    
    // 自适应权重调整
    float w_energy = energy_weight_;
    float w_info = information_weight_;
    float w_dist = distance_weight_;
    
    if (adaptive_ && remaining_energy_percentage < 0.3f) {
        // 能量即将耗尽，降低信息增益权重
        w_info *= 0.5f;
        w_energy *= 1.5f;
    }
    
    // 标准化权重
    float weight_sum = w_energy + w_info + w_dist;
    w_energy /= weight_sum;
    w_info /= weight_sum;
    w_dist /= weight_sum;
    
    // 复合代价
    float cost = w_energy * norm_energy_cost - 
                w_info * norm_info_gain + 
                w_dist * norm_distance;
    
    viewpoint.energy_cost = energy_cost;
    viewpoint.combined_cost = cost;
    
    return cost;
}

} // namespace nbv_planner