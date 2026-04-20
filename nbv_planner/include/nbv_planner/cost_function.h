#ifndef COST_FUNCTION_H
#define COST_FUNCTION_H

#include "nbv_planner.h"
#include "energy_model.h"

namespace nbv_planner {

/**
 * @class CostFunction
 * @brief 能耗-信息增益复合代价函数
 * 
 * cost = w_energy * norm_energy_cost - w_info * norm_info_gain + w_dist * norm_distance
 */
class CostFunction {
public:
    /**
     * @brief 构造函数
     * @param energy_weight 能耗权重
     * @param information_weight 信息增益权重（负相关）
     * @param distance_weight 距离权重
     * @param adaptive 是否自适应调整权重
     */
    CostFunction(float energy_weight = 0.4f,
                float information_weight = 0.4f,
                float distance_weight = 0.2f,
                bool adaptive = true);
    
    /**
     * @brief 计算总代价
     * @param viewpoint 目标观测点
     * @param current_pos 当前位置
     * @param energy_model 能耗模型
     * @param info_gain 信息增益
     * @param remaining_energy_percentage 剩余能量百分比
     * @return 总代价（越小越好）
     */
    float calculate_cost(Viewpoint& viewpoint,
                        const Eigen::Vector3f& current_pos,
                        const EnergyModel& energy_model,
                        float info_gain,
                        float remaining_energy_percentage = 1.0f);
    
    // 访问器
    float energy_weight() const { return energy_weight_; }
    float information_weight() const { return information_weight_; }
    float distance_weight() const { return distance_weight_; }
    
    void set_weights(float e, float i, float d) {
        energy_weight_ = e;
        information_weight_ = i;
        distance_weight_ = d;
    }
    
private:
    float energy_weight_;            // 能耗权重
    float information_weight_;       // 信息增益权重
    float distance_weight_;          // 距离权重
    bool adaptive_;                  // 自适应调整标志
    
    float max_energy_cost_;          // 用于归一化的最大能耗
    float max_distance_;             // 用于归一化的最大距离
};

} // namespace nbv_planner

#endif // COST_FUNCTION_H