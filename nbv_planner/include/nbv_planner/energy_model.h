#ifndef ENERGY_MODEL_H
#define ENERGY_MODEL_H

#include <cmath>

namespace nbv_planner {

/**
 * @class EnergyModel
 * @brief 无人机能耗模型
 * 
 * 基于运动和悬停功率计算能耗
 */
class EnergyModel {
public:
    /**
     * @brief 构造函数
     * @param hover_power 悬停功率（瓦特）
     * @param cruise_speed 巡航速度（米/秒）
     * @param cruise_power_per_speed 巡航功率斜率（W/(m/s)）
     * @param battery_capacity 电池容量（瓦时）
     * @param max_speed 最大速度（米/秒）
     */
    EnergyModel(float hover_power = 500.0f,
               float cruise_speed = 5.0f,
               float cruise_power_per_speed = 100.0f,
               float battery_capacity = 15000.0f,
               float max_speed = 15.0f);
    
    /**
     * @brief 计算运动的能耗成本
     * @param distance 运动距离（米）
     * @param speed 速度（米/秒，nullptr则用巡航速度）
     * @return 能耗成本（Wh）
     */
    float get_movement_cost(float distance, float speed = -1.0f) const;
    
    /**
     * @brief 计算观测（悬停）的能耗成本
     * @param duration 观测时长（秒）
     * @return 能耗成本（Wh）
     */
    float get_observation_cost(float duration = 1.0f) const;
    
    /**
     * @brief 获取剩余能量百分比
     * @return 百分比 [0, 1]
     */
    float get_remaining_energy_percentage() const;
    
    /**
     * @brief 消耗能量
     * @param amount 消耗量（Wh）
     */
    void consume_energy(float amount);
    
    /**
     * @brief 重置能量
     */
    void reset_energy();
    
    // 访问器
    float battery_capacity() const { return battery_capacity_; }
    float current_energy() const { return current_energy_; }
    
private:
    float hover_power_;              // 悬停功率（W）
    float cruise_speed_;             // 巡航速度（m/s）
    float cruise_power_per_speed_;   // 巡航功率斜率（W/(m/s)）
    float battery_capacity_;         // 电池容量（Wh）
    float max_speed_;                // 最大速度（m/s）
    float current_energy_;           // 当前能量（Wh）
};

} // namespace nbv_planner

#endif // ENERGY_MODEL_H