#include "energy_model.h"

namespace nbv_planner {

EnergyModel::EnergyModel(float hover_power,
                        float cruise_speed,
                        float cruise_power_per_speed,
                        float battery_capacity,
                        float max_speed)
    : hover_power_(hover_power),
      cruise_speed_(cruise_speed),
      cruise_power_per_speed_(cruise_power_per_speed),
      battery_capacity_(battery_capacity),
      max_speed_(max_speed),
      current_energy_(battery_capacity) {}

float EnergyModel::get_movement_cost(float distance, float speed) const {
    if (speed < 0) {
        speed = cruise_speed_;
    }
    
    speed = std::min(speed, max_speed_);
    
    float time = distance / std::max(speed, 0.1f);
    float power = cruise_power_per_speed_ * speed;
    float energy_cost = power * time / 3600.0f;  // 转换为Wh
    
    return energy_cost;
}

float EnergyModel::get_observation_cost(float duration) const {
    return hover_power_ * duration / 3600.0f;
}

float EnergyModel::get_remaining_energy_percentage() const {
    return current_energy_ / battery_capacity_;
}

void EnergyModel::consume_energy(float amount) {
    current_energy_ = std::max(0.0f, current_energy_ - amount);
}

void EnergyModel::reset_energy() {
    current_energy_ = battery_capacity_;
}

} // namespace nbv_planner