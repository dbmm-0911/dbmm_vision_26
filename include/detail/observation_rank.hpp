#pragma once

#include "robot_tracker.hpp"

#include <algorithm>
#include <tuple>

namespace ekf::detail {

// 统一、严格传递且对任意输入排列完全不变的全序优先级键：
// 同一评分规则同时决定目标类别与初始化种子观测，并在完全同分时以几何坐标确定性打破平局。
inline auto observation_rank_key(const PlateMeasurement& obs) {
    const bool known = obs.armor_class != ArmorClass::Unknown;
    const bool full = obs.rotation.has_value();
    const double cls_conf = known ? std::clamp(static_cast<double>(obs.class_confidence), 0.0, 1.0) : 0.0;
    const double score = obs.quality * (known ? (0.5 + cls_conf) : 1.0);
    const double neg_dist = -cv::norm(obs.center);
    return std::tuple<bool, bool, double, double, double, int, double, double, double, double>{
        known, full, score, cls_conf, obs.quality, static_cast<int>(obs.armor_class),
        neg_dist, obs.center[0], obs.center[1], obs.center[2]};
}

}  // namespace ekf::detail
