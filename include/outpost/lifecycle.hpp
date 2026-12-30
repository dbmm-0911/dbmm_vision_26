#pragma once

#include "robot_tracker.hpp"
#include "track_pool_config.hpp"

namespace ekf::outpost {

// 保活和恢复只影响轨池，不能延长决策或控制超时。
struct Lifecycle {
    ArmorClass cls;
    const TrackPoolConfig& config;

    bool priority() const { return cls == ArmorClass::Outpost; }
    double timeout(TrackLifecycle state) const;
    bool confirmed(std::size_t consecutive, std::size_t total) const;
    bool recoverable(bool locked, bool primary, std::size_t missed, double dt) const;
    bool protect_primary() const { return priority() || config.protect_default_primary; }
    bool protect_plates(bool primary, bool locked) const;
    bool can_evict(ArmorClass victim, TrackLifecycle state) const;
};

bool recovery_candidate(const PlateMeasurement& obs);
bool same_spawn_class(ArmorClass protected_class, ArmorClass candidate);

}  // namespace ekf::outpost
