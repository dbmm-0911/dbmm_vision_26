#include "outpost/lifecycle.hpp"

#include <algorithm>

namespace ekf::outpost {

double Lifecycle::timeout(TrackLifecycle state) const {
    if (state == TrackLifecycle::Tentative) return config.tentative_timeout_s;
    return priority() ? std::max(config.coast_timeout_s, config.outpost_coast_timeout_s)
                      : config.coast_timeout_s;
}

bool Lifecycle::confirmed(std::size_t consecutive, std::size_t total) const {
    return consecutive >= config.confirm_hits || (priority() && total >= config.confirm_hits);
}

bool Lifecycle::recoverable(bool locked, bool primary, std::size_t missed, double dt) const {
    return priority() && !locked && !primary && missed > 0 && dt <= config.tentative_timeout_s;
}

bool Lifecycle::protect_plates(bool primary, bool locked) const {
    return priority() ? primary || locked : config.protect_default_primary && primary;
}

bool Lifecycle::can_evict(ArmorClass victim, TrackLifecycle state) const {
    const bool confirmed = state == TrackLifecycle::Confirmed;
    if (priority()) return !(confirmed && victim == ArmorClass::Outpost);
    return !confirmed && victim != ArmorClass::Outpost;
}

bool recovery_candidate(const PlateMeasurement& obs) {
    return obs.armor_class == ArmorClass::Outpost && (obs.rotation || obs.yaw);
}

bool same_spawn_class(ArmorClass protected_class, ArmorClass candidate) {
    // Unknown 只能与普通目标共享防重轨范围。
    if (protected_class == ArmorClass::Outpost || candidate == ArmorClass::Outpost)
        return protected_class == candidate;
    return protected_class == ArmorClass::Unknown || candidate == ArmorClass::Unknown ||
           protected_class == candidate;
}

}  // namespace ekf::outpost
