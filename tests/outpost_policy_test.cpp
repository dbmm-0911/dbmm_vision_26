#include "outpost/lifecycle.hpp"
#include "outpost/observation.hpp"
#include "outpost/phase_tracker.hpp"

#include <cmath>
#include <stdexcept>

namespace {
void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}
}

int main() {
    using namespace ekf;
    using enum ArmorClass;
    TrackPoolConfig cfg;
    cfg.confirm_hits = 3;
    const outpost::Lifecycle tower{Outpost, cfg}, car{Hero, cfg};
    check(tower.confirmed(1, 3) && !car.confirmed(1, 3), "nonconsecutive hits");
    check(tower.timeout(TrackLifecycle::Tentative) == cfg.tentative_timeout_s, "tentative timeout");
    check(tower.timeout(TrackLifecycle::Coasting) == cfg.outpost_coast_timeout_s &&
          car.timeout(TrackLifecycle::Coasting) == cfg.coast_timeout_s, "coast isolation");
    const double dt = cfg.tentative_timeout_s;
    check(tower.recoverable(false, false, 1, dt) &&
          !tower.recoverable(false, false, 1, std::nextafter(dt, 1.0)) &&
          !tower.recoverable(true, false, 1, dt) && !tower.recoverable(false, true, 1, dt) &&
          !tower.recoverable(false, false, 0, dt) && !car.recoverable(false, false, 1, dt),
          "recovery eligibility");
    check(!outpost::same_spawn_class(Outpost, Unknown) &&
          !outpost::same_spawn_class(Unknown, Outpost) &&
          outpost::same_spawn_class(Unknown, Hero), "spawn suppression leaked");
    check(tower.protect_plates(false, true) && !car.protect_plates(false, true), "plate protection");
    check(!tower.can_evict(Outpost, TrackLifecycle::Confirmed) &&
          tower.can_evict(Hero, TrackLifecycle::Confirmed) &&
          !car.can_evict(Outpost, TrackLifecycle::Tentative), "eviction protection");

    const auto rotation = cv::Matx33d::eye();
    outpost::ObservationPrior prior{std::nullopt, true, 0.13};
    check(!prior.constraint(rotation, true), "missing mount borrowed vehicle angle");
    prior.mount_pitch = -0.2;
    const auto yaw = prior.constraint(rotation, false);
    check(yaw && !yaw->refine_yaw && yaw->prefer_pitch_branch && yaw->mount_pitch == -0.2 &&
          yaw->pitch_prior_sigma_rad == 0.13, "pitch-only prior");
    const PnPNoiseFloors vehicle{0.003, 0.01}, special{0.010, 0.05};
    check(outpost::noise_floors(Unknown, vehicle, special).position_m == vehicle.position_m &&
          outpost::noise_floors(Outpost, vehicle, special).rotation_rad == special.rotation_rad,
          "observation noise isolation");

    TrackerConfig model{};
    model.slots = {{0, 0, 0, 0}, {0, 1, 0, 1e-3}};
    check(!outpost::PhaseTracker::has_asymmetric_heights(model), "height threshold inclusive");
    model.slots.back().height_offset = std::nextafter(1e-3, 1.0);
    check(outpost::PhaseTracker::has_asymmetric_heights(model), "height threshold exceeded");
}
