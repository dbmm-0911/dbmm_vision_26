#include "outpost/phase_tracker.hpp"

#include <array>
#include <cmath>
#include <stdexcept>

namespace {
void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

void check_empty(ekf::outpost::PhaseTracker& phases) {
    const auto rejects = [](auto call) {
        try { call(); } catch (const std::logic_error&) { return true; }
        return false;
    };
    check(phases.empty() && rejects([&] { phases.best(); }) &&
          rejects([&] { phases.select_for_frame(); }) && rejects([&] { phases.control_tracker(); }),
          "empty phase access");
}
}

int main() {
    using namespace ekf;
    outpost::PhaseTracker phases;
    check_empty(phases);

    TrackerConfig model{};
    const double step = 2 * CV_PI / 3;
    model.slots = {{0, 0, 0, -0.102}, {0, step, 0, 0.102}, {0, -step, 0, 0}};
    model.geometry_mean = {0.275, 0, 0};
    model.geometry_stddev = {0.01, 0.005, 0.005};
    model.velocity_stddev = model.acceleration_stddev = {0.02, 0.02, 0.02};
    model.measurement_stddev = {0.01, 0.01, 0.01, 0.05};
    model.orientation_stddev = {0.05, 0.05, 0.05};
    model.initial_tilt_stddev = {0.01, 0.01};
    model.tilt_rate_decay_seconds = 0.25;
    model.min_radius = 0.2;
    model.max_radius = 0.35;
    AssociationConfig gate{};
    gate.chi_square_limits.fill(16);
    gate.yaw_gate = CV_PI / 4;
    gate.min_view_cosine = 0.2;
    gate.unmatched_observation_cost = 12;
    gate.min_single_likelihood_ratio = 3;
    const PlateAssociation association(gate);

    // 相邻两板均可见。低板到高板的高度差唯一，错误相位预测的高度差均为负。
    const auto plate = [](double yaw, double height) {
        PlateMeasurement m{};
        m.center = {3 + 0.275 * std::cos(yaw), 0.275 * std::sin(yaw), height};
        m.yaw = yaw;
        m.quality = 1;
        m.armor_class = ArmorClass::Outpost;
        return m;
    };
    const cv::Vec3d camera{0, 0, 0};
    const std::array<std::size_t, 1> indices{7};
    phases.initialize(model, association, {plate(step, -0.102)}, indices, 0, camera);
    check(phases.size() == 3, "expected three phases");
    const auto& seed = phases.select_for_frame();
    const auto view = phases.control_tracker();
    check(view.slot_count() == 3 && view.restricted_slot() == seed.last_slot &&
          seed.last_matches.at(0).observation == 7, "seed view or observation remap");
    const auto gap = phases.advance(association, {}, {}, camera, 0.01);
    check(!gap.any_matched && !gap.divergence && phases.size() == 3, "gap pruned a hypothesis");
    phases.select_for_frame();
    for (int hit = 1; hit <= 6; ++hit) {
        const auto result = phases.advance(association, {plate(-step, 0.102)}, indices, camera, 0.01);
        check(result.any_matched && !result.divergence, "lost the visible high plate");
        const auto& best = phases.select_for_frame();
        check(best.initial_slot == 0 && best.last_slot == 1, "incorrect phase");
        if (hit < 5) {
            check(phases.size() == 3 && phases.control_tracker().restricted_slot() == 1,
                  "early pruning or stale control slot");
        } else {
            check(phases.size() == 1 && !phases.control_tracker().restricted_slot(),
                  "phase failed to lock or unlock control");
        }
    }
    phases.reset();
    check_empty(phases);
}
