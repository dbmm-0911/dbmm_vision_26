#pragma once

#include "armor_class.hpp"
#include "pnp_constraints.hpp"

#include <optional>

namespace ekf::outpost {

struct ObservationPrior {
    std::optional<double> mount_pitch;
    bool yaw_only_enabled;
    double pitch_sigma_rad;

    std::optional<YawConstraint> constraint(const cv::Matx33d& optical_from_level,
                                            bool yaw_support_allowed) const;
};

PnPNoiseFloors noise_floors(ArmorClass cls, PnPNoiseFloors vehicle, PnPNoiseFloors tower);

}  // namespace ekf::outpost
