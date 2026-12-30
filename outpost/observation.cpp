#include "outpost/observation.hpp"

namespace ekf::outpost {

std::optional<YawConstraint> ObservationPrior::constraint(const cv::Matx33d& optical_from_level,
                                                          bool yaw_support_allowed) const {
    // 缺少专项模型时不能借用车辆安装角。
    if (!mount_pitch) return std::nullopt;
    YawConstraint out{};
    out.optical_from_level = optical_from_level;
    out.mount_pitch = *mount_pitch;
    out.prefer_pitch_branch = true;
    out.pitch_prior_sigma_rad = pitch_sigma_rad;
    out.refine_yaw = yaw_support_allowed && yaw_only_enabled;
    return out;
}

PnPNoiseFloors noise_floors(ArmorClass cls, PnPNoiseFloors vehicle, PnPNoiseFloors tower) {
    return cls == ArmorClass::Outpost ? tower : vehicle;
}

}  // namespace ekf::outpost
