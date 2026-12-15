#pragma once

#include "gimbal_mpc.hpp"
#include <string_view>

namespace ekf {
cv::Mat gimbal_panel(const GimbalPlan* plan, const GimbalState& feedback,
                     double dt, std::string_view status);
}
