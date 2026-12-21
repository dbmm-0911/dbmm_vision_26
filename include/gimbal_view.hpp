#pragma once

#include "aim_reference.hpp"
#include <string_view>

namespace ekf {
cv::Mat preview_panel(const AimPreview& preview, std::string_view status, bool show_mpc = true);
cv::Mat gimbal_panel(const GimbalPlan* plan, const GimbalState& feedback,
                     double dt, std::string_view status,std::string_view fire_status="OFF");
}
