#pragma once

#include <opencv2/core.hpp>

namespace ekf {

// Known support-plane tilt; yaw is about its +Z, not the optical Y axis.
struct YawConstraint {
    cv::Matx33d optical_from_level=cv::Matx33d::eye();
    double mount_pitch=15*CV_PI/180;
    double half_range=CV_PI/2;
    bool prefer_pitch_branch=false;
    bool refine_yaw=true;
    double pitch_prior_sigma_rad=0.12;
};

struct PnPNoiseFloors {
    double position_m;
    double rotation_rad;
};

}  // namespace ekf
