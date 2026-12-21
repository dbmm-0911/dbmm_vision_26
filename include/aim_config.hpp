#pragma once
#include <opencv2/core.hpp>
namespace ekf {
struct AimConfig {
    bool plate_tracking = true;
    bool ballistic = true;
    double projectile_speed = 25;
    double gravity = 9.81;
    double max_flight_seconds = 3;
    double intercept_tolerance_m = 0.001;
    double min_view_cosine = 0.15;
    double switch_penalty_m = 0.08;
};
struct ActuatorConfig {
    bool enabled = true;
    bool require_kinematics=false;
    cv::Vec2d angle_gain{50,50};
    cv::Vec2d rate_time_constant{.02,.02};
    double input_delay_seconds=.03;
};
}
