#pragma once

#include "robot_tracker.hpp"
#include <opencv2/calib3d.hpp>
#include <cmath>
#include <random>
#include <string>

namespace ekf::experiment {

struct Scenario {
    std::string name;
    double position_sigma = 0.01;
    double rotation_sigma = 0;
    bool stop_move_stop = false;
    bool slow_motion = false;
    bool rotating = false;
    bool irregular = false;
    bool two_plates = false;
};

struct Truth { cv::Vec3d center, velocity; double yaw; };

inline Truth truth_at(const Scenario& scenario, double t, cv::Vec3d origin) {
    double displacement = 0, velocity = 0;
    if (scenario.stop_move_stop) {
        if (t >= 5 && t < 5.5) { const double u=t-5; displacement=0.4*u*u; velocity=0.8*u; }
        else if (t >= 5.5 && t < 8) { displacement=0.1+0.4*(t-5.5); velocity=0.4; }
        else if (t >= 8 && t < 8.5) { const double u=t-8; displacement=1.1+0.4*u-0.4*u*u; velocity=0.4-0.8*u; }
        else if (t >= 8.5) displacement=1.2;
    } else if (scenario.slow_motion) { displacement=0.08*t; velocity=0.08; }
    const cv::Vec3d direction(0.7,0.6,0.3);
    return {origin+direction*displacement,direction*velocity,scenario.rotating ? 0.5*t : 0};
}

class ObservationSource {
public:
    ObservationSource(TrackerConfig config, Scenario scenario, unsigned seed)
        : config_(config), scenario_(scenario), rng_(seed) {
        RobotTracker truth(config_);
        truth.initialize({{{4,0,0.3},0.0,1.0,std::nullopt}});
        origin_ = truth.center();
        plates_ = truth.plates();
    }
    cv::Vec3d origin() const { return origin_; }
    std::vector<PlateMeasurement> sample(double t, std::size_t slot=0) {
        const auto truth = truth_at(scenario_,t,origin_);
        const double c=std::cos(truth.yaw), s=std::sin(truth.yaw);
        const cv::Matx33d body(c,-s,0,s,c,0,0,0,1);
        auto position = truth.center+body*(plates_[slot].center-origin_);
        for (int axis=0; axis<3; ++axis) position[axis] += scenario_.position_sigma*noise_(rng_);
        cv::Matx33d rotation_error;
        const cv::Vec3d noise(scenario_.rotation_sigma*noise_(rng_),scenario_.rotation_sigma*noise_(rng_),scenario_.rotation_sigma*noise_(rng_));
        cv::Rodrigues(noise,rotation_error);
        return {{position,wrap_angle(truth.yaw+config_.slots[slot].azimuth),1.0,
                  rotation_error*body*plates_[slot].rotation}};
    }
private:
    TrackerConfig config_;
    Scenario scenario_;
    std::mt19937 rng_;
    std::normal_distribution<double> noise_{0,1};
    cv::Vec3d origin_;
    std::array<PredictedPlate,4> plates_;
};

}  // namespace ekf::experiment
