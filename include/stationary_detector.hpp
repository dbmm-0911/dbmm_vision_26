#pragma once

#include <opencv2/core.hpp>
#include <array>
#include <cstddef>
#include <deque>
#include <optional>
#include <span>

namespace ekf {

struct StationaryConfig {
    bool enabled = false;
    double window_seconds = 1.0;
    double enter_seconds = 0.2;
    double max_gap_seconds = 0.15;
    double enter_speed = 0.035;          // m/s，原始同槽位观测的窗口拟合速度。
    double exit_speed = 0.08;
    double enter_displacement = 0.02;    // m，窗口前/后各三分之一的均值之差。
    double exit_displacement = 0.04;     // m，最近观测均值相对进入静止时的固定锚点。
    double recent_seconds = 0.15;
    double exit_seconds = 0.05;
    double enter_angular_speed = 0.10;   // rad/s，完整姿态可用时检查旋转趋势。
    double exit_angular_speed = 0.20;
    double max_normalized_scatter = 2.5;
    double velocity_stddev = 0.02;       // 零速虚拟观测标准差，m/s。
    double acceleration_stddev = 0.08;   // 零加速度虚拟观测标准差，m/s²。
    double constraint_interval = 0.05;   // 最多 20 Hz 融合，不随图像帧率增加约束强度。
};

struct StationaryMeasurement {
    std::size_t slot;
    cv::Vec3d position;                 // 跟踪系下的原始板中心，不是 EKF 平滑后中心。
    std::optional<cv::Matx33d> rotation;
};

class StationaryDetector {
public:
    explicit StationaryDetector(StationaryConfig config = {}, cv::Vec3d observation_stddev = {0.03,0.03,0.03});
    void reset();
    void advance(double seconds);
    bool observe(double seconds, std::span<const StationaryMeasurement> measurements);
    bool stationary() const { return stationary_; }
    double observed_speed() const { return observed_speed_; }

private:
    struct Sample { double time; cv::Vec3d position; std::optional<cv::Matx33d> rotation; };
    struct Motion { double speed, displacement, angular_speed, scatter; cv::Vec3d mean, recent; };
    std::optional<Motion> motion(const std::deque<Sample>& samples) const;
    StationaryConfig config_;
    cv::Vec3d observation_stddev_;
    std::array<std::deque<Sample>,4> samples_;
    std::array<std::optional<cv::Vec3d>,4> anchors_;
    std::optional<double> stable_since_, moving_since_, last_observation_;
    double observed_speed_ = 0;
    bool stationary_ = false;
};

}  // namespace ekf
