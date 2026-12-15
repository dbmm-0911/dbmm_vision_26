#pragma once

#include <Eigen/Core>
#include <array>
#include <cstddef>
#include <optional>
#include <vector>
#include <opencv2/core.hpp>
#include "stationary_detector.hpp"

namespace ekf {

constexpr int kStateSize = 17;
constexpr int kPositionSize = 3;
constexpr int kPlatePoseSize = 6;
using RobotState = Eigen::Matrix<double, kStateSize, 1>;
using RobotCovariance = Eigen::Matrix<double, kStateSize, kStateSize>;
using ObservationJacobian = Eigen::Matrix<double, kPlatePoseSize, kStateSize>;

/// 跟踪坐标系下的板中心、法向方位角和可选的 PnP 旋转。
struct PlateMeasurement {
    cv::Vec3d center;
    std::optional<double> yaw;
    double quality;
    std::optional<cv::Matx33d> rotation;
};

/// 装甲板固定安装参数。方位角和俯仰角均使用弧度。
struct PlateSlot {
    int group;
    double azimuth;
    double mount_pitch;
};

struct PredictedPlate {
    cv::Vec3d center;
    cv::Matx33d rotation;  // 列向量对应 PnP 模型的右、下、内侧方向。
    ObservationJacobian jacobian;

    cv::Vec3d outward_normal() const { return rotation * cv::Vec3d(0, 0, -1); }
};

struct PlateMatch {
    std::size_t observation;
    std::size_t slot;
};

struct TrackerConfig {
    std::array<PlateSlot, 4> slots;
    std::size_t initial_slot;
    cv::Vec3d geometry_mean;
    cv::Vec3d geometry_stddev;
    cv::Vec3d velocity_stddev;
    cv::Vec3d acceleration_stddev;
    cv::Vec2d yaw_rate_stddev;
    cv::Vec3d translation_jerk_density;
    double yaw_jerk_density;
    cv::Vec4d measurement_stddev;
    cv::Vec3d orientation_stddev;
    cv::Vec2d initial_tilt_stddev;
    cv::Vec2d tilt_noise_density;
    double tilt_rate_decay_seconds;
    double min_radius;
    double max_radius;
    StationaryConfig stationary;
};

double wrap_angle(double angle);
double mahalanobis_squared(const Eigen::VectorXd& innovation, const Eigen::MatrixXd& covariance);

/// 多个匹配共享一次滤波更新，按行堆叠各自的创新和观测雅可比。
struct JointObservation {
    // 实测减预测的差。位置分量使用米，可选的旋转向量使用弧度。
    Eigen::VectorXd innovation;
    Eigen::MatrixXd jacobian;
    Eigen::MatrixXd noise;
    // 联合创新协方差 S = H·P·Hᵀ + R，同时用于关联检验与计算增益。
    Eigen::MatrixXd covariance;
    bool has_orientation = false;
    std::vector<StationaryMeasurement> stationary_measurements;
};

/// 维护底盘运动状态与装甲板几何量，支持逐帧预测和多观测联合更新。
class RobotTracker {
public:
    explicit RobotTracker(TrackerConfig config);

    bool initialized() const { return height_group_.has_value(); }
    std::optional<PlateMatch> initialize(const std::vector<PlateMeasurement>& observations);
    void predict(double seconds);
    bool update(const JointObservation& joint);
    bool stationary() const { return stationary_detector_.stationary(); }
    std::size_t zero_motion_updates() const { return zero_motion_updates_; }

    /// 读取当前或向前外推指定秒数后的槽位预测，不改变滤波状态。调用前须初始化。
    std::array<PredictedPlate, 4> plates(double seconds = 0.0) const;
    /// 读取当前或向前外推指定秒数后的底盘中心，不改变滤波状态。
    cv::Vec3d center(double seconds = 0.0) const;
    /// 与 center(seconds) 同时刻的三维线速度，单位 m/s，不改变滤波状态。
    cv::Vec3d velocity(double seconds = 0.0) const;
    Eigen::MatrixXd covariance_for(const Eigen::MatrixXd& jacobian, const Eigen::MatrixXd& noise) const;
    Eigen::MatrixXd measurement_noise(int dimensions) const;
    JointObservation joint_observation(const std::vector<PlateMeasurement>& observations,
                                       const std::array<PredictedPlate, 4>& prediction,
                                       const std::vector<PlateMatch>& matches) const;
private:
    RobotCovariance transition(double seconds) const;
    RobotCovariance process_noise(double seconds) const;
    RobotState predicted_state(double seconds) const;
    void record_tilt_sample(bool has_orientation);
    PredictedPlate plate(const RobotState& state, std::size_t slot) const;
    bool valid_radii(const RobotState& state) const;
    bool correct(const JointObservation& joint);
    bool constrain_zero_motion();

    TrackerConfig config_;
    StationaryDetector stationary_detector_;
    double elapsed_seconds_ = 0;
    std::optional<double> last_constraint_seconds_;
    std::size_t zero_motion_updates_ = 0;
    RobotState state_ = RobotState::Zero();
    RobotCovariance covariance_ = RobotCovariance::Zero();
    std::optional<int> height_group_;
    // 顺序为俯仰、横滚，单位 rad/s。由姿态样本更新，并在无新姿态时随时间衰减。
    cv::Vec2d tilt_rate_{};
    std::optional<cv::Vec2d> last_tilt_sample_;
    double tilt_sample_age_ = 0.0;
};

}  // namespace ekf
