#pragma once

#include "armor_class.hpp"
#include <Eigen/Core>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>
#include <opencv2/core.hpp>

namespace ekf {

constexpr int kStateSize = 17;
constexpr int kPositionSize = 3;
constexpr int kPlatePoseSize = 6;
constexpr std::size_t kMaxSlots = 4;
using RobotState = Eigen::Matrix<double, kStateSize, 1>;
using RobotCovariance = Eigen::Matrix<double, kStateSize, kStateSize>;
using ObservationJacobian = Eigen::Matrix<double, kPlatePoseSize, kStateSize>;

/// 跟踪坐标系下的板中心、法向方位角和可选的 PnP 旋转。
struct PlateMeasurement {
    cv::Vec3d center;
    std::optional<double> yaw;
    double quality;
    std::optional<cv::Matx33d> rotation;
    std::optional<cv::Matx33d> position_covariance;
    std::optional<cv::Matx<double,6,6>> pose_covariance;
    ArmorClass armor_class = ArmorClass::Unknown;
    float class_confidence = 0.0F;
};

/// 装甲板固定安装参数。方位角和俯仰角均使用弧度，height_offset 为相对中心高度偏移（米）。
struct PlateSlot {
    int group;
    double azimuth;
    double mount_pitch;
    double height_offset = 0.0;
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
    std::vector<PlateSlot> slots;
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
    double divergence_yaw_rate = 12.0;
};

double wrap_angle(double angle);
double mahalanobis_squared(const Eigen::VectorXd& innovation, const Eigen::MatrixXd& covariance);

// Pure model entry points used by the filter and independent numerical audits.
RobotCovariance robot_transition(double seconds);
RobotCovariance robot_process_noise(const TrackerConfig& config, double seconds);
PredictedPlate robot_plate_model(const TrackerConfig& config, const RobotState& state,
                                int reference_height_group, std::size_t slot);

/// 多个匹配共享一次滤波更新，按行堆叠各自的创新和观测雅可比。
struct JointObservation {
    // 实测减预测的差。位置分量使用米，可选的旋转向量使用弧度。
    Eigen::VectorXd innovation;
    Eigen::MatrixXd jacobian;
    Eigen::MatrixXd noise;
    // 联合创新协方差 S = H·P·Hᵀ + R，同时用于关联检验与计算增益。
    Eigen::MatrixXd covariance;
    bool has_orientation = false;
    bool geometry_observable = false; // full poses on nonparallel slots from both geometry groups
};

struct TrackerSnapshot {
    RobotState state;
    RobotCovariance covariance;
    int height_group;
    cv::Vec2d tilt_rate; // diagnostic only; excluded from the 17-state predictor
    std::uint64_t timestamp_ns = 0; // Assigned by predictAt; plain snapshot() has no clock binding.
};

/// 维护底盘运动状态与装甲板几何量，支持逐帧预测和多观测联合更新。
class RobotTracker {
public:
    explicit RobotTracker(TrackerConfig config);

    bool initialized() const { return height_group_.has_value(); }
    std::size_t slot_count() const { return config_.slots.size(); }
    const TrackerConfig& config() const { return config_; }
    cv::Matx33d tilt_rotation() const;
    std::optional<TrackerSnapshot> snapshot() const {
        if (!initialized()) return std::nullopt;
        return TrackerSnapshot{state_, covariance_, *height_group_, tilt_rate_};
    }
    // Absolute-time, non-mutating query. Both arguments use the same Unix clock domain.
    TrackerSnapshot predictAt(std::uint64_t state_timestamp_ns, std::uint64_t query_timestamp_ns) const;
    std::optional<PlateMatch> initialize(
        const std::vector<PlateMeasurement>& observations,
        std::optional<std::size_t> initial_slot_override = std::nullopt,
        std::optional<std::size_t> seed_observation_override = std::nullopt);
    void predict(double seconds);
    bool update(const JointObservation& joint);
    // Call once after association. Invalidates a divergent posterior before publication.
    const char* reset_if_divergent(const std::vector<PlateMeasurement>& observations,
                                   bool matched, double dt);

    /// 读取当前或向前外推指定秒数后的槽位预测，不改变滤波状态。调用前须初始化。
    // Conditional forecast with a stationary chassis center. Leaves the live EKF untouched.
    RobotTracker stationary_center_forecast() const;
    /// 返回限制仅瞄准单个原始槽位（保留原始槽位编号）的只读跟踪视图，用于错高前哨站锁相前防误跳。
    RobotTracker single_slot_view(std::size_t slot_index) const;
    std::optional<std::size_t> restricted_slot() const { return restricted_slot_; }
    PredictedPlate predicted_plate(std::size_t slot, double seconds) const;
    cv::Vec3d predicted_plate_normal(std::size_t slot, double seconds) const;
    cv::Vec3d predicted_plate_center(std::size_t slot, double seconds) const;
    std::vector<PredictedPlate> plates(double seconds = 0.0) const;
    /// 读取当前或向前外推指定秒数后的底盘中心，不改变滤波状态。
    cv::Vec3d center(double seconds = 0.0) const;
    /// 与 center(seconds) 同时刻的三维线速度，单位 m/s，不改变滤波状态。
    cv::Vec3d velocity(double seconds = 0.0) const;
    Eigen::MatrixXd covariance_for(const Eigen::MatrixXd& jacobian, const Eigen::MatrixXd& noise) const;
    Eigen::MatrixXd measurement_noise(int dimensions) const;
    JointObservation joint_observation(const std::vector<PlateMeasurement>& observations,
                                       std::span<const PredictedPlate> prediction,
                                       const std::vector<PlateMatch>& matches) const;
private:
    RobotCovariance transition(double seconds) const;
    RobotCovariance process_noise(double seconds) const;
    RobotState predicted_state(double seconds) const;
    void record_tilt_sample(bool has_orientation);
    PredictedPlate plate(const RobotState& state, std::size_t slot) const;
    bool valid_radii(const RobotState& state) const;

    TrackerConfig config_;
    RobotState state_ = RobotState::Zero();
    RobotCovariance covariance_ = RobotCovariance::Zero();
    std::optional<int> height_group_;
    // Diagnostic tilt rates only; not an unmodelled input to the 17-state EKF.
    cv::Vec2d tilt_rate_{};
    std::optional<cv::Vec2d> last_tilt_sample_;
    double tilt_sample_age_ = 0.0;
    double excessive_rate_seconds_ = 0.0;
    double rejected_seconds_ = 0.0;
    std::optional<std::size_t> restricted_slot_;
};

}  // namespace ekf
