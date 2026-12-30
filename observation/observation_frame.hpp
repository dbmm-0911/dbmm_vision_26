#pragma once

#include "camera_transform.hpp"
#include "pnp_solver.hpp"
#include "prior_tracker_entry.hpp"
#include "robot_tracker.hpp"
#include "outpost/observation.hpp"

namespace ekf {

/// 跟踪坐标系下的装甲板四角与中心，供画面投影使用。
struct PlateOutline {
    std::array<cv::Vec3d, 4> corners;
    cv::Vec3d center;
};

/// 一帧内共享的姿态先验。支持多目标按类别隔离投影先验，只保留候选中心、平移和旋转。
class PosePriors {
public:
    PosePriors(const PnPConfig& config, const CameraTransform& camera,
               const RobotTracker& tracker, double dt, bool predict,
               std::optional<double> default_mount_pitch = std::nullopt,
               std::optional<double> outpost_mount_pitch = std::nullopt);
    PosePriors(const PnPConfig& config, const CameraTransform& camera,
               std::span<const PriorTrackerEntry> trackers,
               const RobotTracker* yaw_support_tracker,
               double dt, bool predict,
               std::optional<double> default_mount_pitch = std::nullopt,
               std::optional<double> outpost_mount_pitch = std::nullopt);
    std::optional<ArmorPose> nearest(const ArmorDetection& detection) const;
    std::optional<YawConstraint> yaw_constraint(ArmorClass cls = ArmorClass::Unknown) const;

private:
    struct Candidate {
        cv::Point2d pixel;
        cv::Vec3d translation;
        cv::Vec3d rotation;
        ArmorClass armor_class = ArmorClass::Unknown;
    };
    std::vector<Candidate> candidates_;
    std::optional<cv::Matx33d> optical_from_level_;
    std::optional<double> support_mount_pitch_;
    std::optional<double> default_mount_pitch_;
    outpost::ObservationPrior outpost_prior_;
    bool yaw_only_enabled_ = false;
    bool yaw_support_allowed_ = false;
    bool vehicle_pitch_prior_enabled_ = false;
    double vehicle_pitch_prior_sigma_rad_ = 0.22;
};

/// 将 PnP 位姿转换为跟踪坐标系下的观测，并保存同步坐标系的参考原点。
class ObservationFrame {
public:
    explicit ObservationFrame(CameraTransformConfig config);
    void reset() { coordinates_.reset(); }

    /// 同步模式下，如果当前帧缺少有效位姿，返回空值。
    std::optional<CameraTransform> camera_transform(const CameraFrame& frame);
    /// plate_rotation 将装甲板局部坐标旋转到跟踪坐标系。
    PlateMeasurement measurement(const ArmorObservation& observation,
                                 const CameraTransform& transform,
                                 const cv::Matx33d& plate_rotation) const;

private:
    CameraCoordinates coordinates_;
    double min_normal_horizontal_;
};

/// 用中心、板面水平与竖直方向、装甲板尺寸重建四角。
PlateOutline outline(cv::Vec3d center, cv::Vec3d horizontal, cv::Vec3d vertical, const PnPConfig& config);

}  // namespace ekf
