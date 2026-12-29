#pragma once

#include "app_config.hpp"

namespace ekf {

/// 跟踪坐标系下的装甲板四角与中心，供画面投影使用。
struct PlateOutline {
    std::array<cv::Vec3d, 4> corners;
    cv::Vec3d center;
};

/// 光学坐标系到跟踪坐标系的刚体变换。origin 为光心在跟踪坐标系中的位置。
struct CameraTransform {
    cv::Matx33d rotation;
    cv::Vec3d origin;
    std::optional<cv::Vec3d> pivot_origin;  // 同一跟踪系下的云台轴心，独立于相机安装杆臂。
    std::optional<cv::Vec3d> muzzle_origin;
    std::optional<GimbalMotion> motion;
    // 反馈使用云台自身视线，避免把相机安装角当成云台转角。
    std::optional<cv::Matx33d> gimbal_rotation;
    cv::Matx33d feedback_rotation() const { return gimbal_rotation.value_or(rotation); }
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
    std::optional<double> outpost_mount_pitch_;
    bool yaw_only_enabled_ = false;
    bool outpost_yaw_only_enabled_ = false;
    bool yaw_support_allowed_ = false;
    bool vehicle_pitch_prior_enabled_ = false;
    double vehicle_pitch_prior_sigma_rad_ = 0.22;
    double outpost_pitch_prior_sigma_rad_ = 0.12;
};

/// 将 PnP 位姿转换为跟踪坐标系下的观测，并保存同步坐标系的参考原点。
class ObservationFrame {
public:
    explicit ObservationFrame(CameraTransformConfig config);
    void reset() { reference_origin_.reset(); }

    /// 同步模式下，如果当前帧缺少有效位姿，返回空值。
    std::optional<CameraTransform> camera_transform(const CameraFrame& frame);
    /// plate_rotation 将装甲板局部坐标旋转到跟踪坐标系。
    PlateMeasurement measurement(const ArmorObservation& observation,
                                 const CameraTransform& transform,
                                 const cv::Matx33d& plate_rotation) const;

private:
    CameraTransformConfig config_;
    std::optional<cv::Vec3d> reference_origin_;
};

/// 用中心、板面水平与竖直方向、装甲板尺寸重建四角。
PlateOutline outline(cv::Vec3d center, cv::Vec3d horizontal, cv::Vec3d vertical, const PnPConfig& config);

}  // namespace ekf
