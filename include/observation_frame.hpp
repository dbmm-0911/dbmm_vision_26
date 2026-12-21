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
    std::optional<GimbalTelemetry> actuator;
};

/// 将 PnP 位姿转换为跟踪坐标系下的观测，并保存同步坐标系的参考原点。
class ObservationFrame {
public:
    explicit ObservationFrame(CameraTransformConfig config);

    /// 同步模式下，如果当前帧缺少有效位姿，返回空值。
    std::optional<CameraTransform> camera_transform(const SimulatorFrame& frame);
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
