#pragma once

#include "camera_frame.hpp"

namespace ekf {

// OpenCV 光学系（右、下、前）到机械系（前、左、上）的坐标轴换算。
inline const cv::Matx33d kOpticalToForwardLeftUp{0,0,1, -1,0,0, 0,-1,0};

/// 相机外参配置，支持串口同步位姿与固定外参两种模式。
struct CameraTransformConfig {
    bool use_synchronized_pose;
    cv::Matx33d optical_to_gimbal;
    cv::Vec3d camera_offset_m;
    double min_normal_horizontal;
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

// 每条视频流独立持有首个有效同步帧的参考原点。
class CameraCoordinates {
public:
    explicit CameraCoordinates(CameraTransformConfig config) : config_(config) {}
    void reset() { reference_origin_.reset(); }
    std::optional<CameraTransform> camera_transform(const CameraFrame& frame);

private:
    CameraTransformConfig config_;
    std::optional<cv::Vec3d> reference_origin_;
};

}  // namespace ekf
