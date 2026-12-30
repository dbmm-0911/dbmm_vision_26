#include "camera_transform.hpp"

#include <cmath>
#include <opencv2/core/quaternion.hpp>

namespace ekf {
namespace {

bool finite(const cv::Vec3d& position) {
    return std::isfinite(position[0]) && std::isfinite(position[1]) && std::isfinite(position[2]);
}

}  // namespace

std::optional<CameraTransform> CameraCoordinates::camera_transform(const CameraFrame& frame) {
    if (!config_.use_synchronized_pose) {
        return CameraTransform{config_.optical_to_gimbal, config_.camera_offset_m,
                               std::nullopt, std::nullopt, std::nullopt, kOpticalToForwardLeftUp};
    }
    if (!frame.axis_origin || !frame.gimbal_pose) {
        return std::nullopt;
    }

    const cv::Vec3d axis(frame.axis_origin->position.data());
    const auto& q = frame.gimbal_pose->orientation_wxyz;
    const double norm = cv::norm(cv::Vec4d(q.data()));
    if (!finite(axis) || !std::isfinite(norm) || norm == 0.0) {
        return std::nullopt;
    }
    // 以首个有效帧的云台轴心位置为原点，后续帧使用相对位移。
    if (!reference_origin_) {
        reference_origin_ = axis;
    }

    const cv::Quatd gimbal(q[0] / norm, q[1] / norm, q[2] / norm, q[3] / norm);
    const auto rotation = gimbal.toRotMat3x3(cv::QUAT_ASSUME_UNIT);
    const auto pivot = axis - *reference_origin_;
    return CameraTransform{
        rotation * config_.optical_to_gimbal,
        pivot + rotation * config_.camera_offset_m,
        pivot, frame.muzzle_pose
            ? std::optional<cv::Vec3d>(pivot + rotation * cv::Vec3d(frame.muzzle_pose->position.data()))
            : std::nullopt,
        frame.motion, rotation * kOpticalToForwardLeftUp};
}

}  // namespace ekf
