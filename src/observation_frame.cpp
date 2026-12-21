// 模块：观测坐标转换。把相机光学坐标系下的 PnP 位姿转换为 EKF 使用的观测。
#include "observation_frame.hpp"

#include <cmath>
#include <opencv2/core/quaternion.hpp>

namespace ekf {
namespace {

bool finite(const cv::Vec3d& position) {
    return std::isfinite(position[0]) && std::isfinite(position[1]) && std::isfinite(position[2]);
}

}  // namespace

ObservationFrame::ObservationFrame(CameraTransformConfig config) : config_(config) {}

std::optional<CameraTransform> ObservationFrame::camera_transform(const SimulatorFrame& frame) {
    if (!config_.use_synchronized_pose) {
        return CameraTransform{config_.fixed_optical_to_tracking, config_.fixed_translation_m,std::nullopt};
    }
    if (!frame.axis_origin || !frame.gimbal_pose || !frame.camera_pose) {
        return std::nullopt;
    }

    const cv::Vec3d axis(frame.axis_origin->position.data());
    const cv::Vec3d offset(frame.camera_pose->position.data());
    const auto& q = frame.gimbal_pose->orientation_wxyz;
    const double norm = cv::norm(cv::Vec4d(q.data()));
    if (!finite(axis) || !finite(offset) || !std::isfinite(norm) || norm == 0.0) {
        return std::nullopt;
    }
    // 以首个有效帧的云台轴心位置为原点，后续帧使用相对位移。
    if (!reference_origin_) {
        reference_origin_ = axis;
    }

    // 仿真第一人称模式发布的旋转就是相机旋转，安装偏移仍用原始云台坐标基表示。
    // 仿真器按 w、x、y、z 提供四元数。显式归一化后再按单位四元数计算旋转矩阵。
    const cv::Quatd gimbal(q[0] / norm, q[1] / norm, q[2] / norm, q[3] / norm);
    const cv::Matx33d published_to_tracking = gimbal.toRotMat3x3(cv::QUAT_ASSUME_UNIT);
    const cv::Matx33d raw_to_tracking = published_to_tracking * config_.raw_gimbal_to_published;
    // 旋转把光学坐标向量变到跟踪系。平移是相对轴心位移与旋转后的相机安装偏移之和。
    return CameraTransform{
        published_to_tracking * config_.optical_to_published_camera,
        axis - *reference_origin_ + raw_to_tracking * offset,
        axis - *reference_origin_,frame.muzzle_pose
            ? std::optional<cv::Vec3d>(axis-*reference_origin_+raw_to_tracking*cv::Vec3d(frame.muzzle_pose->position.data()))
            : std::nullopt,frame.actuator};
}

PlateMeasurement ObservationFrame::measurement(const ArmorObservation& observation,
                                                const CameraTransform& transform,
                                                const cv::Matx33d& plate_rotation) const {
    const cv::Vec3d center = transform.rotation * observation.pose.tvec + transform.origin;
    // PnP 模型的 +X 向右、+Y 向下，装甲板正面法向为 −Z。
    const cv::Vec3d normal = plate_rotation * cv::Vec3d(0, 0, -1);
    // 法向朝向相机时保留完整姿态。其水平投影足够大时才提供方位角供关联使用。
    std::optional<double> yaw;
    std::optional<cv::Matx33d> rotation;
    if (cv::checkRange(cv::Mat(plate_rotation, false)) &&
        normal.dot(transform.origin - center) > 0.0) {
        rotation = plate_rotation;
        if (std::hypot(normal[0], normal[1]) >= config_.min_normal_horizontal) {
            yaw = std::atan2(normal[1], normal[0]);
        }
    }
    // 中心与姿态独立保留。初始化质量分数结合检测与角点置信度，并随重投影误差增大而衰减。
    std::optional<cv::Matx33d> covariance;
    if(observation.pose.translation_covariance)covariance=transform.rotation * *observation.pose.translation_covariance * transform.rotation.t();
    std::optional<cv::Matx<double,6,6>> full;
    if(observation.pose.pose_covariance){cv::Matx<double,6,6> rotation=cv::Matx<double,6,6>::zeros();
        for(int block=0;block<2;++block)for(int r=0;r<3;++r)for(int c=0;c<3;++c)rotation(3*block+r,3*block+c)=transform.rotation(r,c);
        full=rotation * *observation.pose.pose_covariance * rotation.t();}
    return {center, yaw, observation.pose.confidence * observation.detection_confidence /
            (1.0 + observation.pose.reprojection_error_px), rotation,covariance,full};
}

PlateOutline outline(cv::Vec3d center, cv::Vec3d horizontal, cv::Vec3d vertical,
                     const PnPConfig& config) {
    horizontal *= config.width_m * 0.5;
    vertical *= config.height_m * 0.5;
    return {{center - horizontal - vertical, center - horizontal + vertical,
             center + horizontal + vertical, center + horizontal - vertical}, center};
}

}  // namespace ekf
