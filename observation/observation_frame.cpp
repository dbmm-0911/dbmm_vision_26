// 模块：观测坐标转换。把相机光学坐标系下的 PnP 位姿转换为 EKF 使用的观测。
#include "observation_frame.hpp"

#include <algorithm>
#include <cmath>
#include <opencv2/calib3d.hpp>
#include <opencv2/core/quaternion.hpp>

namespace ekf {
namespace {

bool finite(const cv::Vec3d& position) {
    return std::isfinite(position[0]) && std::isfinite(position[1]) && std::isfinite(position[2]);
}

}  // namespace

PosePriors::PosePriors(const PnPConfig& config, const CameraTransform& camera,
                       const RobotTracker& tracker, double dt, bool predict,
                       std::optional<double> default_mount_pitch,
                       std::optional<double> outpost_mount_pitch)
    : PosePriors(config, camera,
                 std::array<PriorTrackerEntry, 1>{PriorTrackerEntry{&tracker, ArmorClass::Unknown}},
                 &tracker, dt, predict, default_mount_pitch, outpost_mount_pitch) {}

PosePriors::PosePriors(const PnPConfig& config, const CameraTransform& camera,
                       std::span<const PriorTrackerEntry> trackers,
                       const RobotTracker* yaw_support_tracker,
                       double dt, bool predict,
                       std::optional<double> default_mount_pitch,
                       std::optional<double> outpost_mount_pitch)
    : default_mount_pitch_(default_mount_pitch),
      outpost_mount_pitch_(outpost_mount_pitch),
      yaw_only_enabled_(config.yaw_only_enabled),
      outpost_yaw_only_enabled_(config.outpost_yaw_only_enabled),
      vehicle_pitch_prior_enabled_(config.vehicle_pitch_prior_enabled),
      vehicle_pitch_prior_sigma_rad_(config.vehicle_pitch_prior_sigma_rad),
      outpost_pitch_prior_sigma_rad_(config.outpost_pitch_prior_sigma_rad) {
    const auto inverse = camera.rotation.t();
    const bool has_support = yaw_support_tracker && yaw_support_tracker->initialized();
    yaw_support_allowed_ = (!config.yaw_support_from_tracker || has_support);
    if (cv::checkRange(cv::Mat(inverse, false))) {
        optical_from_level_ = (config.yaw_support_from_tracker && has_support)
            ? inverse * yaw_support_tracker->tilt_rotation() : inverse;
        if (has_support && !yaw_support_tracker->config().slots.empty()) {
            support_mount_pitch_ = yaw_support_tracker->config().slots.front().mount_pitch;
        }
    }
    if (!predict) return;
    candidates_.reserve(trackers.size() * kMaxSlots);
    for (const auto& entry : trackers) {
        if (!entry.tracker || !entry.tracker->initialized()) continue;
        for (const auto& plate : entry.tracker->plates(dt)) {
            const auto optical = inverse * (plate.center - camera.origin);
            if (optical[2] <= 0.1) continue;
            const auto pixel = config.project_optical(optical);
            if (!pixel) continue;
            Candidate candidate{};
            candidate.pixel = *pixel;
            candidate.translation = optical;
            cv::Rodrigues(inverse * plate.rotation, candidate.rotation);
            candidate.armor_class = entry.armor_class;
            candidates_.push_back(candidate);
        }
    }
}

std::optional<ArmorPose> PosePriors::nearest(const ArmorDetection& detection) const {
    if (candidates_.empty()) return std::nullopt;
    cv::Point2d center;
    for (auto point : detection.keypoints) center += cv::Point2d(point) * 0.25;
    double best = std::max(12., 0.5 * std::hypot(detection.box.width, detection.box.height));
    const Candidate* match = nullptr;
    for (const auto& candidate : candidates_) {
        if (candidate.armor_class != ArmorClass::Unknown &&
            detection.armor_class != ArmorClass::Unknown &&
            candidate.armor_class != detection.armor_class) {
            continue;
        }
        const double distance = cv::norm(candidate.pixel - center);
        if (distance < best) {
            best = distance;
            match = &candidate;
        }
    }
    if (!match) return std::nullopt;
    ArmorPose pose{};
    pose.tvec = match->translation;
    pose.rvec = match->rotation;
    return pose;
}

std::optional<YawConstraint> PosePriors::yaw_constraint(ArmorClass cls) const {
    if (!optical_from_level_) return std::nullopt;
    if (cls == ArmorClass::Outpost) {
        // 缺少 tracker_outpost 专用配置时不得借用普通车辆 +15° 倾角或强启前哨站拟合。
        if (!outpost_mount_pitch_) return std::nullopt;
        YawConstraint out{};
        out.optical_from_level = *optical_from_level_;
        out.mount_pitch = *outpost_mount_pitch_;
        out.prefer_pitch_branch = true;
        out.pitch_prior_sigma_rad = outpost_pitch_prior_sigma_rad_;
        out.refine_yaw = yaw_support_allowed_ && (yaw_only_enabled_ || outpost_yaw_only_enabled_);
        return out;
    }
    // 非前哨站目标：按配置独立决定是否启用软倾角选支先验与偏航精修。
    const bool refine_yaw = yaw_only_enabled_ && yaw_support_allowed_;
    const bool prefer_pitch = vehicle_pitch_prior_enabled_;
    if (!refine_yaw && !prefer_pitch) return std::nullopt;
    double mount_pitch = 15.0 * CV_PI / 180.0;
    if (cls != ArmorClass::Unknown && default_mount_pitch_) {
        mount_pitch = *default_mount_pitch_;
    } else if (support_mount_pitch_) {
        mount_pitch = *support_mount_pitch_;
    } else if (default_mount_pitch_) {
        mount_pitch = *default_mount_pitch_;
    }
    YawConstraint out{};
    out.optical_from_level = *optical_from_level_;
    out.mount_pitch = mount_pitch;
    out.prefer_pitch_branch = prefer_pitch;
    out.pitch_prior_sigma_rad = vehicle_pitch_prior_sigma_rad_;
    out.refine_yaw = refine_yaw;
    return out;
}

ObservationFrame::ObservationFrame(CameraTransformConfig config) : config_(config) {}

std::optional<CameraTransform> ObservationFrame::camera_transform(const CameraFrame& frame) {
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
