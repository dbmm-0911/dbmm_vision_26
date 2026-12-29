#pragma once

#include <optional>

#include <opencv2/core.hpp>

#include "armor_pose_detector.hpp"

namespace ekf {

/// 相机标定、灯条检测端点的物理尺寸和位姿质量阈值。
struct PnPConfig {
    cv::Matx33d camera_matrix;
    cv::Vec<double, 5> distortion;
    double width_m;
    double height_m;
    double min_keypoint_confidence;
    double max_reprojection_error_px;
    double min_armor_area_px;
    bool yaw_only_enabled=false;
    bool outpost_yaw_only_enabled=true;
    bool yaw_support_from_tracker=false;
    bool vehicle_pitch_prior_enabled=false;
    double vehicle_pitch_prior_sigma_rad=0.22;
    double outpost_pitch_prior_sigma_rad=0.12;
    double position_noise_floor_m=0.003;
    double rotation_noise_floor_rad=0.01;
    double outpost_position_noise_floor_m=0.010;
    double outpost_rotation_noise_floor_rad=0.05;

    // 输出原始图像像素，统一应用 k1、k2、p1、p2、k3。光学系点使用默认外参。
    void project(cv::InputArray points, cv::OutputArray pixels,
                 cv::Vec3d rvec = {}, cv::Vec3d tvec = {}) const;
    std::optional<cv::Point2d> project_optical(const cv::Vec3d& point) const;
};

// Known support-plane tilt; yaw is about its +Z, not the optical Y axis.
struct YawConstraint {
    cv::Matx33d optical_from_level=cv::Matx33d::eye();
    double mount_pitch=15*CV_PI/180;
    double half_range=CV_PI/2;
    bool prefer_pitch_branch=false;
    bool refine_yaw=true;
    double pitch_prior_sigma_rad=0.12;
};
struct YawFit {
    cv::Vec3d rvec;
    double yaw=0, rms_px=0;
    bool boundary=false;
};
std::optional<YawFit> fit_plate_yaw(const ArmorDetection& detection,
    const std::array<cv::Point3f,4>& points,const cv::Vec3d& translation,
    const PnPConfig& config,const YawConstraint& constraint,double yaw_seed);

/// 在 OpenCV 相机光学坐标系下的位姿，tvec 的单位为米。
struct ArmorPose {
    cv::Vec3d rvec;
    cv::Vec3d tvec;
    double reprojection_error_px = 0.0;
    double confidence = 0.0;
    bool yaw_refined=false;
    double unconstrained_reprojection_px=0;
    std::string yaw_refinement_status="disabled";
    std::optional<cv::Matx33d> translation_covariance;
    std::optional<cv::Matx<double,6,6>> pose_covariance; // [translation, left rotation tangent], optical frame
};

struct ArmorObservation {
    std::array<cv::Point2f, 4> image_corners{};
    std::array<float, 4> keypoint_confidence{};
    float detection_confidence = 0.0F;
    ArmorPose pose;
};

/// 由原图角点解算装甲板在相机光学坐标系中的位姿。
class PnPSolver {
public:
    explicit PnPSolver(PnPConfig config,
        std::optional<std::array<cv::Point3f, 4>> object_points = std::nullopt);

    /// 角点顺序为左上、左下、右下、右上。结果未通过质量检查时返回空值。
    std::optional<ArmorObservation> solve(const ArmorDetection& detection,std::optional<ArmorPose> prior=std::nullopt,
        std::optional<YawConstraint> yaw_constraint=std::nullopt) const;

private:
    PnPConfig config_;
    std::array<cv::Point3f, 4> object_points_;
};

}  // namespace ekf
