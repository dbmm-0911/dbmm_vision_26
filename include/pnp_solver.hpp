#pragma once

#include <optional>

#include <opencv2/core.hpp>

#include "armor_pose_detector.hpp"

namespace ekf {

/// 相机标定、装甲板实际尺寸和位姿质量阈值。
struct PnPConfig {
    cv::Matx33d camera_matrix;
    cv::Vec<double, 5> distortion;
    double width_m;
    double height_m;
    double min_keypoint_confidence;
    double max_reprojection_error_px;
    double min_armor_area_px;
};

/// 在 OpenCV 相机光学坐标系下的位姿，tvec 的单位为米。
struct ArmorPose {
    cv::Vec3d rvec;
    cv::Vec3d tvec;
    double reprojection_error_px = 0.0;
    double confidence = 0.0;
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
    explicit PnPSolver(PnPConfig config);

    /// 角点顺序为左上、左下、右下、右上。结果未通过质量检查时返回空值。
    std::optional<ArmorObservation> solve(const ArmorDetection& detection) const;

private:
    PnPConfig config_;
};

}  // namespace ekf
