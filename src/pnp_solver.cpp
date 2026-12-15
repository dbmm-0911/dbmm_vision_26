// 模块：PnP 位姿估计。由四个图像角点和已知尺寸的平面矩形求旋转与平移。
#include "pnp_solver.hpp"

#include <algorithm>
#include <cmath>
#include <vector>

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>

namespace ekf {
PnPSolver::PnPSolver(PnPConfig config) : config_(config) {}

std::optional<ArmorObservation> PnPSolver::solve(const ArmorDetection& detection) const {
    // 先筛除低置信度角点，以及面积过小或非凸的四边形，减少退化输入。
    std::vector<cv::Point2f> image_points;
    image_points.reserve(detection.keypoints.size());
    double confidence_sum = 0.0;
    for (std::size_t i = 0; i < detection.keypoints.size(); ++i) {
        const auto& point = detection.keypoints[i];
        const float confidence = detection.keypoint_confidence[i];
        if (!std::isfinite(point.x) || !std::isfinite(point.y) ||
            !std::isfinite(confidence) || confidence < config_.min_keypoint_confidence) {
            return std::nullopt;
        }
        image_points.push_back(point);
        confidence_sum += std::clamp(confidence, 0.0F, 1.0F);
    }
    if (!std::isfinite(detection.confidence) || detection.confidence <= 0.0F ||
        std::abs(cv::contourArea(image_points)) < config_.min_armor_area_px ||
        !cv::isContourConvex(image_points)) {
        return std::nullopt;
    }

    const double half_width = config_.width_m / 2.0;
    const double half_height = config_.height_m / 2.0;
    // 关键点顺序为左上、左下、右下、右上；相机坐标 +X 向右、+Y 向下、+Z 朝前。
    const std::vector<cv::Point3f> object_points{
        {-static_cast<float>(half_width), -static_cast<float>(half_height), 0.0F},
        {-static_cast<float>(half_width), static_cast<float>(half_height), 0.0F},
        {static_cast<float>(half_width), static_cast<float>(half_height), 0.0F},
        {static_cast<float>(half_width), -static_cast<float>(half_height), 0.0F},
    };

    // rvec 和 tvec 将装甲板局部坐标变换到相机光学系。要求模型中心在相机前方。
    cv::Vec3d rvec;
    cv::Vec3d tvec;
    try {
        if (!cv::solvePnP(object_points, image_points, config_.camera_matrix,
                          config_.distortion, rvec, tvec, false,
                          cv::SOLVEPNP_ITERATIVE) ||
            !std::isfinite(tvec[0]) || !std::isfinite(tvec[1]) ||
            !std::isfinite(tvec[2]) || tvec[2] <= 0.0) {
            return std::nullopt;
        }
    } catch (const cv::Exception&) {
        return std::nullopt;
    }

    // 将三维角点投回图像，用关键点置信度加权的均方根重投影误差验收解。
    std::vector<cv::Point2f> reprojected;
    cv::projectPoints(object_points, rvec, tvec, config_.camera_matrix,
                      config_.distortion, reprojected);
    // 权重只用于验收时的误差统计。上面的 solvePnP 使用通过阈值检查的四个角点。
    double weighted_squared_error = 0.0;
    double total_weight = 0.0;
    for (std::size_t i = 0; i < image_points.size(); ++i) {
        const double weight = std::clamp(detection.keypoint_confidence[i], 0.0F, 1.0F);
        const cv::Point2f residual = reprojected[i] - image_points[i];
        weighted_squared_error += weight * residual.dot(residual);
        total_weight += weight;
    }
    if (total_weight <= 0.0) {
        return std::nullopt;
    }
    const double reprojection_error = std::sqrt(weighted_squared_error / total_weight);
    if (!std::isfinite(reprojection_error) ||
        reprojection_error > config_.max_reprojection_error_px) {
        return std::nullopt;
    }

    ArmorObservation observation;
    observation.image_corners = detection.keypoints;
    observation.keypoint_confidence = detection.keypoint_confidence;
    observation.detection_confidence = detection.confidence;
    observation.pose = ArmorPose{
        rvec, tvec, reprojection_error,
        static_cast<double>(confidence_sum / image_points.size())};
    return observation;
}

}  // namespace ekf
