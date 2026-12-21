#pragma once

#include "armor_pose_detector.hpp"

namespace ekf {
std::vector<ArmorDetection> detect_light_pairs(const cv::Mat& bgr,const LightBarConfig& config);

/// 从 YOLO 粗定位出发，用 PCA 和 HSV 窄带前景占比精修两侧灯条。
/// 原地更新通过几何验证的角点，移除无法完成精修的检测项。
void refine_armor_keypoints(const cv::Mat& bgr, std::vector<ArmorDetection>& detections, const LightBarConfig& config);

}  // namespace ekf
