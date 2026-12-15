#pragma once

#include <span>

#include "observation_frame.hpp"

namespace ekf {

/// 将观测与预测轮廓投影到一个或多个与原始帧尺寸相同的画布。
void draw_model_views(std::span<cv::Mat> images, std::span<const PlateOutline> observed, std::span<const PlateOutline> predicted, const CameraTransform& camera,
                      const PnPConfig& calibration, const VisualStyle& style);
/// 将底盘中心投影到模型视图画布并绘制标记。
void draw_chassis_center(std::span<cv::Mat> images, const cv::Vec3d& center,
                         const CameraTransform& camera, const PnPConfig& calibration,
                         const VisualStyle& style);
/// 预渲染一段状态文本，返回用于叠加的单通道透明度掩码。
cv::Mat render_status_label(const std::string& text, const std::string& font, int height_px);
/// 绘制状态文字，并在其右侧叠加可选的预渲染标签。
void draw_status(cv::Mat& image, const std::string& text, const VisualStyle& style, const cv::Mat& suffix = {});

}  // namespace ekf
