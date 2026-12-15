#pragma once

#include <opencv2/core.hpp>

namespace ekf {

/// 检测和模型视图共用的样式参数，颜色按 OpenCV 的 BGR 顺序存储。
struct VisualStyle {
    cv::Scalar observation_color;
    cv::Scalar prediction_color;
    cv::Scalar text_color;
    cv::Scalar background_color;
    cv::Point text_origin;
    cv::Size model_window_size;
    double fps_font_scale;
    double detection_font_scale;
    int line_width;
    int prediction_stroke_extra;
    int point_radius;
    int label_gap;
    double projection_near_depth_m;
};

}  // namespace ekf
