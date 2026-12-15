// 模块：模型与状态可视化。将三维轮廓投到相机图像，并在画布上叠加状态文字。
#include "model_view.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <pango/pangocairo.h>

namespace ekf {

cv::Mat render_status_label(const std::string& text, const std::string& font, int height_px) {
    // 用 Pango 排版中文状态，Cairo 输出单通道透明度掩码供后续混合。
    using Surface = std::unique_ptr<cairo_surface_t, decltype(&cairo_surface_destroy)>;
    using Context = std::unique_ptr<cairo_t, decltype(&cairo_destroy)>;
    const Surface scratch(cairo_image_surface_create(CAIRO_FORMAT_A8, 1, 1),
                          cairo_surface_destroy);
    const Context scratch_context(cairo_create(scratch.get()), cairo_destroy);
    const std::unique_ptr<PangoLayout, decltype(&g_object_unref)> layout(
        pango_cairo_create_layout(scratch_context.get()), g_object_unref);
    const std::unique_ptr<PangoFontDescription, decltype(&pango_font_description_free)> description(
        pango_font_description_from_string(font.c_str()), pango_font_description_free);
    pango_font_description_set_absolute_size(description.get(), height_px * double(PANGO_SCALE));
    pango_layout_set_font_description(layout.get(), description.get());
    pango_layout_set_text(layout.get(), text.c_str(), -1);

    PangoRectangle bounds;
    pango_layout_get_pixel_extents(layout.get(), &bounds, nullptr);
    if (bounds.width <= 0 || bounds.height <= 0) {
        return {};
    }
    const Surface surface(cairo_image_surface_create(CAIRO_FORMAT_A8, bounds.width, bounds.height),
                          cairo_surface_destroy);
    const Context context(cairo_create(surface.get()), cairo_destroy);
    cairo_move_to(context.get(), -bounds.x, -bounds.y);
    cairo_set_source_rgb(context.get(), 1, 1, 1);
    pango_cairo_show_layout(context.get(), layout.get());
    cairo_surface_flush(surface.get());
    return cv::Mat(bounds.height, bounds.width, CV_8UC1,
                   cairo_image_surface_get_data(surface.get()),
                   cairo_image_surface_get_stride(surface.get())).clone();
}

void draw_status(cv::Mat& image, const std::string& text, const VisualStyle& style,
                 const cv::Mat& suffix) {
    constexpr int font = cv::FONT_HERSHEY_SIMPLEX;
    cv::putText(image, text, style.text_origin, font, style.fps_font_scale,
                style.text_color, style.line_width, cv::LINE_AA);
    if (suffix.empty()) {
        return;
    }
    const int width = cv::getTextSize(text + "  ", font, style.fps_font_scale,
                                      style.line_width, nullptr).width;
    const cv::Rect label(style.text_origin.x + width, style.text_origin.y - suffix.rows,
                         suffix.cols, suffix.rows);
    // 只混合标签与画面相交的部分，掩码索引仍以标签原点为基准。
    const cv::Rect visible = label & cv::Rect({}, image.size());
    for (int y = visible.y; y < visible.br().y; ++y) {
        for (int x = visible.x; x < visible.br().x; ++x) {
            const auto alpha = suffix.at<unsigned char>(y - label.y, x - label.x) / 255.0;
            auto& pixel = image.at<cv::Vec3b>(y, x);
            for (int c = 0; c < 3; ++c) {
                pixel[c] = cv::saturate_cast<unsigned char>(
                    pixel[c] * (1.0 - alpha) + style.text_color[c] * alpha);
            }
        }
    }
}

namespace {

std::vector<cv::Point3d> clip_near_plane(const std::array<cv::Vec3d, 4>& corners,
                                         double near_depth) {
    // 投影前在相机空间裁剪近面，跨越近面的边保留交点，避免把镜头后方的点投到画面上。
    std::vector<cv::Point3d> visible;
    visible.reserve(corners.size() + 2);
    auto previous = corners.back();
    for (const auto& point : corners) {
        const bool in_front = point[2] >= near_depth;
        if (in_front != (previous[2] >= near_depth)) {
            const double fraction = (near_depth - previous[2]) / (point[2] - previous[2]);
            const auto crossing = previous + fraction * (point - previous);
            visible.emplace_back(crossing[0], crossing[1], near_depth);
        }
        if (in_front) {
            visible.emplace_back(point[0], point[1], point[2]);
        }
        previous = point;
    }
    return visible;
}

std::optional<cv::Point2l> pixel(const cv::Point2d& p) {
    if (!std::isfinite(p.x) || !std::isfinite(p.y)) {
        return std::nullopt;
    }
    constexpr double limit = std::numeric_limits<int>::max();
    return cv::Point2l(std::llround(std::clamp(p.x, -limit, limit)),
                       std::llround(std::clamp(p.y, -limit, limit)));
}

void draw_projected_outline(std::span<cv::Mat> images, const PlateOutline& plate,
                            const cv::Matx33d& inverse_rotation, const cv::Vec3d& camera_origin,
                            const PnPConfig& calibration, double near_depth,
                            const cv::Scalar& color, int line_width, int point_radius) {
    // 将轮廓变回相机光学坐标系，使用与 PnP 相同的内参与畸变参数投影。
    const auto to_camera = [&](const cv::Vec3d& point) -> cv::Vec3d {
        return inverse_rotation * (point - camera_origin);
    };

    std::array<cv::Vec3d, 4> camera_corners;
    std::transform(plate.corners.begin(), plate.corners.end(), camera_corners.begin(), to_camera);
    auto points = clip_near_plane(camera_corners, near_depth);
    if (points.size() < 3) {
        return;
    }
    const auto outline_size = points.size();
    const auto center = to_camera(plate.center);
    if (center[2] >= near_depth) {
        points.emplace_back(center[0], center[1], center[2]);
    }
    std::vector<cv::Point2d> projected;
    cv::projectPoints(points, cv::Vec3d::all(0), cv::Vec3d::all(0),
                      calibration.camera_matrix, calibration.distortion, projected);

    // 三维投影后逐边裁剪到画布内。相机叠加与空白视图共用同一批像素坐标。
    const cv::Size2l image_size(images.front().cols, images.front().rows);
    for (std::size_t i = 0; i < outline_size; ++i) {
        auto start = pixel(projected[i]);
        auto end = pixel(projected[(i + 1) % outline_size]);
        if (start && end && cv::clipLine(image_size, *start, *end)) {
            for (auto& image : images) {
                cv::line(image, cv::Point(*start), cv::Point(*end), color, line_width, cv::LINE_AA);
            }
        }
    }
    if (projected.size() > outline_size) {
        const auto p = pixel(projected.back());
        if (p && p->x >= 0 && p->x < image_size.width && p->y >= 0 && p->y < image_size.height) {
            for (auto& image : images) {
                cv::circle(image, cv::Point(*p), point_radius, color, cv::FILLED, cv::LINE_AA);
            }
        }
    }
}

}  // namespace

void draw_model_views(std::span<cv::Mat> images, std::span<const PlateOutline> observed,
                      std::span<const PlateOutline> predicted, const CameraTransform& camera,
                      const PnPConfig& calibration, const VisualStyle& style) {
    const cv::Matx33d inverse_rotation = camera.rotation.t();
    // 先画较粗的预测轮廓，再画观测轮廓，重合时仍能看见预测轮廓的边缘。
    for (const auto& plate : predicted) {
        draw_projected_outline(images, plate, inverse_rotation, camera.origin, calibration,
                               style.projection_near_depth_m, style.prediction_color,
                               style.line_width + style.prediction_stroke_extra,
                               style.point_radius + style.prediction_stroke_extra);
    }
    for (const auto& plate : observed) {
        draw_projected_outline(images, plate, inverse_rotation, camera.origin, calibration,
                               style.projection_near_depth_m, style.observation_color,
                               style.line_width, style.point_radius);
    }
}

void draw_chassis_center(std::span<cv::Mat> images, const cv::Vec3d& center,
                         const CameraTransform& camera, const PnPConfig& calibration,
                         const VisualStyle& style) {
    if (images.empty()) {
        return;
    }
    const cv::Vec3d camera_center = camera.rotation.t() * (center - camera.origin);
    if (!std::isfinite(camera_center[0]) || !std::isfinite(camera_center[1]) ||
        !std::isfinite(camera_center[2]) || camera_center[2] < style.projection_near_depth_m) {
        return;
    }
    std::vector<cv::Point2d> projected;
    cv::projectPoints(std::vector<cv::Point3d>{{camera_center[0], camera_center[1], camera_center[2]}},
                      cv::Vec3d::all(0), cv::Vec3d::all(0), calibration.camera_matrix,
                      calibration.distortion, projected);
    const auto point = pixel(projected.front());
    const cv::Size2l image_size(images.front().cols, images.front().rows);
    if (!point || point->x < 0 || point->x >= image_size.width ||
        point->y < 0 || point->y >= image_size.height) {
        return;
    }
    const cv::Scalar center_color(255, 0, 255);  // 品红色，与观测和预测轮廓区分。
    for (auto& image : images) {
        cv::drawMarker(image, cv::Point(*point), center_color, cv::MARKER_CROSS,
                       18, std::max(2, style.line_width), cv::LINE_AA);
        cv::circle(image, cv::Point(*point), 3, center_color, cv::FILLED, cv::LINE_AA);
        cv::putText(image, "Chassis center", cv::Point(static_cast<int>(point->x) + 10,
                    static_cast<int>(point->y) - 8), cv::FONT_HERSHEY_SIMPLEX, 0.5,
                    center_color, std::max(1, style.line_width - 1), cv::LINE_AA);
    }
}

}  // namespace ekf
