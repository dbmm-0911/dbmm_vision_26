// 模块：灯条角点精修。以网络角点为初值，在原图的 HSV 前景中定位两根灯条及其端点。
#include "light_bar_refinement.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <optional>

#include <opencv2/imgproc.hpp>

namespace ekf {
namespace {

using Endpoints = std::array<cv::Point2f, 2>;

struct LightBarAxis {
    cv::Point2f center;
    cv::Point2f direction;
    int half_width;
};

struct LightBarFit {
    std::optional<LightBarAxis> axis;
    bool touches_search_border = false;
};

// 按需填充搜索区域。保留原图坐标供轮廓和插值使用。
class ForegroundMask {
public:
    ForegroundMask(const cv::Mat& bgr, const LightBarConfig& config)
        : pixels(cv::Mat::zeros(bgr.size(), CV_8UC1)), bgr_(bgr), config_(config) {}

    cv::Size size() const { return pixels.size(); }

    void fill(const cv::Rect& roi) {
        if (roi.empty()) {
            return;
        }
        // 只对当前搜索或采样需要的矩形做 HSV 转换，输出仍写到全图大小掩码中的相同位置。
        cv::cvtColor(bgr_(roi), hsv_, cv::COLOR_BGR2HSV);
        auto target = pixels(roi);
        cv::inRange(hsv_, config_.hsv_min, config_.hsv_max, target);
    }

    cv::Mat pixels;

private:
    const cv::Mat& bgr_;
    const LightBarConfig& config_;
    cv::Mat hsv_;
};

cv::Point2f normal_to(cv::Point2f direction) {
    return {direction.y, -direction.x};
}

// 列沿灯条横向，行沿轴向，中心像素对应原图中的 center。
cv::Mat sample_strip(ForegroundMask& mask, cv::Point2f center, cv::Point2f direction,
                     int half_width, int half_length) {
    const cv::Point2f normal = normal_to(direction);
    const cv::Point2f origin = center - normal * static_cast<float>(half_width)
                                    - direction * static_cast<float>(half_length);
    const cv::Point2f across = normal * static_cast<float>(2 * half_width);
    const cv::Point2f along = direction * static_cast<float>(2 * half_length);
    const std::array corners{origin, origin + across, origin + along, origin + across + along};
    auto roi = cv::boundingRect(corners);
    // 给双线性插值和坐标舍入预留像素，图外仍由 warpAffine 按零填充。
    roi.x -= 2;
    roi.y -= 2;
    roi.width += 4;
    roi.height += 4;
    mask.fill(roi & cv::Rect(cv::Point{}, mask.size()));
    const cv::Matx23f to_image(normal.x, direction.x, origin.x,
                               normal.y, direction.y, origin.y);
    cv::Mat strip;
    cv::warpAffine(mask.pixels, strip, to_image, {2 * half_width + 1, 2 * half_length + 1},
                   cv::INTER_LINEAR | cv::WARP_INVERSE_MAP, cv::BORDER_CONSTANT);
    return strip;
}

bool inside_image(cv::Point2f point, cv::Size size) {
    // 留出插值和背景采样所需的真实像素。
    return point.x >= 1.0F && point.y >= 1.0F &&
           point.x <= size.width - 2.0F && point.y <= size.height - 2.0F;
}

LightBarFit fit_light_bar(ForegroundMask& mask, cv::Point2f center, cv::Point2f direction,
                          float length, int half_width, int half_length,
                          const LightBarConfig& config) {
    const cv::Point2f normal = normal_to(direction);
    const cv::Point2f along = direction * static_cast<float>(half_length);
    const cv::Point2f across = normal * static_cast<float>(half_width);
    const std::array<cv::Point2f, 4> corners{
        center - along - across, center - along + across,
        center + along + across, center + along - across};
    const cv::Rect roi = cv::boundingRect(corners) & cv::Rect(cv::Point{}, mask.size());
    if (roi.empty()) {
        return {};
    }

    // 直接在原图像素上找轮廓，避免旋转重采样将细灯条切断。
    const cv::Point2f origin(roi.tl());
    std::array<cv::Point, 4> search_polygon;
    for (std::size_t i = 0; i < corners.size(); ++i) {
        search_polygon[i] = cv::Point(corners[i] - origin);
    }
    cv::Mat search_mask = cv::Mat::zeros(roi.size(), CV_8UC1);
    cv::fillConvexPoly(search_mask, search_polygon, cv::Scalar(255));
    mask.fill(roi);
    cv::bitwise_and(mask.pixels(roi), search_mask, search_mask);
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(search_mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_NONE);

    LightBarFit fit;
    float best_cost = std::numeric_limits<float>::infinity();
    for (const auto& contour : contours) {
        std::vector<cv::Point2f> points;
        points.reserve(contour.size());
        bool touches_search_border = false;
        for (const auto& point : contour) {
            const cv::Point2f image_point = cv::Point2f(point) + origin;
            if (!inside_image(image_point, mask.size())) {
                points.clear();
                break;
            }
            const cv::Point2f offset = image_point - center;
            const cv::Point2f local(offset.dot(normal), offset.dot(direction));
            touches_search_border |= std::abs(local.x) >= half_width - 0.5F ||
                                     std::abs(local.y) >= half_length - 0.5F;
            points.push_back(local);
        }
        if (points.size() < static_cast<std::size_t>(config.min_contour_points)) {
            continue;
        }
        const int height = cv::boundingRect(points).height;
        if (height < config.contour_length_ratio[0] * length || height > config.contour_length_ratio[1] * length) {
            continue;
        }
        if (touches_search_border) {
            fit.touches_search_border = true;
            continue;
        }

        // PCA 的主方向给出灯条轴线，次方向的方差用于估计采样带宽度。
        const cv::PCA pca(cv::Mat(points).reshape(1), cv::Mat(), cv::PCA::DATA_AS_ROW);
        const cv::Point2f mean(pca.mean.at<float>(0, 0), pca.mean.at<float>(0, 1));
        cv::Point2f major(pca.eigenvectors.at<float>(0, 0), pca.eigenvectors.at<float>(0, 1));
        if (major.y < 0.0F) {
            major *= -1.0F;
        }
        // 用主次方差比排除宽而圆的亮斑，并限制轴向和中心相对网络初值的偏差。
        const float transverse_variance = pca.eigenvalues.at<float>(1);
        if (major.y < config.min_vertical_component || pca.eigenvalues.at<float>(0) < config.min_aspect_variance * transverse_variance ||
            std::abs(mean.x) > config.max_center_offset_ratio[0] * half_width || std::abs(mean.y) > config.max_center_offset_ratio[1] * length) {
            continue;
        }

        // 归一化比较横向偏移、纵向偏移和长度偏差，让不同像素尺度的灯条采用同一评分方式。
        const float cost = std::abs(mean.x) / half_width + std::abs(mean.y) / length +
                           std::abs(height / length - 1.0F);
        if (cost < best_cost) {
            best_cost = cost;
            const int band_half_width = std::clamp(
                cvCeil(std::sqrt(config.pca_band_sigma_squared * std::max(0.0F, transverse_variance)) + 0.5F),
                1, half_width);
            fit.axis = LightBarAxis{center + normal * mean.x + direction * mean.y,
                                    normal * major.x + direction * major.y, band_half_width};
        }
    }
    return fit;
}

std::optional<cv::Point2f> find_endpoint(const cv::Mat& profile, const LightBarAxis& axis,
                                        int center_row, int outward, float threshold,
                                        cv::Size image_size) {
    const auto occupancy = [&](int row) { return profile.at<float>(row, 0); };
    int inner = center_row;
    int outer = inner + outward;
    while (outer > 0 && outer < profile.rows - 1 && occupancy(outer) >= threshold) {
        inner = outer;
        outer += outward;
    }
    if (outer <= 0 || outer >= profile.rows - 1 || occupancy(outer + outward) >= threshold) {
        return std::nullopt;
    }

    // 两个低占比采样行都必须来自原图，图外填零可能制造假的灯条端点。
    const cv::Point2f outside = axis.center +
        axis.direction * static_cast<float>(outer + outward - center_row);
    const cv::Point2f lateral = normal_to(axis.direction) * static_cast<float>(axis.half_width);
    if (!inside_image(outside - lateral, image_size) || !inside_image(outside + lateral, image_size)) {
        return std::nullopt;
    }

    // 在跨过阈值的相邻采样行之间线性插值，得到亚像素端点。
    const float offset = (occupancy(inner) - threshold) / (occupancy(inner) - occupancy(outer));
    const float position = static_cast<float>(inner - center_row) + outward * offset;
    return axis.center + axis.direction * position;
}

std::optional<Endpoints> refine_light_bar(ForegroundMask& mask, const Endpoints& predicted,
                                         float bar_spacing, const LightBarConfig& config) {
    const cv::Point2f delta = predicted[1] - predicted[0];
    const float length = static_cast<float>(cv::norm(delta));
    if (!std::isfinite(length) || length < config.min_length || !std::isfinite(bar_spacing) || bar_spacing < config.min_length) {
        return std::nullopt;
    }
    const cv::Point2f direction = delta * (1.0F / length);
    const cv::Point2f center = (predicted[0] + predicted[1]) * 0.5F;
    const int search_half_width = std::max(config.min_search_half_width,
        cvRound(std::min(config.search_ratios[0] * length, config.search_ratios[1] * bar_spacing)));
    const int search_half_length = cvCeil(config.search_ratios[2] * length) + 1;
    auto fit = fit_light_bar(mask, center, direction, length, search_half_width, search_half_length, config);
    if (!fit.axis && fit.touches_search_border) {
        // 只重试一次。限制横向扩张，避免搜到同一装甲板的另一根灯条。
        const int expanded_half_width = std::max(search_half_width,
            cvCeil(std::min(config.expanded_search_ratios[0] * length,
                            config.expanded_search_ratios[1] * bar_spacing)));
        const int expanded_half_length = cvCeil(config.expanded_search_ratios[2] * length) + 2;
        fit = fit_light_bar(mask, center, direction, length, expanded_half_width,
                            expanded_half_length, config);
    }
    const auto& axis = fit.axis;
    if (!axis) {
        return std::nullopt;
    }

    const int half_length = cvCeil(length) + 2;
    const cv::Mat strip = sample_strip(mask, axis->center, axis->direction, axis->half_width,
                                       half_length);
    cv::Mat profile;
    // 对每行窄带做横向平均，把二维亮度掩码压成沿灯条轴向的一维前景占比。
    cv::reduce(strip, profile, 1, cv::REDUCE_AVG, CV_32F);
    profile *= 1.0F / 255.0F;

    // 用灯条中段估计典型占比，再向两端找占比从高到低的交点。
    const int core_radius = std::max(1, cvRound(length * config.core_length_ratio));
    const float core_occupancy = static_cast<float>(
        cv::mean(profile.rowRange(half_length - core_radius, half_length + core_radius + 1))[0]);
    const float threshold = std::max(config.min_endpoint_occupancy,
                                     config.relative_endpoint_occupancy * core_occupancy);
    if (core_occupancy < config.min_core_occupancy || profile.at<float>(half_length, 0) < threshold) {
        return std::nullopt;
    }

    const auto top = find_endpoint(profile, *axis, half_length, -1, threshold, mask.size());
    const auto bottom = find_endpoint(profile, *axis, half_length, 1, threshold, mask.size());
    if (!top || !bottom || (*bottom - *top).dot(axis->direction) < config.min_endpoint_length_ratio * length) {
        return std::nullopt;
    }
    return Endpoints{*top, *bottom};
}

bool is_plausible_refinement(const std::array<cv::Point2f, 4>& predicted,
                             const std::array<cv::Point2f, 4>& refined,
                             const LightBarConfig& config) {
    const std::vector<cv::Point2f> predicted_contour(predicted.begin(), predicted.end());
    const std::vector<cv::Point2f> refined_contour(refined.begin(), refined.end());
    if (!cv::isContourConvex(predicted_contour) || !cv::isContourConvex(refined_contour)) {
        return false;
    }

    // 比较精修前后的面积、灯条中心间距和各自长度，防止两根灯条分别吸附到不相关的前景。
    const float predicted_area = static_cast<float>(std::abs(cv::contourArea(predicted_contour)));
    const float refined_area = static_cast<float>(std::abs(cv::contourArea(refined_contour)));
    if (predicted_area < config.min_area || refined_area < config.area_ratio[0] * predicted_area ||
        refined_area > config.area_ratio[1] * predicted_area) {
        return false;
    }

    const Endpoints predicted_left{predicted[0], predicted[1]};
    const Endpoints predicted_right{predicted[3], predicted[2]};
    const Endpoints refined_left{refined[0], refined[1]};
    const Endpoints refined_right{refined[3], refined[2]};
    const float left_length = static_cast<float>(cv::norm(predicted_left[1] - predicted_left[0]));
    const float right_length = static_cast<float>(cv::norm(predicted_right[1] - predicted_right[0]));
    const float predicted_spacing = 0.5F * static_cast<float>(cv::norm(
        predicted_left[0] + predicted_left[1] - predicted_right[0] - predicted_right[1]));
    const float refined_spacing = 0.5F * static_cast<float>(cv::norm(
        refined_left[0] + refined_left[1] - refined_right[0] - refined_right[1]));
    const float refined_left_length = static_cast<float>(cv::norm(refined_left[1] - refined_left[0]));
    const float refined_right_length = static_cast<float>(cv::norm(refined_right[1] - refined_right[0]));
    if (predicted_spacing < config.min_length || refined_spacing < config.spacing_ratio[0] * predicted_spacing ||
        refined_spacing > config.spacing_ratio[1] * predicted_spacing ||
        refined_left_length < config.length_ratio[0] * left_length || refined_left_length > config.length_ratio[1] * left_length ||
        refined_right_length < config.length_ratio[0] * right_length || refined_right_length > config.length_ratio[1] * right_length) {
        return false;
    }

    // 边缘搜索允许端点沿灯条方向移动，但不应把角点吸附到相邻结构。
    const float max_displacement = config.displacement_limit[0] * std::max(left_length, right_length) +
                                    config.displacement_limit[1];
    for (std::size_t i = 0; i < predicted.size(); ++i) {
        if (cv::norm(refined[i] - predicted[i]) > max_displacement) {
            return false;
        }
    }
    return true;
}

}  // namespace

void refine_armor_keypoints(const cv::Mat& bgr, std::vector<ArmorDetection>& detections,
                           const LightBarConfig& config) {
    if (detections.empty()) {
        return;
    }
    // 保留亮且有颜色的像素，灰度数字与深色底板不进入灯条前景。
    ForegroundMask foreground(bgr, config);

    const auto color=[&](const Endpoints& bar) {
        const auto center=(bar[0]+bar[1])*.5F;
        const int radius=std::max(4,cvRound(cv::norm(bar[1]-bar[0])*.25));
        const cv::Rect roi=(cv::Rect(cvRound(center.x)-radius,cvRound(center.y)-radius,2*radius+1,2*radius+1)&cv::Rect({},bgr.size()));
        if(roi.empty())return 0;
        cv::Mat hsv;cv::cvtColor(bgr(roi),hsv,cv::COLOR_BGR2HSV);int red=0,blue=0;
        for(int y=0;y<hsv.rows;++y)for(int x=0;x<hsv.cols;++x){auto v=hsv.at<cv::Vec3b>(y,x);if(v[1]<80||v[2]<60)continue;blue+=v[0]>=90&&v[0]<=140;red+=v[0]<=25||v[0]>=165;}
        return blue>=10&&blue>2*red?2:red>=10&&red>2*blue?1:0;
    };
    // 左右灯条都须成功精修。还要检查组合后的四边形几何，失败的候选直接移除。
    auto detection = detections.begin();
    while (detection != detections.end()) {
        if (detection->light_refined) {
            if (config.target_color && detection->light_color != 0 &&
                detection->light_color != config.target_color) {
                detection = detections.erase(detection);
                continue;
            }
            ++detection;
            continue;
        }
        auto& points = detection->keypoints;
        const Endpoints left{points[0], points[1]};
        const Endpoints right{points[3], points[2]};
        const float spacing = 0.5F * static_cast<float>(
            cv::norm(left[0] + left[1] - right[0] - right[1]));
        const int left_color=color(left),right_color=color(right);
        detection->light_color=left_color==right_color?left_color:0;
        if(config.target_color&&detection->light_color!=config.target_color){detection=detections.erase(detection);continue;}
        const auto fallback=[&] {
            return config.allow_network_fallback&&detection->light_color!=0&&
                detection->confidence>=config.fallback_confidence&&
                std::all_of(detection->keypoint_confidence.begin(),detection->keypoint_confidence.end(),[&](float v){return v>=config.fallback_keypoint_confidence;})&&
                cv::isContourConvex(std::vector<cv::Point2f>(points.begin(),points.end()))&&
                std::abs(cv::contourArea(std::vector<cv::Point2f>(points.begin(),points.end())))>=config.min_area;
        };
        const auto left_refined = refine_light_bar(foreground, left, spacing, config);
        const auto right_refined = refine_light_bar(foreground, right, spacing, config);
        if (!left_refined || !right_refined) {
            if(fallback()){detection->network_corner_fallback=true;++detection;continue;}
            detection = detections.erase(detection);
            continue;
        }

        const std::array<cv::Point2f, 4> refined{
            (*left_refined)[0], (*left_refined)[1], (*right_refined)[1], (*right_refined)[0]};
        if (!is_plausible_refinement(points, refined, config)) {
            if(fallback()){detection->network_corner_fallback=true;++detection;continue;}
            detection = detections.erase(detection);
            continue;
        }
        points = refined;
        detection->light_refined=true;
        ++detection;
    }
}

}  // namespace ekf
