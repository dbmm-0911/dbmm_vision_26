#pragma once

#include <array>
#include <chrono>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "armor_class.hpp"
#include "visual_style.hpp"

namespace ekf {

/// 单块装甲板的检测框、四角点及置信度。
struct ArmorDetection {
    // Neural score or geometric fit quality; geometric_candidate identifies the source.
    float confidence = 0.0F;
    bool network_corner_fallback = false;
    bool light_refined = false;
    bool geometric_candidate = false;
    std::optional<std::array<cv::Point2f,4>> network_keypoints;
    std::optional<std::array<float,4>> network_keypoint_confidence;
    int light_color = 0; // 0 unknown, 1 red, 2 blue
    cv::Rect box;
    // 原图像素坐标，顺序为左上、左下、右下、右上。
    std::array<cv::Point2f, 4> keypoints{};
    // 关键点置信度。默认构造时各项为 1，模型解码时会写入对应分数。
    std::array<float, 4> keypoint_confidence{1.0F, 1.0F, 1.0F, 1.0F};
    // 轻量数字分类器输出；未启用分类器时保持 Unknown。
    ArmorClass armor_class = ArmorClass::Unknown;
    std::string class_label;
    float class_confidence = 0.0F;
};

/// 灯条精修使用的 HSV 阈值、搜索范围和几何约束。
struct LightBarConfig {
    cv::Scalar hsv_min, hsv_max;
    int min_contour_points, min_search_half_width;
    float min_length, min_area;
    cv::Vec2f contour_length_ratio;
    float min_vertical_component, min_aspect_variance, pca_band_sigma_squared;
    cv::Vec2f max_center_offset_ratio;
    cv::Vec3f search_ratios, expanded_search_ratios;
    float core_length_ratio, min_core_occupancy;
    float min_endpoint_occupancy, relative_endpoint_occupancy, min_endpoint_length_ratio;
    cv::Vec2f area_ratio, spacing_ratio, length_ratio, displacement_limit;
    bool allow_network_fallback=false;
    bool geometric_fallback=false;
    int target_color=0;
    float fallback_confidence=.5F,fallback_keypoint_confidence=.9F;
};

enum class DetectorBackend { Cuda, OpenVino, Tradition };

const char* detector_backend_name(DetectorBackend backend);

struct DetectorConfig {
    std::string model_path;
    cv::Size input_size;
    double pixel_scale;
    int padding_value;
    float confidence_threshold;
    float nms_threshold;
    LightBarConfig light_bar;
    DetectorBackend backend = DetectorBackend::Tradition;
    std::string cuda_engine_path;
    float tradition_min_length_px = 20.0F;
    int tradition_min_value = 175;
    int tradition_side_min_value = 75;
};

// Pure decoder shared by all inference backends. Confidence/point identity survives filtering and NMS.
std::vector<ArmorDetection> decode_armor_pose_output(const cv::Mat& output,const DetectorConfig& config,
    cv::Size source_size,float scale,int pad_x,int pad_y);

struct DetectorTimings {
    double letterbox_ms = 0.0;
    double blob_ms = 0.0;
    double set_input_ms = 0.0;
    std::chrono::steady_clock::time_point forward_started;
    std::chrono::steady_clock::time_point forward_finished;
    double decode_ms = 0.0;
};

/// 传统与 YOLO11 装甲板角点检测器，提供统一的输入预处理和原图坐标输出。
class ArmorPoseDetector {
public:
    /// 一帧的预处理缓冲与填边参数。每个并行处理中的帧持有自己的实例。
    class PreparedInput {
        friend class ArmorPoseDetector;
        cv::Mat letterboxed_;
        cv::Mat blob_;
        float scale_ = 1.0F;
        int pad_x_ = 0;
        int pad_y_ = 0;
    };

    explicit ArmorPoseDetector(const DetectorConfig& config);
    ~ArmorPoseDetector();
    const char* backend_name() const;

    /// 用全零输入执行一次前向推理，提前初始化后端。
    void warm_up();

    /// 预处理只读取配置，可与另一帧的推理并行执行。
    void prepare(const cv::Mat& bgr, PreparedInput& input, DetectorTimings& timings) const;

    /// 调用线程独占推理后端。bgr 必须是生成 input 的原图，供灯条精修使用。
    std::vector<ArmorDetection> infer(const cv::Mat& bgr, const PreparedInput& input,
                                      DetectorTimings& timings);

private:
    void make_letterbox(const cv::Mat& source, PreparedInput& input) const;
    std::vector<ArmorDetection> decode(const cv::Mat& output, const PreparedInput& input,
                                       cv::Size source_size) const;
    struct Backend;
    struct OpenVinoBackend;
    struct TensorRtBackend;
    DetectorConfig config_;
    std::unique_ptr<Backend> backend_;
};

/// 在 BGR 图像上绘制每块装甲板的四角轮廓与检测置信度。
void draw_armor_detections(cv::Mat& bgr, const std::vector<ArmorDetection>& detections, const VisualStyle& style);

}  // namespace ekf
