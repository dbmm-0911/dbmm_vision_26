#pragma once

#include "armor_class.hpp"
#include "armor_pose_detector.hpp"

#include <array>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

namespace ekf {

/// 轻量级装甲板数字分类器配置（OpenCV DNN CPU，适配 ONNX 分类网络）。
struct ArmorClassifierConfig {
    bool enabled = false;
    std::string model_path;
    cv::Size input_size{28, 28};           // 模型输入 [width, height]
    bool grayscale = true;                 // 1: 灰度输入；0: 三通道输入
    bool swap_rb = false;                  // 三通道输入时是否 BGR -> RGB
    bool binarize = false;                 // 灰度 ROI 是否做 Otsu 二值化（LeNet5-focus 使用原灰度）
    double roi_gamma = 1.0;                // 灰度 ROI 伽马校正（<1.0 提亮暗部白色图案，1.0 关闭）
    int min_roi_max_intensity = 30;        // 二值化前最大亮度下限，防止纯黑噪点被 Otsu 放大
    int min_roi_dynamic_range = 20;        // 二值化前最小灰度动态范围
    double pixel_scale = 1.0 / 255.0;      // 像素缩放系数
    double mean = 0.0;                     // 缩放后的减均值
    double std_dev = 1.0;                  // 缩放并减均值后的除标准差
    bool has_objectness = true;            // 1: 输出首元素为目标存在 logit（如 LeNet5-focus 1+10 输出）
    float objectness_threshold = 0.50F;    // sigmoid(z[0]) 低于该阈值直接判为负样本
    bool apply_softmax = true;             // 类别输出为 logits 时启用 softmax
    float light_bar_height_ratio = 2.0F;   // 装甲板 ROI 总高与灯条长度之比（2.0 对应 y∈[7,21]/28）
    float horizontal_crop_ratio = 0.0F;    // 展平后左右各裁去的灯条占比（LeNet5-focus 为 0）
    cv::Size warp_size{28, 28};            // 透视展平目标尺寸 [width, height]
    float confidence_threshold = 0.50F;    // 低于此类别置信度的候选将被过滤
    std::vector<std::string> labels{
        "negative", "1", "2", "3", "4", "5", "guard", "outpost", "base", "guard"};
    std::vector<std::string> ignore_classes{"negative"};
};

struct ClassificationResult {
    ArmorClass armor_class = ArmorClass::Unknown;
    std::string label = "unknown";
    float confidence = 0.0F;
};

/// 基于透视展平 ROI 与 OpenCV DNN 的轻量级数字分类器。
/// 未启用时为无开销透传；也支持注入自定义回调用于离线测试或替换推理后端。
class ArmorClassifier {
public:
    using ClassifyFn = std::function<ClassificationResult(const cv::Mat& roi)>;

    explicit ArmorClassifier(ArmorClassifierConfig config = {});
    ArmorClassifier(ArmorClassifierConfig config, ClassifyFn custom_backend);
    ~ArmorClassifier();

    ArmorClassifier(ArmorClassifier&&) noexcept;
    ArmorClassifier& operator=(ArmorClassifier&&) noexcept;
    ArmorClassifier(const ArmorClassifier&) = delete;
    ArmorClassifier& operator=(const ArmorClassifier&) = delete;

    bool enabled() const;
    const ArmorClassifierConfig& config() const { return config_; }

    /// 按灯条四角点（LT, LB, RB, RT）上下外扩并透视展平，裁去灯条并输出送入网络的 ROI。
    static cv::Mat extract_roi(const cv::Mat& bgr, const std::array<cv::Point2f, 4>& corners,
                               const ArmorClassifierConfig& config);

    /// 对已经提取好的 ROI 执行单次分类。
    ClassificationResult classify_roi(const cv::Mat& roi) const;

    /// 原地分类 detections；过滤负样本、忽略类别及低置信度候选。
    void classify(const cv::Mat& bgr, std::vector<ArmorDetection>& detections) const;

private:
    bool is_ignored(const ClassificationResult& result) const;

    struct Impl;
    ArmorClassifierConfig config_;
    ClassifyFn custom_backend_;
    std::unique_ptr<Impl> impl_;
};

}  // namespace ekf
