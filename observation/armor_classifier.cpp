#include "armor_classifier.hpp"

#include <algorithm>
#include <cmath>
#include <mutex>
#include <stdexcept>
#include <utility>

#include <opencv2/dnn.hpp>
#include <opencv2/imgproc.hpp>

namespace ekf {

struct ArmorClassifier::Impl {
    mutable std::mutex mutex;
    mutable cv::dnn::Net net;
};

namespace {

bool finite_point(cv::Point2f p) {
    return std::isfinite(p.x) && std::isfinite(p.y);
}

std::vector<float> softmax(const float* data, std::size_t n) {
    std::vector<float> probs(n, 0.0F);
    if (n == 0) return probs;
    float max_val = data[0];
    for (std::size_t i = 1; i < n; ++i) {
        if (data[i] > max_val) max_val = data[i];
    }
    double sum = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double e = std::exp(static_cast<double>(data[i] - max_val));
        probs[i] = static_cast<float>(e);
        sum += e;
    }
    if (sum > 0.0) {
        const float inv = static_cast<float>(1.0 / sum);
        for (float& p : probs) p *= inv;
    }
    return probs;
}

void validate_config(const ArmorClassifierConfig& config) {
    if (config.input_size.width <= 0 || config.input_size.height <= 0 ||
        config.warp_size.width <= 0 || config.warp_size.height <= 0 ||
        !std::isfinite(config.pixel_scale) || config.pixel_scale <= 0.0 ||
        !std::isfinite(config.roi_gamma) || config.roi_gamma <= 0.0 ||
        !std::isfinite(config.mean) ||
        !std::isfinite(config.std_dev) || config.std_dev <= 0.0 ||
        !std::isfinite(config.light_bar_height_ratio) || config.light_bar_height_ratio < 1.0F ||
        !std::isfinite(config.horizontal_crop_ratio) || config.horizontal_crop_ratio < 0.0F ||
        config.horizontal_crop_ratio >= 0.45F ||
        !std::isfinite(config.confidence_threshold) ||
        config.confidence_threshold < 0.0F || config.confidence_threshold > 1.0F ||
        !std::isfinite(config.objectness_threshold) ||
        config.objectness_threshold < 0.0F || config.objectness_threshold > 1.0F) {
        throw std::invalid_argument("Invalid ArmorClassifierConfig");
    }
    if (config.enabled && config.labels.empty()) {
        throw std::invalid_argument("ArmorClassifierConfig labels must not be empty when enabled");
    }
}

}  // namespace

ArmorClassifier::ArmorClassifier(ArmorClassifierConfig config) : config_(std::move(config)) {
    validate_config(config_);
    if (!config_.enabled) return;
    if (config_.model_path.empty()) {
        throw std::invalid_argument("ArmorClassifier enabled but model_path is empty");
    }
    impl_ = std::make_unique<Impl>();
    impl_->net = cv::dnn::readNetFromONNX(config_.model_path);
    if (impl_->net.empty()) {
        throw std::runtime_error("Failed to load ONNX armor classifier: " + config_.model_path);
    }
    impl_->net.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
    impl_->net.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
}

ArmorClassifier::ArmorClassifier(ArmorClassifierConfig config, ClassifyFn custom_backend)
    : config_(std::move(config)), custom_backend_(std::move(custom_backend)) {
    validate_config(config_);
}

ArmorClassifier::~ArmorClassifier() = default;
ArmorClassifier::ArmorClassifier(ArmorClassifier&&) noexcept = default;
ArmorClassifier& ArmorClassifier::operator=(ArmorClassifier&&) noexcept = default;

bool ArmorClassifier::enabled() const {
    return config_.enabled && (impl_ != nullptr || static_cast<bool>(custom_backend_));
}

cv::Mat ArmorClassifier::extract_roi(const cv::Mat& bgr, const std::array<cv::Point2f, 4>& corners,
                                     const ArmorClassifierConfig& config) {
    if (bgr.empty() || bgr.type() != CV_8UC3) return {};
    for (const auto& p : corners) {
        if (!finite_point(p)) return {};
    }
    // 角点顺序：LT(0), LB(1), RB(2), RT(3)。沿左右灯条轴向对称外扩至整板高度。
    const cv::Point2f left_center = 0.5F * (corners[0] + corners[1]);
    const cv::Point2f left_half = 0.5F * (corners[1] - corners[0]);
    const cv::Point2f right_center = 0.5F * (corners[3] + corners[2]);
    const cv::Point2f right_half = 0.5F * (corners[2] - corners[3]);
    if (cv::norm(left_half) < 1.0 || cv::norm(right_half) < 1.0 ||
        cv::norm(right_center - left_center) < 2.0) {
        return {};
    }

    // 直接将灯条四角点 (LT, LB, RB, RT) 映射到目标画布的对称垂直区间，
    // 例如 warp_size=28x28、ratio=2.0 时精确等价于 {(0,7), (0,21), (28,21), (28,7)}。
    const float w = static_cast<float>(config.warp_size.width);
    const float h = static_cast<float>(config.warp_size.height);
    const float bar_span = h / config.light_bar_height_ratio;
    const float y_top = 0.5F * (h - bar_span);
    const float y_bot = 0.5F * (h + bar_span);
    const cv::Point2f dst[4]{
        {0.0F, y_top},
        {0.0F, y_bot},
        {w, y_bot},
        {w, y_top},
    };
    const cv::Mat transform = cv::getPerspectiveTransform(corners.data(), dst);
    cv::Mat warped;
    cv::warpPerspective(bgr, warped, transform, config.warp_size,
                        cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));

    // 裁去左右两侧过曝灯条，保留中间数字图案区域。
    const int margin = std::clamp(
        cvRound(config.warp_size.width * config.horizontal_crop_ratio),
        0, std::max(0, (config.warp_size.width - 2) / 2));
    const cv::Rect inner(margin, 0, config.warp_size.width - 2 * margin, config.warp_size.height);
    cv::Mat cropped = warped(inner);

    cv::Mat processed;
    if (config.grayscale) {
        cv::cvtColor(cropped, processed, cv::COLOR_BGR2GRAY);
        if (config.binarize) {
            double min_v = 0.0, max_v = 0.0;
            cv::minMaxLoc(processed, &min_v, &max_v);
            if (max_v < config.min_roi_max_intensity ||
                (max_v - min_v) < config.min_roi_dynamic_range) {
                // 全暗或无有效对比度的区域直接判为无效 ROI，不送入分类网络。
                return {};
            } else {
                cv::threshold(processed, processed, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);
            }
        } else if (std::abs(config.roi_gamma - 1.0) > 1e-6) {
            cv::Mat lut(1, 256, CV_8UC1);
            auto* row = lut.ptr<uchar>(0);
            for (int i = 0; i < 256; ++i) {
                row[i] = cv::saturate_cast<uchar>(
                    std::lround(255.0 * std::pow(static_cast<double>(i) / 255.0, config.roi_gamma)));
            }
            cv::LUT(processed, lut, processed);
        }
    } else {
        processed = cropped;
    }

    cv::Mat resized;
    if (processed.size() == config.input_size) {
        resized = processed.clone();
    } else {
        const int interpolation = (processed.cols > config.input_size.width ||
                                   processed.rows > config.input_size.height)
            ? cv::INTER_AREA : cv::INTER_LINEAR;
        cv::resize(processed, resized, config.input_size, 0.0, 0.0, interpolation);
    }
    return resized;
}

ClassificationResult ArmorClassifier::classify_roi(const cv::Mat& roi) const {
    if (!enabled() || roi.empty()) return {};
    if (custom_backend_) {
        auto result = custom_backend_(roi);
        if (result.armor_class == ArmorClass::Unknown && !result.label.empty()) {
            result.armor_class = parse_armor_class(result.label);
        } else if (result.label.empty()) {
            result.label = armor_class_name(result.armor_class);
        }
        return result;
    }

    cv::Mat normalized;
    roi.convertTo(normalized, CV_32F, config_.pixel_scale);
    if (config_.mean != 0.0) {
        normalized -= config_.mean;
    }
    if (config_.std_dev != 1.0) {
        normalized *= (1.0 / config_.std_dev);
    }

    const cv::Mat blob = cv::dnn::blobFromImage(
        normalized, 1.0, {}, {}, !config_.grayscale && config_.swap_rb, false, CV_32F);
    cv::Mat output;
    {
        const std::lock_guard lock(impl_->mutex);
        impl_->net.setInput(blob);
        output = impl_->net.forward();
    }
    if (output.empty()) return {};

    cv::Mat flat;
    output.reshape(1, 1).convertTo(flat, CV_32F);
    const std::size_t count = static_cast<std::size_t>(flat.cols);
    const std::size_t offset = config_.has_objectness ? 1U : 0U;
    if (count != config_.labels.size() + offset) {
        throw std::runtime_error("ArmorClassifier output width (" + std::to_string(count) +
                                 ") differs from expected (" +
                                 std::to_string(config_.labels.size() + offset) + ")");
    }
    const float* raw_scores = flat.ptr<float>(0);
    if (config_.has_objectness) {
        const float logit = raw_scores[0];
        if (!std::isfinite(logit)) {
            return {ArmorClass::Negative, "negative", 0.0F};
        }
        const float obj_prob = static_cast<float>(1.0 / (1.0 + std::exp(-static_cast<double>(logit))));
        if (obj_prob < config_.objectness_threshold) {
            return {ArmorClass::Negative, "negative", 1.0F - obj_prob};
        }
    }

    const float* class_logits = raw_scores + offset;
    const std::size_t class_count = config_.labels.size();
    std::vector<float> scores;
    if (config_.apply_softmax) {
        scores = softmax(class_logits, class_count);
    } else {
        scores.assign(class_logits, class_logits + class_count);
    }

    const auto best_it = std::max_element(scores.begin(), scores.end());
    const std::size_t best_index = static_cast<std::size_t>(best_it - scores.begin());
    const std::string& label = config_.labels[best_index];
    return {parse_armor_class(label), label, *best_it};
}

bool ArmorClassifier::is_ignored(const ClassificationResult& result) const {
    if (!std::isfinite(result.confidence) || result.confidence < config_.confidence_threshold) {
        return true;
    }
    if (result.armor_class == ArmorClass::Negative) {
        return true;
    }
    for (const auto& ignored : config_.ignore_classes) {
        if (ignored == result.label || parse_armor_class(ignored) == result.armor_class) {
            return true;
        }
    }
    return false;
}

void ArmorClassifier::classify(const cv::Mat& bgr, std::vector<ArmorDetection>& detections) const {
    if (!enabled() || detections.empty()) return;
    auto it = detections.begin();
    while (it != detections.end()) {
        const cv::Mat roi = extract_roi(bgr, it->keypoints, config_);
        if (roi.empty()) {
            it = detections.erase(it);
            continue;
        }
        const auto result = classify_roi(roi);
        if (is_ignored(result)) {
            it = detections.erase(it);
            continue;
        }
        it->armor_class = result.armor_class;
        it->class_label = result.label;
        it->class_confidence = result.confidence;
        ++it;
    }
}

}  // namespace ekf
