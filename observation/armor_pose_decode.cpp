#include "armor_pose_detector.hpp"
#include <opencv2/dnn.hpp>
#include <algorithm>
#include <cmath>
#include <stdexcept>
namespace ekf {
namespace {constexpr int kKeypointCount=4,kValuesPerKeypoint=3,kPredictionWidth=17;}
std::vector<ArmorDetection> decode_armor_pose_output(const cv::Mat& output,const DetectorConfig& config,
    cv::Size source_size,float scale,int pad_x,int pad_y) {
    if (output.empty() || output.dims < 2 || output.dims > 3) {
        throw std::runtime_error("unexpected YOLO pose output rank");
    }
    // 每个候选固定含 17 个值，候选数 N 由模型输出决定。支持 [1, 17, N] 和 [1, N, 17]。
    const int rows = output.dims == 3 ? output.size[1] : output.size[0];
    const int columns = output.dims == 3 ? output.size[2] : output.size[1];
    const bool channels_first = rows == kPredictionWidth;
    if (!channels_first && columns != kPredictionWidth) {
        throw std::runtime_error("unexpected YOLO pose output shape (expected 17 values per candidate)");
    }
    const int candidate_count = channels_first ? columns : rows;
    const float* values = output.ptr<float>();
    // 统一访问候选维优先和属性维优先两种布局，后续解码共用同一套逻辑。
    const auto at = [&](int candidate, int channel) {
        return channels_first ? values[channel * candidate_count + candidate]
                              : values[candidate * kPredictionWidth + channel];
    };

    std::vector<cv::Rect> boxes;
    std::vector<float> scores;
    std::vector<std::array<cv::Point2f, kKeypointCount>> keypoints;
    std::vector<int> original_candidates;
    for (int i = 0; i < candidate_count; ++i) {
        const float confidence = at(i, 4);
        if (!std::isfinite(confidence) || confidence < config.confidence_threshold) {
            continue;
        }
        // 坐标先减去填边再除以缩放比例，宽高只需要除以缩放比例。
        const float center_x = (at(i, 0) - pad_x) / scale;
        const float center_y = (at(i, 1) - pad_y) / scale;
        const float width = at(i, 2) / scale;
        const float height = at(i, 3) / scale;
        if (!std::isfinite(center_x) || !std::isfinite(center_y) ||
            !std::isfinite(width) || !std::isfinite(height) || width <= 0.0F || height <= 0.0F) {
            continue;
        }
        // 先在浮点域裁剪到图像范围再转 int，避免极大有限浮点（如 1e30F）触发浮点转整型 UB。
        const float max_x = static_cast<float>(source_size.width - 1);
        const float max_y = static_cast<float>(source_size.height - 1);
        const float x0 = center_x - width * 0.5F;
        const float y0 = center_y - height * 0.5F;
        const float x1 = center_x + width * 0.5F;
        const float y1 = center_y + height * 0.5F;
        if (x1 <= 0.0F || y1 <= 0.0F || x0 >= max_x || y0 >= max_y) {
            continue;
        }
        const int left = static_cast<int>(std::clamp(std::round(x0), 0.0F, max_x));
        const int top = static_cast<int>(std::clamp(std::round(y0), 0.0F, max_y));
        const int right = static_cast<int>(std::clamp(std::round(x1), 0.0F, max_x));
        const int bottom = static_cast<int>(std::clamp(std::round(y1), 0.0F, max_y));
        if (right <= left || bottom <= top) {
            continue;
        }

        std::array<cv::Point2f, kKeypointCount> points;
        bool finite_keypoints = true;
        for (int keypoint = 0; keypoint < kKeypointCount; ++keypoint) {
            const int base = 5 + keypoint * kValuesPerKeypoint;
            const float kx = (at(i, base) - pad_x) / scale;
            const float ky = (at(i, base + 1) - pad_y) / scale;
            if (!std::isfinite(kx) || !std::isfinite(ky)) {
                finite_keypoints = false;
                break;
            }
            points[keypoint] = {kx, ky};
        }
        if (!finite_keypoints) {
            continue;
        }
        boxes.emplace_back(left, top, right - left, bottom - top);
        scores.push_back(confidence);
        keypoints.push_back(points);
        original_candidates.push_back(i);
    }

    // 非极大值抑制（NMS）在映射回原图的检测框上去除重叠候选。
    std::vector<int> kept;
    cv::dnn::NMSBoxes(boxes, scores, config.confidence_threshold, config.nms_threshold, kept);
    std::vector<ArmorDetection> detections;
    detections.reserve(kept.size());
    // NMS 返回的是过滤后候选的下标，框、角点与分数均按同一批索引读取。
    for (const int index : kept) {
        ArmorDetection detection;
        detection.confidence = scores[index];
        detection.box = boxes[index];
        for (int keypoint = 0; keypoint < kKeypointCount; ++keypoint) {
            const auto& point = keypoints[index][keypoint];
            detection.keypoints[keypoint] = {
                std::clamp(point.x, 0.0F, static_cast<float>(source_size.width - 1)),
                std::clamp(point.y, 0.0F, static_cast<float>(source_size.height - 1))};
            const float keypoint_score = at(original_candidates[index], 5 + keypoint * kValuesPerKeypoint + 2);
            detection.keypoint_confidence[keypoint] = std::isfinite(keypoint_score)
                ? std::clamp(keypoint_score, 0.0F, 1.0F)
                : 0.0F;
        }
        detection.network_keypoints=detection.keypoints;detection.network_keypoint_confidence=detection.keypoint_confidence;
        detections.push_back(detection);
    }
    return detections;
}

} // namespace ekf
