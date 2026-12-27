#include "app_config.hpp"
#include "armor_classifier.hpp"
#include "observation_pipeline.hpp"

#include <cmath>
#include <iostream>
#include <source_location>
#include <stdexcept>

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>

using namespace ekf;

namespace {
void check(bool ok, const char* msg, std::source_location at = std::source_location::current()) {
    if (!ok) {
        throw std::runtime_error(std::string(msg) + " at line " + std::to_string(at.line()));
    }
}
}  // namespace

int main(int argc, char** argv) {
    check(argc == 2, "expected config yaml path");
    auto app = load_config(argv[1]);

    // 1. 验证默认配置中的前哨站几何与 LeNet5-focus 分类器默认开启配置。
    check(app.classifier.enabled, "classifier should default to enabled with LeNet5-focus.onnx");
    check(app.classifier.has_objectness, "LeNet5-focus requires has_objectness=1");
    check(app.classifier.input_size == cv::Size(28, 28) && app.classifier.warp_size == cv::Size(28, 28),
          "LeNet5-focus input/warp size should be 28x28");
    check(!app.classifier.binarize, "LeNet5-focus expects grayscale ROI without Otsu binarization");
    check(std::abs(app.classifier.light_bar_height_ratio - 2.0F) < 1e-6F &&
          std::abs(app.classifier.horizontal_crop_ratio) < 1e-6F,
          "LeNet5-focus warp geometry should match {(0,7),(0,21),(28,21),(28,7)}");
    check(app.classifier.labels.size() == 10 &&
          parse_armor_class(app.classifier.labels[0]) == ArmorClass::Negative &&
          parse_armor_class(app.classifier.labels[6]) == ArmorClass::Guard &&
          parse_armor_class(app.classifier.labels[7]) == ArmorClass::Outpost &&
          parse_armor_class(app.classifier.labels[8]) == ArmorClass::Base &&
          parse_armor_class(app.classifier.labels[9]) == ArmorClass::Guard,
          "LeNet5-focus 10-class label table mismatch");
    check(app.outpost_tracker.has_value(), "tracker_outpost missing from config");
    const auto& outpost = *app.outpost_tracker;
    check(outpost.slots.size() == 3, "outpost must have 3 slots");
    check(std::abs(outpost.geometry_mean[0] - 0.275) < 1e-6, "outpost radius mismatch");
    check(std::abs(outpost.slots[0].height_offset - (-0.102)) < 1e-6 &&
          std::abs(outpost.slots[1].height_offset - 0.102) < 1e-6 &&
          std::abs(outpost.slots[2].height_offset) < 1e-6, "outpost staggered heights mismatch");
    for (const auto& s : outpost.slots) {
        check(std::abs(s.mount_pitch - (-15.0 * CV_PI / 180.0)) < 1e-6, "outpost mount pitch should be -15 deg");
    }

    // 2. 验证透视展平 ROI 提取：构造带蓝色灯条和白色中心图案的倾斜装甲板。
    cv::Mat bgr = cv::Mat::zeros(480, 640, CV_8UC3);
    const std::array<cv::Point2f, 4> corners{
        cv::Point2f(240.0F, 210.0F),  // LT
        cv::Point2f(244.0F, 260.0F),  // LB
        cv::Point2f(354.0F, 256.0F),  // RB
        cv::Point2f(350.0F, 206.0F),  // RT
    };
    cv::line(bgr, corners[0], corners[1], {255, 180, 0}, 6);
    cv::line(bgr, corners[3], corners[2], {255, 180, 0}, 6);
    cv::rectangle(bgr, cv::Rect(282, 212, 30, 44), {240, 240, 240}, cv::FILLED);

    // 2a. 默认 LeNet5-focus 模式：28x28 灰度直出，不裁侧灯条、不做 Otsu。
    auto cls_cfg = app.classifier;
    cls_cfg.enabled = true;
    const cv::Mat lenet_roi = ArmorClassifier::extract_roi(bgr, corners, cls_cfg);
    check(!lenet_roi.empty() && lenet_roi.size() == cv::Size(28, 28) && lenet_roi.type() == CV_8UC1,
          "extracted LeNet5-focus ROI has unexpected shape/type");
    check(cv::countNonZero(lenet_roi) > 20, "center glyph lost in LeNet5-focus ROI extraction");

    // 2b. 兼容旧版 Otsu + 侧边灯条裁剪模式。
    auto otsu_cfg = cls_cfg;
    otsu_cfg.binarize = true;
    otsu_cfg.horizontal_crop_ratio = 0.18F;
    const cv::Mat gray_roi = ArmorClassifier::extract_roi(bgr, corners, otsu_cfg);
    check(!gray_roi.empty() && gray_roi.size() == otsu_cfg.input_size && gray_roi.type() == CV_8UC1,
          "extracted grayscale ROI has unexpected shape/type");
    // 中心区域应存在亮像素，而左右灯条已被裁除，最左/最右列不应全亮。
    check(cv::countNonZero(gray_roi) > 20, "center glyph lost in ROI extraction");
    check(cv::countNonZero(gray_roi.col(0)) == 0 && cv::countNonZero(gray_roi.col(gray_roi.cols - 1)) == 0,
          "side light bars were not cropped out");

    auto color_cfg = otsu_cfg;
    color_cfg.grayscale = false;
    const cv::Mat color_roi = ArmorClassifier::extract_roi(bgr, corners, color_cfg);
    check(color_roi.size() == color_cfg.input_size && color_roi.type() == CV_8UC3,
          "extracted color ROI has unexpected shape/type");

    // 启用 Otsu 时的暗场纯噪声误配对，应直接返回空 ROI 且不得调用分类网络。
    cv::Mat dark_noise = cv::Mat::zeros(480, 640, CV_8UC3);
    dark_noise.setTo(cv::Scalar(3, 3, 3));
    dark_noise(cv::Rect(280, 215, 25, 35)).setTo(cv::Scalar(8, 8, 8));
    const cv::Mat dark_roi = ArmorClassifier::extract_roi(dark_noise, corners, otsu_cfg);
    check(dark_roi.empty(), "dark low-contrast ROI was not rejected before classification");
    int dark_network_calls = 0;
    ArmorClassifier dark_guard_classifier(otsu_cfg, [&](const cv::Mat&) -> ClassificationResult {
        ++dark_network_calls;
        return {ArmorClass::Outpost, "outpost", 0.99F};
    });
    ArmorDetection dark_det;
    dark_det.confidence = 0.9F;
    dark_det.light_refined = true;
    dark_det.keypoints = corners;
    dark_det.box = cv::boundingRect(std::vector<cv::Point2f>(corners.begin(), corners.end()));
    std::vector<ArmorDetection> dark_dets{dark_det};
    dark_guard_classifier.classify(dark_noise, dark_dets);
    check(dark_dets.empty() && dark_network_calls == 0,
          "dark blank ROI invoked classifier network or survived filtering");

    // 2c. 真实加载 LeNet5-focus.onnx 并验证全黑无效 ROI 会被 objectness 头拒绝为 Negative。
    ArmorClassifier real_classifier(app.classifier);
    check(real_classifier.enabled(), "real LeNet5-focus.onnx classifier failed to initialize");
    const cv::Mat blank_roi = cv::Mat::zeros(app.classifier.input_size, CV_8UC1);
    const auto blank_res = real_classifier.classify_roi(blank_roi);
    check(blank_res.armor_class == ArmorClass::Negative,
          "real LeNet5-focus.onnx did not reject blank black ROI via objectness gate");
    std::vector<ArmorDetection> real_dark_dets{dark_det};
    real_classifier.classify(dark_noise, real_dark_dets);
    check(real_dark_dets.empty(), "real LeNet5-focus.onnx let dark noise pass classify()");

    // 3. 验证分类器过滤负样本、低置信度和忽略类别。
    int call_index = 0;
    cls_cfg.ignore_classes = {"negative", "2"};
    ArmorClassifier mock_classifier(cls_cfg, [&](const cv::Mat& roi) -> ClassificationResult {
        check(!roi.empty(), "empty ROI passed to classifier");
        switch (call_index++) {
            case 0: return {ArmorClass::Outpost, "outpost", 0.95F};
            case 1: return {ArmorClass::Negative, "negative", 0.99F};
            case 2: return {ArmorClass::Engineer, "2", 0.92F};
            default: return {ArmorClass::Infantry3, "3", 0.40F};  // below 0.70 threshold
        }
    });
    ArmorDetection base_det;
    base_det.confidence = 0.9F;
    base_det.light_refined = true;
    base_det.keypoints = corners;
    base_det.box = cv::boundingRect(std::vector<cv::Point2f>(corners.begin(), corners.end()));
    std::vector<ArmorDetection> dets(4, base_det);
    mock_classifier.classify(bgr, dets);
    check(dets.size() == 1, "classifier failed to filter negative/ignored/low-conf detections");
    check(dets[0].armor_class == ArmorClass::Outpost && dets[0].class_label == "outpost" &&
          std::abs(dets[0].class_confidence - 0.95F) < 1e-6F, "accepted detection class mismatch");

    // 4. 验证 ObservationPipeline 将类别写入 PlateMeasurement，并支持无模型时的 fallback_target_class。
    app.camera.use_synchronized_pose = true;
    app.camera.camera_offset_m = {};
    app.camera.optical_to_gimbal = kOpticalToForwardLeftUp;
    app.classifier.enabled = false;
    app.fallback_target_class = ArmorClass::Outpost;

    ObservationPipeline fallback_pipeline(app);
    RobotTracker empty_tracker(app.tracker);
    ObservationResult result;
    CameraFrame frame{};
    frame.bgr = cv::Mat::zeros(app.camera_input.height, app.camera_input.width, CV_8UC3);
    frame.axis_origin = CameraPose{};
    frame.gimbal_pose = CameraPose{0, 0, {}, {1, 0, 0, 0}};

    const float w = static_cast<float>(app.pnp.width_m / 2), h = static_cast<float>(app.pnp.height_m / 2);
    const std::vector<cv::Point3f> model{{-w, -h, 0}, {-w, h, 0}, {w, h, 0}, {w, -h, 0}};
    ArmorDetection plate;
    plate.confidence = 1.0F;
    plate.light_refined = true;
    plate.light_color = app.detector.light_bar.target_color;
    cv::projectPoints(model, cv::Vec3d(0.0, 0.0, 0.0), cv::Vec3d(0.0, 0.0, 3.0),
                      app.pnp.camera_matrix, app.pnp.distortion, plate.keypoints);
    std::vector<ArmorDetection> one{plate};
    fallback_pipeline.process(frame, one, empty_tracker, 0.0, result);
    check(result.measurements.size() == 1 && result.measurements[0].armor_class == ArmorClass::Outpost,
          "fallback_target_class did not propagate to PlateMeasurement");
    check(result.classification_ms >= 0.0 && result.refinement_ms >= 0.0,
          "missing separated classification_ms timing");

    // 5. 验证 PnP 偏航约束会根据目标类别选择正确的安装俯仰角（前哨站 -15°，步兵 +15°），
    //    即使当前正在跟踪前哨站，新出现的普通车辆也必须使用 +15° 而非继承前哨站的 -15°。
    auto yaw_pnp = app.pnp;
    yaw_pnp.yaw_only_enabled = true;
    const CameraTransform cam{{0, 0, 1, -1, 0, 0, 0, -1, 0}, {0, 0, 0}, std::nullopt};
    RobotTracker active_outpost(*app.outpost_tracker);
    check(bool(active_outpost.initialize({{{3.0, 0.0, 0.0}, CV_PI, 1.0, std::nullopt}})),
          "active outpost init failed");
    const PosePriors priors(yaw_pnp, cam, active_outpost, 0.0, true,
                            app.tracker.slots.front().mount_pitch,
                            app.outpost_tracker->slots.front().mount_pitch);
    const auto car_yaw = priors.yaw_constraint(ArmorClass::Infantry3);
    const auto outpost_yaw = priors.yaw_constraint(ArmorClass::Outpost);
    check(car_yaw && std::abs(car_yaw->mount_pitch - 15.0 * CV_PI / 180.0) < 1e-6,
          "car YawConstraint leaked outpost -15 deg mount_pitch");
    check(outpost_yaw && std::abs(outpost_yaw->mount_pitch - (-15.0 * CV_PI / 180.0)) < 1e-6,
          "outpost YawConstraint mount_pitch should be -15 deg");

    // 启用自定义分类回调时应覆盖 fallback，并剔除 negative。
    app.classifier.enabled = true;
    ObservationPipeline custom_pipeline(app, [](const cv::Mat&) -> ClassificationResult {
        return {ArmorClass::Negative, "negative", 0.98F};
    });
    std::vector<ArmorDetection> neg_only{plate};
    custom_pipeline.process(frame, neg_only, empty_tracker, 0.0, result);
    check(result.measurements.empty(), "ObservationPipeline did not drop negative detection before PnP");

    std::cout << "armor_classifier_test passed\n";
    return 0;
}
