#pragma once

#include "armor_classifier.hpp"
#include "observation_frame.hpp"

#include <optional>
#include <vector>

namespace ekf {

struct AppConfig;

struct ObservationPipelineConfig {
    LightBarConfig light_bar;
    ArmorClassifierConfig classifier;
    ArmorClass fallback_target_class;
    std::optional<double> default_mount_pitch;
    std::optional<double> outpost_mount_pitch;
    PnPConfig pnp;
    double prior_timeout;
    CameraTransformConfig camera;
};

// 仅录制时保留。pnp 与精修后的检测一一对应，缺少位姿或解算失败时留空。
struct ObservationTrace {
    std::vector<ArmorDetection> raw_detections;
    std::vector<ArmorDetection> refined_detections;
    std::vector<std::optional<ArmorObservation>> pnp;
};

struct ObservationResult {
    std::optional<CameraTransform> camera;
    std::vector<PlateMeasurement> measurements;
    std::vector<PlateOutline> outlines;
    double refinement_ms = 0;
    double classification_ms = 0;
    double pose_ms = 0;
};

// 推理结束后在主线程运行。只读上一帧的跟踪状态，不更新跟踪器。
class ObservationPipeline {
public:
    explicit ObservationPipeline(const ObservationPipelineConfig& config);
    ObservationPipeline(const ObservationPipelineConfig& config, ArmorClassifier::ClassifyFn custom_classifier);
    // 应用层提供兼容构造函数。
    explicit ObservationPipeline(const AppConfig& config);
    ObservationPipeline(const AppConfig& config, ArmorClassifier::ClassifyFn custom_classifier);
    void reset();

    // 原地精修与分类 detections，输出缓冲由调用方复用。
    void process(const CameraFrame& frame, std::vector<ArmorDetection>& detections,
                 const RobotTracker& tracker, double dt, ObservationResult& result,
                 ObservationTrace* trace = nullptr);
    void process(const CameraFrame& frame, std::vector<ArmorDetection>& detections,
                 std::span<const PriorTrackerEntry> prior_trackers,
                 const RobotTracker* yaw_support_tracker,
                 double dt, ObservationResult& result,
                 ObservationTrace* trace = nullptr);

private:
    ObservationPipeline(ArmorClassifier classifier, const ObservationPipelineConfig& config);

    LightBarConfig light_bar_;
    ArmorClassifier classifier_;
    ArmorClass fallback_target_class_ = ArmorClass::Unknown;
    std::optional<double> default_mount_pitch_;
    std::optional<double> outpost_mount_pitch_;
    PnPConfig calibration_;
    double prior_timeout_;
    ObservationFrame coordinates_;
    PnPSolver solver_;
};

}  // namespace ekf
