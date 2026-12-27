#include "observation_pipeline.hpp"

#include "frame_time.hpp"
#include "light_bar_refinement.hpp"

#include <opencv2/calib3d.hpp>

namespace ekf {

ObservationPipeline::ObservationPipeline(const AppConfig& config)
    : light_bar_(config.detector.light_bar),
      classifier_(config.classifier),
      fallback_target_class_(config.fallback_target_class),
      default_mount_pitch_(!config.tracker.slots.empty()
          ? std::optional<double>(config.tracker.slots.front().mount_pitch)
          : std::nullopt),
      outpost_mount_pitch_(config.outpost_tracker && !config.outpost_tracker->slots.empty()
          ? std::optional<double>(config.outpost_tracker->slots.front().mount_pitch)
          : std::nullopt),
      calibration_(config.pnp),
      prior_timeout_(config.gimbal.timeout_seconds), coordinates_(config.camera),
      solver_(calibration_) {}

ObservationPipeline::ObservationPipeline(const AppConfig& config,
                                         ArmorClassifier::ClassifyFn custom_classifier)
    : light_bar_(config.detector.light_bar),
      classifier_(config.classifier, std::move(custom_classifier)),
      fallback_target_class_(config.fallback_target_class),
      default_mount_pitch_(!config.tracker.slots.empty()
          ? std::optional<double>(config.tracker.slots.front().mount_pitch)
          : std::nullopt),
      outpost_mount_pitch_(config.outpost_tracker && !config.outpost_tracker->slots.empty()
          ? std::optional<double>(config.outpost_tracker->slots.front().mount_pitch)
          : std::nullopt),
      calibration_(config.pnp),
      prior_timeout_(config.gimbal.timeout_seconds), coordinates_(config.camera),
      solver_(calibration_) {}

void ObservationPipeline::reset() {
    coordinates_.reset();
}

void ObservationPipeline::process(const CameraFrame& frame, std::vector<ArmorDetection>& detections,
                                  const RobotTracker& tracker, double dt, ObservationResult& result,
                                  ObservationTrace* trace) {
    const std::array<PriorTrackerEntry, 1> single{PriorTrackerEntry{&tracker, ArmorClass::Unknown}};
    process(frame, detections, single, &tracker, dt, result, trace);
}

void ObservationPipeline::process(const CameraFrame& frame, std::vector<ArmorDetection>& detections,
                                  std::span<const PriorTrackerEntry> prior_trackers,
                                  const RobotTracker* yaw_support_tracker,
                                  double dt, ObservationResult& result,
                                  ObservationTrace* trace) {
    if (trace) trace->raw_detections = detections;
    const auto started = imca::Clock::now();
    refine_armor_keypoints(frame.bgr, detections, light_bar_);
    const auto refined = imca::Clock::now();
    result.refinement_ms = imca::milliseconds(started, refined);

    if (classifier_.enabled()) {
        classifier_.classify(frame.bgr, detections);
    } else if (fallback_target_class_ != ArmorClass::Unknown) {
        for (auto& detection : detections) {
            if (detection.armor_class == ArmorClass::Unknown) {
                detection.armor_class = fallback_target_class_;
                detection.class_label = armor_class_name(fallback_target_class_);
                detection.class_confidence = 1.0F;
            }
        }
    }
    if (trace) trace->refined_detections = detections;
    const auto classified = imca::Clock::now();
    result.classification_ms = imca::milliseconds(refined, classified);

    // 即使没有检测框，仍发布本帧相机位姿，供跟踪预测和显示使用。
    result.camera = coordinates_.camera_transform(frame);
    result.measurements.clear();
    result.outlines.clear();
    if (trace) trace->pnp.assign(detections.size(), std::nullopt);

    if (result.camera && !detections.empty()) {
        const auto& camera = *result.camera;
        result.measurements.reserve(detections.size());
        result.outlines.reserve(detections.size());
        const PosePriors priors(calibration_, camera, prior_trackers, yaw_support_tracker,
                                dt, dt < prior_timeout_,
                                default_mount_pitch_, outpost_mount_pitch_);
        for (std::size_t i = 0; i < detections.size(); ++i) {
            const auto& detection = detections[i];
            const auto pose = solver_.solve(detection, priors.nearest(detection),
                                            priors.yaw_constraint(detection.armor_class));
            if (!pose) continue;
            if (trace) trace->pnp[i] = pose;
            cv::Matx33d model_to_optical;
            cv::Rodrigues(pose->pose.rvec, model_to_optical);
            const auto rotation = camera.rotation * model_to_optical;
            auto measured = coordinates_.measurement(*pose, camera, rotation);
            measured.armor_class = detection.armor_class;
            measured.class_confidence = detection.class_confidence;
            result.measurements.push_back(std::move(measured));
            result.outlines.push_back(outline(result.measurements.back().center,
                rotation * cv::Vec3d(1, 0, 0), rotation * cv::Vec3d(0, 1, 0), calibration_));
        }
    }
    result.pose_ms = imca::milliseconds(classified);
}

}  // namespace ekf
