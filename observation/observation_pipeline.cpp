#include "observation_pipeline.hpp"

#include "frame_time.hpp"
#include "light_bar_refinement.hpp"

#include <opencv2/calib3d.hpp>

namespace ekf {

ObservationPipeline::ObservationPipeline(const AppConfig& config)
    : light_bar_(config.detector.light_bar), calibration_(config.pnp),
      prior_timeout_(config.gimbal.timeout_seconds), coordinates_(config.camera),
      solver_(calibration_) {}

void ObservationPipeline::reset() {
    coordinates_.reset();
}

void ObservationPipeline::process(const CameraFrame& frame, std::vector<ArmorDetection>& detections,
                                  const RobotTracker& tracker, double dt, ObservationResult& result,
                                  ObservationTrace* trace) {
    if (trace) trace->raw_detections = detections;
    const auto started = imca::Clock::now();
    refine_armor_keypoints(frame.bgr, detections, light_bar_);
    if (trace) trace->refined_detections = detections;
    const auto refined = imca::Clock::now();
    result.refinement_ms = imca::milliseconds(started, refined);

    // 即使没有检测框，仍发布本帧相机位姿，供跟踪预测和显示使用。
    result.camera = coordinates_.camera_transform(frame);
    result.measurements.clear();
    result.outlines.clear();
    if (trace) trace->pnp.assign(detections.size(), std::nullopt);

    if (result.camera && !detections.empty()) {
        const auto& camera = *result.camera;
        result.measurements.reserve(detections.size());
        result.outlines.reserve(detections.size());
        const PosePriors priors(calibration_, camera, tracker, dt, dt < prior_timeout_);
        for (std::size_t i = 0; i < detections.size(); ++i) {
            const auto& detection = detections[i];
            const auto pose = solver_.solve(detection, priors.nearest(detection), priors.yaw_constraint());
            if (!pose) continue;
            if (trace) trace->pnp[i] = pose;
            cv::Matx33d model_to_optical;
            cv::Rodrigues(pose->pose.rvec, model_to_optical);
            const auto rotation = camera.rotation * model_to_optical;
            result.measurements.push_back(coordinates_.measurement(*pose, camera, rotation));
            result.outlines.push_back(outline(result.measurements.back().center,
                rotation * cv::Vec3d(1, 0, 0), rotation * cv::Vec3d(0, 1, 0), calibration_));
        }
    }
    result.pose_ms = imca::milliseconds(refined);
}

}  // namespace ekf
