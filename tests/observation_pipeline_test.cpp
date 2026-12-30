#include "observation_pipeline.hpp"
#include "app_config.hpp"

#include <opencv2/calib3d.hpp>
#include <stdexcept>

namespace {
void check(bool ok, const char* reason) {
    if (!ok) throw std::runtime_error(reason);
}
}

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    auto config = ekf::load_config(argv[1]);
    config.classifier.enabled = false;
    config.camera.use_synchronized_pose = true;
    config.camera.camera_offset_m = {};
    config.camera.optical_to_gimbal = ekf::kOpticalToForwardLeftUp;
    ekf::ObservationPipeline pipeline(config);
    ekf::RobotTracker tracker(config.tracker);
    ekf::ObservationResult result;
    ekf::ObservationTrace trace;
    ekf::CameraFrame frame{};
    frame.bgr = cv::Mat::zeros(config.camera_input.height, config.camera_input.width, CV_8UC3);
    frame.axis_origin = ekf::CameraPose{};
    frame.gimbal_pose = ekf::CameraPose{0,0,{},{1,0,0,0}};

    const float w = config.pnp.width_m / 2, h = config.pnp.height_m / 2;
    const std::vector<cv::Point3f> model{{-w,-h,0},{-w,h,0},{w,h,0},{w,-h,0}};
    ekf::ArmorDetection plate;
    plate.confidence = 1;
    plate.light_refined = true;
    const cv::Vec3d position(0.2, 0.1, 3);
    cv::projectPoints(model, cv::Vec3d(0.1,0.2,0), position, config.pnp.camera_matrix,
                      config.pnp.distortion, plate.keypoints);
    std::vector<ekf::ArmorDetection> detections{plate, plate};
    detections.front().confidence = 0;
    pipeline.process(frame, detections, tracker, 0, result, &trace);
    check(trace.pnp.size() == 2 && !trace.pnp[0] && trace.pnp[1], "PnP trace lost alignment");
    check(result.measurements.size() == 1 && result.outlines.size() == 1, "invalid observation count");
    check(cv::norm(result.measurements[0].center - cv::Vec3d(3,-0.2,-0.1)) < 1e-4, "coordinate conversion");
    check(!tracker.initialized(), "observation updated tracker");

    frame.gimbal_pose.reset();
    pipeline.process(frame, detections, tracker, 0, result, &trace);
    check(!result.camera && result.measurements.empty() && result.outlines.empty(), "stale observations");
    check(trace.pnp.size() == 2 && !trace.pnp[0] && !trace.pnp[1], "stale recorded PnP");
    pipeline.reset();
    frame.axis_origin->position = {1,2,3};
    frame.gimbal_pose = ekf::CameraPose{0,0,{},{1,0,0,0}};
    detections.clear();
    pipeline.process(frame, detections, tracker, 0, result);
    check(result.camera && cv::norm(result.camera->origin) < 1e-9, "reset or empty frame lost pose");
}
