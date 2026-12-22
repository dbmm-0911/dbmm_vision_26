#pragma once

#include "observation_frame.hpp"

#include <optional>
#include <vector>

namespace ekf {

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
    double pose_ms = 0;
};

// 推理结束后在主线程运行。只读上一帧的跟踪状态，不更新跟踪器。
class ObservationPipeline {
public:
    explicit ObservationPipeline(const AppConfig& config);
    void reset();

    // 原地精修 detections，输出缓冲由调用方复用。
    void process(const CameraFrame& frame, std::vector<ArmorDetection>& detections,
                 const RobotTracker& tracker, double dt, ObservationResult& result,
                 ObservationTrace* trace = nullptr);

private:
    LightBarConfig light_bar_;
    PnPConfig calibration_;
    double prior_timeout_;
    ObservationFrame coordinates_;
    PnPSolver solver_;
};

}  // namespace ekf
