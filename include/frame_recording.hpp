#pragma once

#include "gimbal_mpc.hpp"
#include "aim_reference.hpp"
#include "observation_frame.hpp"
#include <filesystem>
#include <fstream>

namespace ekf {

struct ProcessingRecord {
    std::vector<ArmorDetection> raw_detections;
    std::vector<ArmorDetection> refined_detections;
    // One entry for each refined detection, including rejected PnP results.
    std::vector<std::optional<ArmorObservation>> pnp;
    std::vector<PlateMeasurement> measurements;
    std::vector<PlateMatch> matches;
    std::optional<CameraTransform> camera;
    std::optional<TrackerSnapshot> tracker;
    std::optional<GimbalPlan> plan;
    GimbalState feedback;
    FireDecision fire;
    bool mechanical_reachable=true;
    std::vector<AimSample> aim;
    bool muzzle_assumed_camera = true;
    double reference_ms = 0;
    std::uint64_t command_timestamp_ns = 0;
    std::uint64_t command_sent_timestamp_ns = 0;
    std::uint64_t processing_finished_timestamp_ns = 0;
    std::uint64_t control_source_frame_ns = 0;
    std::uint64_t control_observation_ns = 0;
    std::optional<cv::Vec2d> command_angle;
    std::string tracking_status;
};

// Opt-in, synchronous diagnostic recording. Never opened by the normal unrecorded path.
// Nanosecond timestamps and IDs are decimal strings to avoid JSON double precision loss.
class FrameRecorder {
public:
    explicit FrameRecorder(const std::filesystem::path& root, const std::filesystem::path& config);
    void write(const SimulatorFrame& frame, const ProcessingRecord& record);
    const std::filesystem::path& directory() const { return directory_; }
private:
    std::filesystem::path directory_;
    std::ofstream index_;
    bool images_ = true;
    std::uint64_t image_every_=1;
};

std::string frame_key(std::uint64_t sequence, std::uint64_t timestamp_ns);

}  // namespace ekf
