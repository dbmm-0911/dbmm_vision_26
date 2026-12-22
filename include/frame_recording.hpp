#pragma once

#include "gimbal_mpc.hpp"
#include "aim_reference.hpp"
#include "observation_pipeline.hpp"
#include <filesystem>
#include <fstream>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>
#include <functional>

namespace ekf {

struct ProcessingRecord {
    ObservationTrace observation;
    std::vector<PlateMeasurement> measurements;
    std::vector<PlateMatch> matches;
    std::optional<CameraTransform> camera;
    std::optional<TrackerSnapshot> tracker;
    std::optional<GimbalPlan> plan;
    GimbalState feedback;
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
    void write(const CameraFrame& frame, const ProcessingRecord& record);
    const std::filesystem::path& directory() const { return directory_; }
private:
    std::filesystem::path directory_;
    std::ofstream index_;
    bool images_ = true;
    std::uint64_t image_every_=1;
};

// 有界队列隔离磁盘写入；队满丢弃最旧的待录帧，退出时排空。
class AsyncFrameRecorder {
public:
    AsyncFrameRecorder(const std::filesystem::path& root, const std::filesystem::path& config);
    ~AsyncFrameRecorder();
    void write(const CameraFrame& frame, const ProcessingRecord& record);
    void finish();
    void preview_csv(std::string text);
    void screenshot(std::string filename, const cv::Mat& image);
    const std::filesystem::path& directory() const { return recorder_.directory(); }
private:
    std::mutex finish_mutex_;
    FrameRecorder recorder_;
    std::mutex mutex_;
    std::condition_variable changed_;
    void enqueue(std::function<void()> job);
    std::ofstream preview_;
    std::deque<std::function<void()>> queue_;
    bool closing_=false;
    std::exception_ptr error_;
    std::uint64_t dropped_=0;
    std::jthread worker_;
};

std::string frame_key(std::uint64_t sequence, std::uint64_t timestamp_ns);

}  // namespace ekf
