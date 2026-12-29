#pragma once

#include "control_scheduler.hpp"
#include "decision_engine.hpp"
#include "aim_reference.hpp"
#include "observation_pipeline.hpp"
#include <atomic>
#include <filesystem>
#include <map>
#include <fstream>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>
#include <functional>

namespace ekf {

struct ProcessingRecord {
    ObservationTrace observation;
    TrackPoolStep pool;
    struct Phase { int height_group; double yaw_rad, yaw_rate_rad_s; };
    std::map<std::uint64_t,Phase> phases;
    std::string decision, reason, aim_mode, control_status;
    std::optional<std::uint64_t> active_track_id;
    bool engage=false, reset=false, feedback_valid=false;
    std::uint64_t control_sequence=0, control_tick_ns=0, feedback_ns=0;
    std::int64_t imu_query_ns=0;
    double dt_s=0, capture_to_tracking_ms=0, inference_ms=0, classification_ms=0, pose_ms=0;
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
    explicit FrameRecorder(const std::filesystem::path& root, const std::filesystem::path& config, bool video=false);
    void write(const CameraFrame& frame, const ProcessingRecord& record);
    const std::filesystem::path& directory() const { return directory_; }
    bool needs_image(std::uint64_t sequence) const { return images_ && sequence%image_every_==0; }
    std::uint64_t video_count() const { return video_count_; }
    void close();
private:
    std::filesystem::path directory_;
    std::ofstream index_, video_;
    std::uint64_t video_count_=0;
    bool video_mode_=false;
    bool images_ = true;
    std::uint64_t image_every_=1;
};

// 有界队列隔离磁盘写入；队满丢弃最旧的待录帧，退出时排空。
class AsyncFrameRecorder {
public:
    AsyncFrameRecorder(const std::filesystem::path& root, const std::filesystem::path& config, bool video=false);
    ~AsyncFrameRecorder();
    void write(const CameraFrame& frame, const ProcessingRecord& record);
    void finish();
    bool active() const { return !failed_.load(); }
    void metadata(const AppConfig& config,const std::filesystem::path& camera_config);
    void skip(const CameraFrame&, std::string reason);
    void control(const ControlReport&) noexcept;
    void preview_csv(std::string text);
    void screenshot(std::string filename, const cv::Mat& image);
    const std::filesystem::path& directory() const { return recorder_.directory(); }
private:
    std::mutex finish_mutex_;
    FrameRecorder recorder_;
    std::mutex mutex_;
    std::condition_variable changed_;
    struct Job {
        std::function<void()> run;
        std::uint64_t sequence, capture_ns;
    };
    void enqueue(std::function<void()> job, std::uint64_t sequence=0, std::uint64_t capture_ns=0);
    void event_locked(std::function<void()> job);
    void skipped_event(std::uint64_t sequence, std::uint64_t capture_ns, std::string reason);
    std::ofstream events_;
    std::deque<std::function<void()>> events_queue_;
    std::atomic<bool> failed_{false};
    std::ofstream preview_;
    std::deque<Job> queue_;
    bool closing_=false;
    std::exception_ptr error_;
    std::uint64_t dropped_=0, written_=0;
    std::atomic<std::uint64_t> dropped_events_{0};
    std::jthread worker_;
};

std::string frame_key(std::uint64_t sequence, std::uint64_t timestamp_ns);

}  // namespace ekf
