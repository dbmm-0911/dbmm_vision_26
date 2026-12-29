#pragma once
#include "observation_frame.hpp"
#include "gimbal_mpc.hpp"
#include "aim_reference.hpp"
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>

namespace ekf {
// Owns a copy of the posterior, never a pointer into the visual thread's mutable EKF.
struct ControlInput {
    RobotTracker target;
    std::uint64_t frame_ns, observation_ns, sequence;
    CameraTransform camera;
    // Optional steady-clock capture times. Keep original UTC stamps for recording.
    std::uint64_t steady_frame_ns=0, steady_observation_ns=0;
    ArmorClass target_class = ArmorClass::Unknown;
    std::uint64_t order_time() const { return steady_frame_ns ? steady_frame_ns : frame_ns; }
};
struct ControlReport {
    std::uint64_t source_sequence=0, tick_steady_ns=0;
    bool feedback_valid=false;
    std::optional<GimbalPlan> plan;
    GimbalState feedback;
    std::optional<GimbalMotion> motion;
    std::string status="Waiting for target / synchronized pose";
    std::uint64_t frame_ns=0, observation_ns=0, command_ns=0, sent_ns=0;
    std::uint64_t control_ns=0, reference_start_ns=0;
    std::vector<AimSample> aim;
    bool muzzle_assumed_camera=false;
    double reference_ms=0;
    double frame_age=0, observation_age=0, tick_interval=0, lateness=0;
    std::uint64_t skipped_ticks=0;
};
// Convert the capture stamp once, before using it for EKF dt and freshness checks.
std::optional<std::uint64_t> capture_steady_ns(std::uint64_t capture, std::uint64_t wall,
                                              std::uint64_t steady, double timeout);
// Fallback clock bridge for callers providing only UTC timestamps.
class ClockBridge {
public:
    bool observe(std::uint64_t steady_ns,std::uint64_t unix_ns);
    std::uint64_t unixAt(std::uint64_t steady_ns) const;
private:
    std::uint64_t steady_=0,unix_=0;
    bool ready_=false;
};

class ControlScheduler {
public:
    using Send=std::function<void(std::uint64_t,cv::Vec2d,double)>;
    using ReadFeedback=std::function<std::optional<CameraFrame>()>;
    using Observe=std::function<void(const ControlReport&)>;
    ControlScheduler(GimbalConfig config,Send send,ReadFeedback read_feedback = {}, Observe observe = {});
    ~ControlScheduler();
    void publish(ControlInput input);
    void clear(const std::string& reason);
    ControlReport report() const;
    void stop();
private:
    void run(std::stop_token token);
    GimbalConfig config_;
    Send send_;
    ReadFeedback read_feedback_;
    Observe observe_;
    mutable std::mutex mutex_;
    std::condition_variable_any wake_;
    std::optional<ControlInput> input_;
    ControlReport report_;
    std::uint64_t generation_=0;
    std::jthread worker_; // Last member: all shared state exists before the thread starts.
};
} // namespace ekf
