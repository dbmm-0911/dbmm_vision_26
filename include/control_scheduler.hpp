#pragma once
#include "observation_frame.hpp"
#include "gimbal_mpc.hpp"
#include "aim_reference.hpp"
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>

namespace ekf {
// Shift only a nearby control tick. The fire gate checks the actual dispatch interval.
inline std::chrono::steady_clock::duration cooldown_tick_shift(
    std::chrono::steady_clock::duration remaining, std::chrono::steady_clock::duration period) {
    using namespace std::chrono;
    // Leave 2 ms for the solve and cap the phase change at 1/8 of a tick.
    if(remaining<=milliseconds(2) || remaining>period/8+milliseconds(2))return {};
    return remaining-milliseconds(2);
}
// Owns a copy of the posterior, never a pointer into the visual thread's mutable EKF.
struct ControlInput {
    RobotTracker target;
    std::uint64_t frame_ns, observation_ns, sequence;
    CameraTransform camera;
    bool fire_observation_eligible=false;
    // Optional steady-clock capture times. Keep original UTC stamps for IPC and recording.
    std::uint64_t steady_frame_ns=0, steady_observation_ns=0;
    bool fast_spin=false;
    unsigned qualified_slots=0;
    std::array<std::uint64_t,4> qualified_ns{}, qualified_since{};
    std::uint64_t order_time() const { return steady_frame_ns ? steady_frame_ns : frame_ns; }
};
struct ControlReport {
    std::optional<GimbalPlan> plan;
    GimbalState feedback;
    std::string status="Waiting for target / synchronized pose";
    std::uint64_t frame_ns=0, observation_ns=0, command_ns=0, sent_ns=0;
    std::uint64_t control_ns=0, reference_start_ns=0;
    std::vector<AimSample> aim;
    bool muzzle_assumed_camera=false;
    bool mechanical_reachable=true;
    FireDecision fire;
    int fire_slot=-1;
    bool spin_hold=false;
    GimbalState joint_feedback;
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
    using FireSend=std::function<void(std::uint64_t,cv::Vec2d,double,bool)>;
    ControlScheduler(GimbalConfig config,Send send);
    ControlScheduler(GimbalConfig config,FireSend send);
    ~ControlScheduler();
    void publish(ControlInput input);
    void clear(const std::string& reason);
    ControlReport report() const;
    void stop();
private:
    void run(std::stop_token token);
    GimbalConfig config_;
    FireSend send_;
    mutable std::mutex mutex_;
    std::condition_variable_any wake_;
    std::optional<ControlInput> input_;
    ControlReport report_;
    std::uint64_t generation_=0;
    std::jthread worker_; // Last member: all shared state exists before the thread starts.
};
} // namespace ekf
