#pragma once
#include "gimbal_mpc.hpp"
#include "aim_config.hpp"
#include <deque>

namespace ekf {
struct TimedAngleCommand { std::uint64_t apply_ns;cv::Vec2d angle; };
struct AxisDynamics {cv::Matx22d a;cv::Vec2d b;};
// Angle-command closed-loop surrogate: theta'=omega; omega'=(K*(u-theta)-omega)/tau.
AxisDynamics actuator_dynamics(double gain,double tau,double seconds);
class ActuatorMpc {
public:
    ActuatorMpc(GimbalConfig config,ActuatorConfig actuator);
    void reset();
    GimbalPlan solve(std::uint64_t now,const GimbalState& feedback,std::span<const GimbalState> reference,double submission_delay_seconds=0);
    // Record only an actually sent command, using its real send time.
    void sent(std::uint64_t timestamp_ns,cv::Vec2d angle);
private:
    GimbalConfig config_;
    ActuatorConfig actuator_;
    std::deque<TimedAngleCommand> queue_;
    cv::Vec2d last_command_{};
    bool ready_=false;
};
} // namespace ekf
