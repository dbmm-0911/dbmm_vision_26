#include "gimbal_mpc.hpp"
#include <algorithm>
#include <cmath>
#include <deque>
#include <iostream>
#include <numbers>
#include <random>
#include <stdexcept>

namespace {
constexpr double dt = 1.0/120;
constexpr double degrees = 180/std::numbers::pi;
cv::Matx33d rotation(cv::Vec2d angle) {
    const auto forward = ekf::sight_direction(angle);
    const cv::Vec3d right(std::sin(angle[0]),-std::cos(angle[0]),0);
    const auto down = forward.cross(right);
    return {right[0],down[0],forward[0], right[1],down[1],forward[1], right[2],down[2],forward[2]};
}
struct Pose {
    int tick;
    cv::Matx33d rotation;
    cv::Vec3d origin, pivot;
};
struct Pid { double kp, ki, kd, limit; };

void run_case(Pid yaw_pid, Pid pitch_pid, int delay_ticks, bool moving) {
    ekf::GimbalConfig config;
    config.control_period_seconds = 2*dt; // One control update per 60 Hz camera frame.
    ekf::GimbalFollower follower(config);
    ekf::GimbalFeedback feedback(config);
    cv::Vec2d angle{0.1,0.05}, command=angle, previous{}, integral{};
    cv::Vec2d previous_command=command, command_rate{};
    std::deque<Pose> samples;
    std::mt19937 rng(42);
    std::normal_distribution<double> noise(0,moving ? 0.0005 : 0);
    int measured=0, issued=0;
    double square_error=0, peak=0, previous_time=0, previous_elapsed=0;
    for (int k=0; k<960; ++k) {
        const double time=k*dt;
        const cv::Vec3d pivot(0,moving ? 0.1*time : 0,0);
        const auto r=rotation(angle);
        const auto origin=pivot+r*cv::Vec3d(0.06,0.002,-0.196);
        // 60 Hz 相机、120 Hz 伺服，增加一帧抖动；目标只在几厘米范围内运动。
        if (k%2==0 && (!moving || k%18!=0)) {
            const auto measured_rotation=rotation(angle+cv::Vec2d(noise(rng),noise(rng)));
            samples.push_back({k,measured_rotation,origin,pivot});
        }
        if (!samples.empty() && samples.front().tick<=k-delay_ticks) {
            const auto pose=samples.front(); samples.pop_front();
            if (!feedback.record(std::llround(pose.tick*dt*1e9),pose.rotation,pose.origin,pose.pivot))
                throw std::runtime_error("Rejected closed-loop feedback");
            std::vector<ekf::XYZState> reference(config.mpc.horizon);
            for (int i=0; i<config.mpc.horizon; ++i) {
                const double t=time+(i+1)*config.mpc.dt;
                reference[i] = moving
                    ? ekf::XYZState{{4,0.03*std::sin(0.8*t),0.02*std::sin(0.7*t)},
                                    {0,0.024*std::cos(0.8*t),0.014*std::cos(0.7*t)}}
                    : ekf::XYZState{{4,0,0},{}};
            }
            const double age=(k-pose.tick)*dt;
            if (auto plan=follower.update(std::llround(time*1e9),feedback.state(),reference,feedback.observer(age))) {
                command=plan->command_angle;
                const double elapsed=issued ? time-previous_time : config.control_period();
                const auto rate=(command-previous_command)/elapsed;
                for (int axis=0; axis<2; ++axis) {
                    if (std::abs(command[axis]-previous_command[axis]) > config.max_rate[axis]*elapsed+1e-8 ||
                        std::abs(rate[axis]-command_rate[axis]) > config.max_acceleration[axis]*(elapsed+previous_elapsed)*0.5+1e-8)
                        throw std::runtime_error("Discontinuous gimbal command");
                }
                previous_command=command;
                command_rate=rate;
                previous_time=time;
                previous_elapsed=elapsed;
                ++issued;
            }
        }
        const Pid axes[]{yaw_pid,pitch_pid};
        for (int axis=0; axis<2; ++axis) {
            const auto& p=axes[axis];
            const double error=std::remainder(command[axis]-angle[axis],2*std::numbers::pi);
            integral[axis]=std::clamp(integral[axis]+error*dt,-0.5,0.5);
            const double rate=std::clamp(p.kp*error+p.ki*integral[axis]+p.kd*(error-previous[axis])/dt,-p.limit,p.limit);
            previous[axis]=error;
            angle[axis]+=rate*dt;
        }
        angle[1]=std::clamp(angle[1],-0.785,0.785);
        const cv::Vec3d truth(4,moving ? 0.03*std::sin(0.8*time) : 0,moving ? 0.02*std::sin(0.7*time) : 0);
        const auto sight=ekf::line_of_sight({truth,{}},{origin,{}},angle[0]).angle;
        const double error=cv::norm(sight-angle)*degrees;
        if (k>480) { square_error+=error*error; peak=std::max(peak,error); ++measured; }
    }
    const double rmse=std::sqrt(square_error/measured);
    std::cout << "Kp=" << yaw_pid.kp << '/' << pitch_pid.kp << " delay_ms=" << delay_ticks*dt*1000
              << " moving=" << moving << " settled_RMSE_deg=" << rmse << " peak_deg=" << peak << '\n';
    if (!std::isfinite(rmse) || rmse>(moving ? 0.6 : 0.2) || peak>(moving ? 1.2 : 0.5) || issued<100)
        throw std::runtime_error("Delayed gimbal loop failed to settle");
}
}  // namespace

int main() {
    // 同时覆盖实际 config.toml 的高增益参数和 Rust 默认参数。
    for (int delay : {0,8,12,18}) {
        run_case({50,0,0.1,100},{50,0,0.1,100},delay,false);
        run_case({12,0.5,0.35,20},{10,0.5,0.3,12},delay,false);
    }
    run_case({50,0,0.1,100},{50,0,0.1,100},12,true);
}
