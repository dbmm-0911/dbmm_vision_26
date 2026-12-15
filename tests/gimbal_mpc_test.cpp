#include "gimbal_mpc.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numbers>
#include <random>
#include <source_location>
#include <stdexcept>
#include <string>

namespace {
using namespace ekf;
void check(bool ok, std::source_location loc = std::source_location::current()) {
    if (!ok) throw std::runtime_error("Gimbal check failed at line "+std::to_string(loc.line()));
}
template<class F> void invalid(F f) {
    try { f(); } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("Expected invalid_argument");
}
cv::Matx33d optical_rotation(cv::Vec2d angle) {
    const auto forward = sight_direction(angle);
    const cv::Vec3d right(std::sin(angle[0]),-std::cos(angle[0]),0);
    const auto down = forward.cross(right);
    return {right[0],down[0],forward[0], right[1],down[1],forward[1], right[2],down[2],forward[2]};
}
void valid_plan(GimbalState current, const GimbalPlan& plan, const GimbalConfig& c) {
    check(plan.predicted.size() == static_cast<std::size_t>(c.mpc.horizon));
    for (const auto& s : plan.predicted) {
        for (int axis = 0; axis < 2; ++axis) {
            const double a = (s.rate[axis]-current.rate[axis])/c.mpc.dt;
            check(std::abs(s.rate[axis]) <= c.max_rate[axis]+1e-9);
            check(std::abs(a) <= c.max_acceleration[axis]+1e-8);
            check(std::abs(s.angle[axis]-current.angle[axis]-(s.rate[axis]+current.rate[axis])*0.5*c.mpc.dt) < 1e-10);
            if (axis == 1) {
                check(s.angle[axis] >= c.min_pitch-1e-10 && s.angle[axis] <= c.max_pitch+1e-10);
                if (std::abs(a) > 1e-10) {
                    const double t = -current.rate[axis]/a;
                    if (t > 0 && t < c.mpc.dt) {
                        const double extremum = current.angle[axis]+current.rate[axis]*t+0.5*a*t*t;
                        check(extremum >= c.min_pitch-1e-9 && extremum <= c.max_pitch+1e-9);
                    }
                }
            }
        }
        current = s;
    }
    check(plan.command_angle[1] >= c.min_pitch && plan.command_angle[1] <= c.max_pitch);
}
}  // namespace

int main() {
    using namespace ekf;
    constexpr double pi = std::numbers::pi;
    const XYZState observer{{1,-2,0.4},{0.1,-0.2,0.05}};
    const XYZState target{{4,1,1.5},{0.6,0.3,-0.1}};
    const auto los = line_of_sight(target,observer,0);
    constexpr double h = 1e-5;
    auto future = target, moved = observer;
    future.position += target.velocity*h;
    moved.position += observer.velocity*h;
    const auto numerical = (line_of_sight(future,moved,los.angle[0]).angle-los.angle)/h;
    check(cv::norm(numerical-los.rate) < 1e-5);
    check(cv::norm(sight_direction(los.angle)-(target.position-observer.position)/cv::norm(target.position-observer.position)) < 1e-12);
    invalid([&]{ line_of_sight({}, {},0); });
    invalid([&]{ line_of_sight({{0,0,1},{}},{},0); });

    GimbalConfig c;
    GimbalMpc solver(c);
    GimbalState state{};
    const cv::Vec2d goal(0.8,0.3);
    std::vector<XYZState> reference(c.mpc.horizon,{sight_direction(goal)*4,{}});
    for (int i = 0; i < 100; ++i) {
        const auto plan = solver.solve(state,reference);
        check(plan.converged);
        valid_plan(state,plan,c);
        state = plan.predicted.front();
    }
    check(cv::norm(state.angle-goal) < 0.001 && cv::norm(state.rate) < 0.001);

    state = {{pi-0.01,0},{}};
    reference.assign(c.mpc.horizon,{sight_direction({-pi+0.02,0})*4,{}});
    auto plan = solver.solve(state,reference);
    check(plan.acceleration[0] > 0 && std::abs(plan.reference.back().angle[0]-state.angle[0]) < 0.04);

    // 参考越过俯仰限位；从限位附近向外运动时，连一步内部的极值也不得越界。
    reference.assign(c.mpc.horizon,{sight_direction({0,1.0})*4,{}});
    state = {{0,c.max_pitch-0.0008},{0,0.1}};
    plan = solver.solve(state,reference);
    check(plan.pitch_limited && plan.acceleration[1] < 0);
    valid_plan(state,plan,c);
    state = {};
    for (int i = 0; i < 100; ++i) {
        const auto limited = solver.solve(state,reference);
        valid_plan(state,limited,c);
        state = limited.predicted.front();
    }
    check(std::abs(state.angle[1]-c.max_pitch) < 0.001);
    invalid([&]{ solver.solve({{0,c.max_pitch},{0,0.2}},reference); });
    const auto recovery = solver.solve({{0,c.max_pitch+0.02},{}},reference);
    check(recovery.recovering && recovery.command_angle[1] <= c.max_pitch);

    // 迭代被限制时仍须返回满足角度、角速度和角加速度约束的计划。
    c.mpc.max_iterations = 1;
    GimbalMpc fallback(c);
    std::mt19937 rng(42);
    std::uniform_real_distribution<double> angle(c.min_pitch,c.max_pitch), unit(-1,1);
    for (int i = 0; i < 200; ++i) {
        state = {{unit(rng)*pi,angle(rng)},{unit(rng)*c.max_rate[0],0}};
        const double distance = std::min(state.angle[1]-c.min_pitch,c.max_pitch-state.angle[1]);
        state.rate[1] = unit(rng)*std::min(c.max_rate[1],std::sqrt(2*c.max_acceleration[1]*distance));
        const auto limited = fallback.solve(state,reference);
        valid_plan(state,limited,c);
    }

    GimbalFeedback feedback;
    check(feedback.record(0,optical_rotation({pi-0.01,0.1}),{1,2,3},cv::Vec3d(1,2,3)));
    check(feedback.record(50'000'000,optical_rotation({-pi+0.01,0.11}),{1.01,2,3},cv::Vec3d(1.01,2,3)));
    check(feedback.state().angle[0] > pi && feedback.state().rate[0] > 0);
    check(feedback.observer().velocity[0] > 0);
    check(!feedback.record(50'000'000,optical_rotation({0,0}),{}));
    check(feedback.record(500'000'000,optical_rotation({0,0}),{}));
    check(cv::norm(feedback.state().rate) == 0);
    invalid([&]{ feedback.state(0.3); });
    auto bad_rotation = optical_rotation({0,0});
    bad_rotation(0,0) = std::numeric_limits<double>::quiet_NaN();
    check(!feedback.record(600'000'000,bad_rotation,{}) && !feedback.ready());

    // 只有光心随云台转动时，底座平移速度必须为零。
    feedback.reset();
    for (int i = 0; i < 20; ++i) {
        const auto r = optical_rotation({0.02*i,0.1});
        check(feedback.record(i*20'000'000ULL,r,r*cv::Vec3d(0.06,0.002,-0.196),cv::Vec3d{}));
        check(cv::norm(feedback.observer().velocity) < 1e-12);
    }

    // 持续指令轨迹不能用延迟反馈的角速度重新初始化，重复/提前调用也不能多走一步。
    GimbalFollower follower;
    reference.assign(c.mpc.horizon,{sight_direction({0.1,0.05})*4,{}});
    const auto first = follower.update(0,{},reference);
    check(first.has_value());
    check(!follower.update(49'000'000,{{},{3,2}},reference));
    const auto second = follower.update(50'000'000,{{},{-3,-2}},reference);
    check(second.has_value() && cv::norm(second->command_angle-first->predicted.front().angle) < 1e-12);
    check(!follower.update(50'000'000,{},reference));
    invalid([&]{ follower.update(100'000'000,{},std::span<const XYZState>{}); });
    const auto after_invalid = follower.update(100'000'000,{},reference);
    check(after_invalid.has_value() && cv::norm(after_invalid->command_angle-second->predicted.front().angle) < 1e-12);
    const GimbalState reacquired{{0.02,0.01},{2,1}};
    const auto restarted = follower.update(1'000'000'000,reacquired,reference);
    check(restarted.has_value() && cv::norm(restarted->command_angle-reacquired.angle) < 1e-12);

    c = {};
    c.min_pitch = c.max_pitch;
    invalid([&]{ GimbalMpc bad(c); });
    c = {};
    c.max_rate[1] = 0;
    invalid([&]{ GimbalMpc bad(c); });
}
