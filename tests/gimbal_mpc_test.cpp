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

    // At a single rate, send the first predicted point from the latest feedback.
    GimbalFollower single;
    reference.assign(20,{sight_direction({.1,.05})*4,{}});
    check(single.update(0,{},reference).has_value());
    check(!single.update(49000000,{},reference));
    const GimbalState measured{{.02,.01},{.3,-.2}};
    const auto next=single.update(50000000,measured,reference);
    check(next && cv::norm(next->command_angle-solver.solve(measured,reference).predicted.front().angle)<1e-12);

    // Multiple control ticks per grid step, with a stationary delayed measurement.
    c = {};
    c.control_period_seconds = .001;
    c.mpc.dt = .01;
    c.mpc.horizon = 40;
    c.min_yaw = -(c.max_yaw = pi/2);
    c.min_pitch = -(c.max_pitch = 40*pi/180);
    c.max_rate = cv::Vec2d::all(475*pi/180);
    c.max_acceleration = {190,65};
    c.position_deadband = cv::Vec2d::all(.09*pi/180);
    GimbalFollower follower(c);
    reference.assign(40,{sight_direction({.001,.001})*4,{}});
    check(cv::norm(follower.update(0,{},reference)->command_angle)==0);
    check(!follower.update(999999,{},reference));
    reference.assign(40,{sight_direction({.3,.25})*4,{}});
    invalid([&]{ follower.update(1000000,{},std::span<const XYZState>{}); });
    cv::Vec2d last{};
    for (int step=1; step<=40; ++step) {
        const auto plan = follower.update(step*1000000,{},reference);
        check(plan.has_value());
        for(int axis=0;axis<2;++axis) {
            const double delta = plan->command_angle[axis]-last[axis];
            check(delta>0 && delta<=c.max_rate[axis]*.001);
            if(step==1) check(std::abs(delta-plan->acceleration[axis]*.5e-6)<1e-12);
        }
        last=plan->command_angle;
    }
    for(int axis=0;axis<2;++axis) check(last[axis]>c.position_deadband[axis]);
    reference.assign(40,{sight_direction({-1.8,0})*4,{}});
    const auto reverse=GimbalMpc(c).solve({{1.5,0},{}},reference);
    check(reverse.reference.front().angle[0]==c.min_yaw && reverse.acceleration[0]<0);
    for(double sign : {-1.,1.}) {
        const GimbalState outside{{sign*1.7,sign*.8},{}};
        reference.assign(40,{sight_direction(outside.angle)*4,{}});
        const auto recovery=GimbalMpc(c).solve(outside,reference);
        check(recovery.recovering);
        for(const auto& point:recovery.predicted)
            check(std::abs(point.angle[0])<=c.max_yaw && std::abs(point.angle[1])<=c.max_pitch);
        const auto restarted=follower.update(sign<0?1000000000:2000000000,outside,reference);
        check(cv::norm(restarted->command_angle-cv::Vec2d(sign*c.max_yaw,sign*c.max_pitch))<1e-10);
    }
    c = {};
    c.min_pitch = c.max_pitch;
    invalid([&]{ GimbalMpc bad(c); });
    c = {};
    c.max_rate[1] = 0;
    invalid([&]{ GimbalMpc bad(c); });
}
