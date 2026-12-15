#include "xy_simulation.hpp"
#include <source_location>
#include <string>
#include <limits>
#include <stdexcept>

void check(bool ok, std::source_location loc = std::source_location::current()) {
    if (!ok) throw std::runtime_error("XY MPC check failed at line " + std::to_string(loc.line()));
}

template<class F>
void expect_invalid(F f) {
    try { f(); } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("Expected invalid_argument");
}

int main() {
    using namespace ekf;
    XYMpcConfig c;
    c.horizon = 1;
    c.dt = 0.5;
    XYState state{{1,2},{0.2,-0.4}};
    std::vector<XYState> ref(1, {{1.2,1.7},{0.3,-0.5}});
    const auto one = XYMpc(c).solve(state,ref);
    const double b = 0.5*c.dt*c.dt;
    const auto expected = ((ref[0].position-state.position-state.velocity*c.dt)*(c.position_weight*b)
        + (ref[0].velocity-state.velocity)*(c.velocity_weight*c.dt)) /
        (c.position_weight*b*b+c.velocity_weight*c.dt*c.dt+c.acceleration_weight);
    check(one.converged && cv::norm(one.acceleration-expected) < 1e-4);

    c = {};
    XYMpc controller(c);
    expect_invalid([&]{ controller.solve(state,ref); });
    ref.assign(c.horizon, {{3,-2},{}});
    for (int k = 0; k < 120; ++k) {
        auto plan = controller.solve(state,ref);
        check(plan.converged);
        state = plan.predicted.front();
    }
    check(cv::norm(state.position-ref.front().position) < 0.001);
    check(cv::norm(state.velocity) < 0.001);

    c.max_iterations = 1;
    state = {{0,0},{c.max_speed,-c.max_speed}};
    ref.assign(c.horizon, {{-100,100},{}});
    auto limited = XYMpc(c).solve(state,ref);
    check(!limited.converged && limited.iterations == 1);
    for (auto s : limited.predicted) {
        check(cv::norm(s.velocity,cv::NORM_INF) <= c.max_speed);
        check(cv::norm(s.velocity-state.velocity,cv::NORM_INF) <= c.max_acceleration*c.dt+1e-10);
        check(cv::norm(s.position-state.position-(s.velocity+state.velocity)*(0.5*c.dt)) < 1e-10);
        state = s;
    }
    ref.back().position[0] = std::numeric_limits<double>::quiet_NaN();
    expect_invalid([&]{ controller.solve(state,ref); });
    c.dt = 0;
    expect_invalid([&]{ XYMpc invalid(c); });

    XYSimulation regular, irregular;
    const auto waiting = regular.panel();
    auto sample = [](XYSimulation& sim, int ms) {
        sim.record(ms*1000000ULL, {3.0 + ms*0.0005, -4.0 + ms*0.00025});
    };
    for (int ms = 0; ms <= 12000; ms += 50) sample(regular,ms);
    sample(irregular,0);
    for (int ms = 0; ms < 12000; ms += 200) {
        sample(irregular,ms+17);
        sample(irregular,ms+200);
    }
    check(regular.history().size() == 201 && irregular.history().size() == 201);
    const auto last = regular.history().back();
    check(std::abs(last.time-12.0) < 1e-9);
    check(cv::norm(last.reference-cv::Vec2d(9.0,-1.0)) < 1e-9);
    check(cv::norm(last.position-irregular.history().back().position) < 1e-8);
    check(last.error < 0.5);
    std::vector<cv::Vec2d> forecast(20);
    for (int i=0; i<20; ++i) forecast[i] = last.reference + cv::Vec2d(0.1,0.1)*(i+1);
    check(cv::norm(regular.panel(),regular.panel(forecast),cv::NORM_INF) > 0);
    check(regular.history().back().position == last.position);
    XYSimulation startup;
    sample(startup,0);
    sample(startup,49);
    check(startup.history().size() == 1);
    sample(startup,50);
    check(startup.history().size() == 2 && startup.history().back().position[0] > 3.0);
    check(cv::norm(waiting,regular.panel(),cv::NORM_INF) > 0);
    sample(regular,11999);
    check(regular.history().size() == 201);
    sample(regular,14000);
    check(regular.history().size() == 1);
    regular.reset();
    check(regular.history().empty());
    for (int i=0;i<=40;++i) regular.record(i*50000000ULL,{1,-2});
    check(regular.history().back().error < 1e-9);
    check(!regular.panel().empty());
}
