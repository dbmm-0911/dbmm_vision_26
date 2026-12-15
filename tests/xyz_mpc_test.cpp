#include "xyz_simulation.hpp"
#include <array>
#include <cmath>
#include <limits>
#include <source_location>
#include <stdexcept>
#include <string>

namespace {
void check(bool ok, std::source_location loc = std::source_location::current()) {
    if (!ok) throw std::runtime_error("XYZ MPC check failed at line " + std::to_string(loc.line()));
}

template<class F>
void expect_invalid(F f) {
    try { f(); } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("Expected invalid_argument");
}

void check_plan(ekf::XYZState state, const ekf::XYZPlan& plan, const ekf::XYZMpcConfig& c) {
    check(plan.predicted.size() == static_cast<std::size_t>(c.horizon));
    check(cv::norm(plan.acceleration,cv::NORM_INF) <= c.max_acceleration+1e-10);
    check(cv::norm((plan.predicted.front().velocity-state.velocity)/c.dt-plan.acceleration) < 1e-10);
    for (const auto& next : plan.predicted) {
        check(cv::norm(next.velocity,cv::NORM_INF) <= c.max_speed+1e-10);
        check(cv::norm(next.velocity-state.velocity,cv::NORM_INF) <= c.max_acceleration*c.dt+1e-10);
        check(cv::norm(next.position-state.position-(next.velocity+state.velocity)*(0.5*c.dt)) < 1e-10);
        state = next;
    }
}
}  // namespace

int main() {
    using namespace ekf;
    XYZMpcConfig c{.horizon=1,.dt=0.5};
    XYZState state{{1,2,-1},{0.2,-0.4,0.3}};
    std::vector<XYZState> ref(1,{{1.2,1.7,-0.7},{0.3,-0.5,0.6}});
    const auto one = XYZMpc(c).solve(state,ref);
    // 与无约束单步二次优化的解析解比较，三轴均使用非零数据。
    const double b = 0.5*c.dt*c.dt;
    const auto expected = ((ref[0].position-state.position-state.velocity*c.dt)*(c.position_weight*b)
        +(ref[0].velocity-state.velocity)*(c.velocity_weight*c.dt)) /
        (c.position_weight*b*b+c.velocity_weight*c.dt*c.dt+c.acceleration_weight);
    check(one.converged && cv::norm(one.acceleration-expected) < 1e-4);
    check_plan(state,one,c);

    c = {};
    XYZMpc controller(c);
    ref.assign(c.horizon,{{3,-2,1.5},{}});
    for (int k = 0; k < 160; ++k) {
        const auto plan = controller.solve(state,ref);
        check(plan.converged);
        check_plan(state,plan,c);
        state = plan.predicted.front();
    }
    check(cv::norm(state.position-ref.front().position) < 0.001);
    check(cv::norm(state.velocity) < 0.001);

    // 仅竖直参考改变时，XY 保持静止，Z 在首个控制周期响应。
    state = {};
    ref.assign(c.horizon,{});
    const auto stationary = controller.solve(state,ref);
    for (int i = 0; i < c.horizon; ++i) {
        const double t = (i+1)*c.dt;
        ref[i] = {{0,0,0.4*t},{0,0,0.4}};
    }
    const auto rising = controller.solve(state,ref);
    check(rising.converged && rising.acceleration[2] > 0.1);
    check(std::abs(rising.acceleration[0])+std::abs(rising.acceleration[1]) < 1e-10);
    check(cv::norm(stationary.acceleration) < 1e-10);
    // 保持首个参考相同，仅改变后续高度，首步也应改变，验证使用整个预测域。
    auto later = ref;
    for (int i = 1; i < c.horizon; ++i) later[i].position[2] += 0.05*i;
    check(controller.solve(state,later).acceleration[2] > rising.acceleration[2]+0.05);

    // 三维螺旋参考，验证动态跟踪、全部约束和积分一致性。
    state = {{0.7,0,0},{}};
    double error_sum = 0;
    for (int k = 0; k < 240; ++k) {
        for (int i = 0; i < c.horizon; ++i) {
            const double t = (k+i+1)*c.dt;
            ref[i] = {{0.7*std::cos(0.6*t),0.7*std::sin(0.6*t),0.15*t},
                      {-0.42*std::sin(0.6*t),0.42*std::cos(0.6*t),0.15}};
        }
        const auto plan = controller.solve(state,ref);
        check(plan.converged);
        check_plan(state,plan,c);
        state = plan.predicted.front();
        if (k > 40) error_sum += cv::norm(state.position-ref.front().position);
    }
    check(error_sum/199 < 0.04 && state.position[2] > 1.7);

    c.max_iterations = 1;
    state = {{0,0,0},{c.max_speed,-c.max_speed,c.max_speed}};
    ref.assign(c.horizon,{{-100,100,-100},{}});
    const auto limited = XYZMpc(c).solve(state,ref);
    check(!limited.converged && limited.iterations == 1);
    check_plan(state,limited,c);
    expect_invalid([&]{ controller.solve({{},{0,0,2.01}},ref); });
    ref.back().velocity[2] = std::numeric_limits<double>::infinity();
    expect_invalid([&]{ controller.solve(state,ref); });
    ref.pop_back();
    expect_invalid([&]{ controller.solve(state,ref); });
    state.position[2] = std::numeric_limits<double>::quiet_NaN();
    expect_invalid([&]{ controller.solve(state,ref); });
    for (double invalid : {0.0,-0.1,std::numeric_limits<double>::infinity()}) {
        c = {};
        c.dt = invalid;
        expect_invalid([&]{ XYZMpc solver(c); });
    }
    c = {};
    c.horizon = 257;
    expect_invalid([&]{ XYZMpc solver(c); });

    XYZSimulation regular, irregular;
    const auto waiting = regular.panel();
    const auto sample = [](XYZSimulation& simulation, int ms) {
        const double t = ms*0.001;
        const cv::Vec3d velocity(0.25,-0.15,0.2);
        const cv::Vec3d position = cv::Vec3d(3,-4,0.5)+velocity*t;
        std::array<XYZState,XYZSimulation::steps> forecast;
        for (int i = 0; i < XYZSimulation::steps; ++i)
            forecast[i] = {position+velocity*((i+1)*XYZSimulation::dt),velocity};
        simulation.record(ms*1'000'000ULL,{position,velocity},forecast);
    };
    for (int ms = 0; ms <= 12000; ms += 50) sample(regular,ms);
    sample(irregular,0);
    for (int ms = 0; ms < 12000; ms += 200) {
        sample(irregular,ms+17);
        sample(irregular,ms+200);
    }
    check(regular.history().size() == 201 && irregular.history().size() == 201);
    const auto last = regular.history().back();
    check(std::abs(last.time-12) < 1e-9 && last.error < 0.02);
    check(cv::norm(last.platform.position-irregular.history().back().platform.position) < 1e-8);
    check(regular.panel().size() == cv::Size(600,900));
    check(cv::norm(waiting,regular.panel(),cv::NORM_INF) > 0);
    check(regular.history().back().platform.position == last.platform.position);
    sample(regular,12000);
    sample(regular,11999);
    check(regular.history().size() == 201);
    sample(regular,14000);
    check(regular.history().size() == 1 && regular.plan().predicted.empty());
    regular.reset();
    check(regular.history().empty());
    for (int i = 0; i <= 40; ++i) regular.record(i*50'000'000ULL,{{1,-2,0.3},{}});
    check(regular.history().back().error < 1e-9);
    check(regular.plan().converged);
    expect_invalid([&]{ regular.record(3'000'000'000ULL,{},std::array<XYZState,1>{}); });
    regular.record(3'000'000'000ULL,{{0,0,std::numeric_limits<double>::quiet_NaN()},{}});
    check(regular.history().empty() && regular.plan().predicted.empty());

    XYZSimulation startup;
    sample(startup,0);
    sample(startup,49);
    check(startup.history().size() == 1);
    sample(startup,50);
    check(startup.history().size() == 2 && startup.history().back().platform.position[2] > 0.5);

    XYZSimulation anticipating, holding;
    anticipating.record(0,{});
    holding.record(0,{});
    std::array<XYZState,XYZSimulation::steps> upcoming{};
    for (int i = 1; i < XYZSimulation::steps; ++i) upcoming[i].position[2] = 0.02*i;
    anticipating.record(50'000'000,{},upcoming);
    holding.record(50'000'000,{});
    check(anticipating.plan().acceleration[2] > 0.1);
    check(cv::norm(holding.plan().acceleration) < 1e-10);
}
