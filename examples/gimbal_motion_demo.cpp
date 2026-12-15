// 三维目标 + 带噪位置 EKF + 云台 MPC；内层 PID 使用当前 Talos config.toml 的 50/0/0.1 参数。
#include "motion_source.hpp"
#include "gimbal_mpc.hpp"
#include "gimbal_view.hpp"
#include "detail/xyz_plot.hpp"
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <algorithm>
#include <chrono>
#include <deque>
#include <iostream>
#include <numbers>
#include <random>

namespace {
using namespace ekf;
using namespace ekf::demo;
constexpr char window[] = "Gimbal tracking | 3D target + EKF + MPC";
const cv::Vec3d offset(4,0,0.6);
constexpr double degrees = 180/std::numbers::pi;

cv::Matx33d optical_rotation(cv::Vec2d angle) {
    const auto forward = sight_direction(angle);
    const cv::Vec3d right(std::sin(angle[0]),-std::cos(angle[0]),0);
    const auto down = forward.cross(right);
    return {right[0],down[0],forward[0], right[1],down[1],forward[1], right[2],down[2],forward[2]};
}

struct Sample { cv::Vec3d truth, measurement; double error; };

struct Demo {
    GimbalConfig config;
    GimbalFollower solver{config};
    GimbalFeedback feedback{config};
    Motion motion{{{0,0,0},{0.85,0.48,0.6}},{0.35,-0.3,0.45}};
    MotionEKF filter;
    std::mt19937 rng, sensor_rng;
    std::normal_distribution<double> noise{0,force_sigma}, measurement_noise{0,sensor_sigma};
    GimbalState actual{{-0.3,-0.1},{}};
    cv::Vec2d integral{}, previous_error{};
    GimbalPlan plan;
    std::deque<Sample> history;
    int tick = 0;

    explicit Demo(unsigned seed, GimbalConfig options = {})
        : config(options), solver(config), feedback(config), rng(seed), sensor_rng(seed^0xa51c9e37u) { update(); }

    void update() {
        const auto truth = motion.body.position+offset;
        const cv::Vec3d measurement = truth+cv::Vec3d(measurement_noise(sensor_rng),measurement_noise(sensor_rng),measurement_noise(sensor_rng));
        filter.observe(measurement-offset);
        if (!feedback.record(tick*50'000'000ULL,optical_rotation(actual.angle),{}))
            throw std::runtime_error("Invalid demo feedback");
        std::array<XYZState,steps> reference;
        auto predicted = filter.mean;
        // 与目标状态相同的时钟，未来随机扰动取条件期望零。
        std::vector<XYZState> future{{predicted.body.position+offset,predicted.body.velocity}};
        const int extra = static_cast<int>(config.command_delay_seconds/dt);
        const double alpha = config.command_delay_seconds/dt-extra;
        for (int i = 0; i < steps+extra+1; ++i) {
            predicted.advance({});
            future.push_back({predicted.body.position+offset,predicted.body.velocity});
        }
        for (int i = 0; i < steps; ++i) {
            const auto& a = future[i+extra+1];
            const auto& b = future[i+extra+2];
            reference[i] = {a.position+(b.position-a.position)*alpha,a.velocity+(b.velocity-a.velocity)*alpha};
        }
        auto next = solver.update(tick*50'000'000ULL,feedback.state(),reference);
        if (!next) throw std::runtime_error("Unexpected demo command cadence");
        plan = std::move(*next);
        const auto direction = truth/cv::norm(truth);
        const double error = std::atan2(cv::norm(sight_direction(actual.angle).cross(direction)),sight_direction(actual.angle).dot(direction));
        history.push_back({truth,measurement,error});
        if (history.size() > 201) history.pop_front();
    }

    void step() {
        constexpr int substeps = 6;
        constexpr double subdt = dt/substeps;
        // Talos PID 闭合实际角度环；外层 MPC 每 50 ms 更新连续的角度参考轨迹。
        for (int i = 0; i < substeps; ++i) {
            for (int axis = 0; axis < 2; ++axis) {
                const double error = std::remainder(plan.command_angle[axis]-actual.angle[axis],2*std::numbers::pi);
                integral[axis] = std::clamp(integral[axis]+error*subdt,-0.5,0.5);
                const double derivative = (error-previous_error[axis])/subdt;
                previous_error[axis] = error;
                constexpr double kp = 50, ki = 0, kd = 0.1, max_rate = 100;
                actual.rate[axis] = std::clamp(kp*error+ki*integral[axis]+kd*derivative,-max_rate,max_rate);
                actual.angle[axis] += actual.rate[axis]*subdt;
            }
            actual.angle[1] = std::clamp(actual.angle[1],-0.785,0.785);
        }
        motion.advance({noise(rng),noise(rng),noise(rng)});
        ++tick;
        update();
    }

    cv::Mat render(bool paused) const {
        const cv::Scalar white(245,241,232), muted(180,165,146), gold(70,190,255), cyan(212,221,42), purple(231,159,211);
        cv::Mat world(900,600,CV_8UC3,cv::Scalar(34,24,17));
        const auto text = [&](int x,int y,const std::string& s,double size,cv::Scalar color,int width=1) {
            cv::putText(world,s,{x,y},cv::FONT_HERSHEY_SIMPLEX,size,color,width,cv::LINE_AA);
        };
        text(26,48,"GIMBAL TRACKING",0.9,white,2);
        text(26,88,"3D target / fixed gimbal origin",0.65,muted);
        std::vector<cv::Vec3d> points{{}};
        for (const auto& s : history) { points.push_back(s.truth); points.push_back(s.measurement); }
        std::vector<cv::Vec3d> forecast;
        auto future = filter.mean;
        for (int i = 0; i < steps; ++i) { future.advance({}); forecast.push_back(future.body.position+offset); }
        points.insert(points.end(),forecast.begin(),forecast.end());
        const detail::XYZPlot plot(world,{45,145,500,420},points);
        for (std::size_t i = 1; i < history.size(); ++i)
            cv::line(world,plot(history[i-1].truth),plot(history[i].truth),purple,3,cv::LINE_AA);
        for (const auto& s : history) cv::circle(world,plot(s.measurement),1,muted,-1,cv::LINE_AA);
        auto start = filter.mean.body.position+offset;
        for (const auto& p : forecast) { cv::line(world,plot(start),plot(p),gold,2,cv::LINE_AA); start = p; }
        const auto target = history.back().truth;
        cv::arrowedLine(world,plot({}),plot(sight_direction(actual.angle)*cv::norm(target)),cyan,3,cv::LINE_AA,0,0.06);
        cv::circle(world,plot({}),7,cyan,-1,cv::LINE_AA);
        cv::circle(world,plot(target),7,purple,-1,cv::LINE_AA);
        text(26,618,"Angular error / truth",0.65,muted);
        text(26,672,cv::format("%.3f deg",history.back().error*degrees),1.2,cyan,2);
        double peak = 0.5/degrees;
        for (const auto& s : history) peak = std::max(peak,s.error);
        const auto p = [&](std::size_t i) { return cv::Point(565-cvRound((history.size()-1-i)*2.5),790-cvRound(85*history[i].error/peak)); };
        for (std::size_t i = 1; i < history.size(); ++i) cv::line(world,p(i-1),p(i),cyan,2,cv::LINE_AA);
        text(26,839,cv::format("Time %.2f s    %s",tick*dt,paused ? "PAUSED" : "RUNNING"),0.62,white);
        text(26,880,"Space: pause   R: reset   Esc/Q: exit",0.6,muted);
        const auto angles = gimbal_panel(&plan,feedback.state(),dt,"MPC outer loop + Talos-style inner PID");
        cv::Mat combined;
        cv::hconcat(world,angles,combined);
        return combined;
    }
};

int verify(const char* png) {
    Demo demo(42);
    double square_error = 0;
    int unconverged = 0;
    for (int i = 0; i < 400; ++i) {
        if (!demo.plan.converged) ++unconverged;
        if (i >= 40) square_error += demo.history.back().error*demo.history.back().error;
        demo.step();
        if (i == 159 && png && !cv::imwrite(png,demo.render(false))) return 1;
    }
    const double rmse = std::sqrt(square_error/360)*degrees;
    std::cout << "400 steps, " << unconverged << " iteration limits, angular RMSE after acquisition: " << rmse << " deg\n";
    return !(std::isfinite(rmse) && rmse < 2.0 && unconverged == 0 && demo.history.size() == 201 && !demo.render(false).empty());
}
}  // namespace

int main(int argc,char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--test") return verify(nullptr);
    if (argc == 3 && std::string(argv[1]) == "--snapshot") return verify(argv[2]);
    if (argc != 1) return 2;
    using Clock = std::chrono::steady_clock;
    using namespace std::chrono_literals;
    std::random_device seed;
    Demo demo(seed());
    bool paused = false;
    cv::namedWindow(window,cv::WINDOW_NORMAL);
    cv::resizeWindow(window,1000,750);
    cv::imshow(window,demo.render(false));
    auto next = Clock::now()+50ms;
    while (true) {
        const int key = cv::waitKey(5);
        if (key == 27 || key == 'q' || key == 'Q' || cv::getWindowProperty(window,cv::WND_PROP_VISIBLE) == 0) break;
        if (key == ' ' || key == 'r' || key == 'R') {
            if (key == ' ') paused = !paused;
            else demo = Demo(seed());
            next = Clock::now()+50ms;
            cv::imshow(window,demo.render(paused));
        }
        if (!paused && Clock::now() >= next) {
            demo.step();
            next += 50ms;
            if (Clock::now()-next > 250ms) next = Clock::now()+50ms;
            cv::imshow(window,demo.render(false));
        }
    }
    return 0;
}
