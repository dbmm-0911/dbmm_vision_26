// 独立随机运动实验。仅依赖三维 MPC、Eigen 与 OpenCV，不读取外部状态。
#include "xyz_mpc.hpp"
#include "motion_source.hpp"
#include "detail/xyz_plot.hpp"
#include <Eigen/Core>
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <deque>
#include <iostream>
#include <random>
#include <string>
#include <vector>

namespace {
using namespace ekf::demo;
constexpr char window[] = "XYZ motion | EKF + MPC";

struct Sample {
    Point source, actual, observation;
    double error;
};

struct Demo {
    std::mt19937 rng;
    std::mt19937 sensor_rng;
    std::normal_distribution<double> noise{0,force_sigma}, measurement_noise{0,sensor_sigma};
    Motion motion{{{0,0,0},{0.85,0.48,0.6}},{0.35,-0.3,0.45}};
    MotionEKF filter;
    XYZState platform{{-0.35,0.25,-0.2},{}};
    ekf::XYZMpc solver{ekf::XYZMpcConfig{.horizon=steps,.dt=dt}};
    std::array<XYZState,steps> reference;
    std::deque<Sample> history;
    ekf::XYZPlan plan;
    int tick = 0;

    explicit Demo(unsigned seed) : rng(seed), sensor_rng(seed ^ 0xa51c9e37u) { update(); }

    void update() {
        const auto src = motion.body.position;
        const Point observation = src + Point{measurement_noise(sensor_rng),measurement_noise(sensor_rng),measurement_noise(sensor_rng)};
        filter.observe(observation);
        history.push_back({src,platform.position,observation,cv::norm(src-platform.position)});
        if (history.size() > 201) history.pop_front();
        auto predicted = filter.mean;
        for (auto& r : reference) {
            predicted.advance({});
            r = predicted.body;
        }
        plan = solver.solve(platform,reference);
    }

    void step() {
        // 只积分本周期的加速度。真实随机扰动在求解之后才生成。
        platform.position += platform.velocity*dt + (0.5*dt*dt)*plan.acceleration;
        platform.velocity = plan.predicted.front().velocity;  // 保留求解器限速边界的精度。
        motion.advance({noise(rng),noise(rng),noise(rng)});
        ++tick;
        update();
    }

    cv::Mat render(bool paused) const {
        const cv::Scalar ink(244,242,230), muted(186,170,152), grid(66,52,39),
                         gold(70,191,255), cyan(201,222,61), trail(130,122,111), truth(231,159,211), dots(135,107,102);
        cv::Mat im(700,1000,CV_8UC3,cv::Scalar(32,23,15));
        auto text = [&](int x,int y,const std::string& s,double size,cv::Scalar color,int width=1) {
            cv::putText(im,s,{x,y},cv::FONT_HERSHEY_SIMPLEX,size,color,width,cv::LINE_AA);
        };
        auto line = [&](cv::Point a,cv::Point b,cv::Scalar color,int width=1) {
            cv::line(im,a,b,color,width,cv::LINE_AA);
        };
        text(32,47,"3D motion",1.03,ink,2);
        text(340,45,"EKF + MPC   /   20 Hz",0.65,muted);
        text(682,45,paused ? "PAUSED" : "SIM",0.64,paused ? gold : cyan,2);
        text(828,45,cv::format("%7.2f s",tick*dt),0.68,ink);
        line({30,70},{970,70},grid);
        std::vector<Point> points;
        for (const auto& s : history) {
            points.push_back(s.source); points.push_back(s.actual); points.push_back(s.observation);
        }
        points.push_back(filter.mean.body.position);
        for (const auto& r : reference) points.push_back(r.position);
        for (const auto& r : plan.predicted) points.push_back(r.position);
        const ekf::detail::XYZPlot plot(im,{70,110,500,490},points);
        text(48,642,"XYZ equal scale / metres",0.52,muted);
        text(48,672,"Last 10 s + 1 s forecast",0.52,muted);
        for (const auto& s : history)
            cv::circle(im,plot(s.observation),2,dots,-1,cv::LINE_AA);
        for (std::size_t i=1; i<history.size(); ++i)
            line(plot(history[i-1].source),plot(history[i].source),truth,5);
        for (std::size_t i=1; i<history.size(); ++i)
            line(plot(history[i-1].actual),plot(history[i].actual),cyan,3);
        auto planned = platform.position;
        for (const auto& r : plan.predicted) {
            line(plot(planned),plot(r.position),cyan,1);
            cv::circle(im,plot(r.position),2,cyan,-1,cv::LINE_AA);
            planned = r.position;
        }
        auto prev = plot(filter.mean.body.position);
        for (const auto& r : reference) {
            const auto p = plot(r.position);
            line(prev,p,gold,1);
            cv::circle(im,p,3,gold,-1,cv::LINE_AA);
            prev = p;
        }
        cv::drawMarker(im,prev,gold,cv::MARKER_DIAMOND,20,2,cv::LINE_AA);
        cv::circle(im,plot(motion.body.position),7,truth,-1,cv::LINE_AA);
        cv::circle(im,plot(filter.mean.body.position),11,gold,2,cv::LINE_AA);
        cv::circle(im,plot(platform.position),6,cyan,-1,cv::LINE_AA);
        line({631,98},{631,638},grid);
        text(666,122,"TRAJECTORIES",0.61,muted);
        for (int i=0;i<4;++i) {
            const int y = 154+i*32;
            line({666,y},{702,y},std::array{gold,cyan,truth,dots}[i],3);
            text(718,y+6,std::array{"EKF forecast","MPC actual / plan","Ground truth","Observations"}[i],0.59,ink);
        }
        text(666,287,"20 points   /   +0.05 to +1.00 s",0.53,gold);
        text(666,306,cv::format("Z truth %.3f  platform %.3f m",motion.body.position[2],platform.position[2]),0.49,muted);
        line({665,315},{970,315},grid);
        text(666,356,"3D MPC ERROR / TRUTH",0.61,muted);
        text(662,416,cv::format("%.3f m",history.back().error),1.45,cyan,2);
        double peak = 0.1;
        for (const auto& s : history) peak = std::max(peak,s.error);
        auto graph = [&](std::size_t i) {
            return cv::Point(966-cvRound((history.size()-1-i)*1.5),549-cvRound(95*history[i].error/peak));
        };
        line({666,454},{966,454},grid);
        line({666,549},{966,549},grid);
        for (std::size_t i=1;i<history.size();++i) line(graph(i-1),graph(i),cyan,2);
        text(665,573,"-10 s",0.49,muted);
        text(930,573,"now",0.49,muted);
        text(665,446,cv::format("EKF error  %.3f m",cv::norm(filter.mean.body.position-motion.body.position)),0.52,gold);
        text(666,621,plan.converged ? "Converged" : "Iteration limit",0.58,plan.converged ? cyan : gold);
        text(846,621,cv::format("%3d iter",plan.iterations),0.58,muted);
        text(666,672,"Space  pause    R  new    Esc  exit",0.49,muted);
        return im;
    }
};

int check_demo(const char* png) {
    Demo demo(42);
    int failures = 0;
    double measured = 0, filtered = 0, actual = 0, z_travel = 0;
    if (demo.filter.mean.body.position != demo.history.back().observation ||
        demo.filter.mean.body.velocity != Point{}) return 1;
    for (int i=0;i<400;++i) {
        if (!demo.plan.converged) ++failures;
        const auto& sample = demo.history.back();
        measured += cv::norm(sample.observation-sample.source,cv::NORM_L2SQR);
        filtered += cv::norm(demo.filter.mean.body.position-sample.source,cv::NORM_L2SQR);
        actual += sample.error*sample.error;
        Motion forecast = demo.filter.mean;
        for (const auto& r : demo.reference) {
            forecast.advance({});
            if (cv::norm(r.position-forecast.body.position)>1e-10 ||
                cv::norm(r.velocity-forecast.body.velocity)>1e-10) return 1;
        }
        auto previous = demo.platform;
        for (const auto& s : demo.plan.predicted) {
            if (cv::norm(s.velocity,cv::NORM_INF)>2.0+1e-10 ||
                cv::norm(s.velocity-previous.velocity,cv::NORM_INF)>3.0*dt+1e-10 ||
                cv::norm(s.position-previous.position-(s.velocity+previous.velocity)*(0.5*dt))>1e-10) return 1;
            previous = s;
        }
        z_travel += std::abs(demo.motion.body.velocity[2])*dt;
        const auto next = demo.plan.predicted.front();
        demo.step();
        if (cv::norm(demo.platform.position-next.position)>1e-10 ||
            cv::norm(demo.platform.velocity-next.velocity)>1e-10) return 1;
        if (i==159 && png && !cv::imwrite(png,demo.render(false))) return 1;
    }
    std::cout << "400 steps, " << failures << " iteration limits\n";
    std::cout << "3D RMSE (m): measured=" << std::sqrt(measured/400)
              << " filtered=" << std::sqrt(filtered/400)
              << " platform=" << std::sqrt(actual/400) << '\n';
    return !(filtered < measured && std::isfinite(actual) && z_travel > 0.5) || failures || demo.history.size()!=201 || demo.render(false).empty();
}
}  // namespace

int main(int argc,char** argv) {
    if (argc==2 && std::string(argv[1])=="--test") return check_demo(nullptr);
    if (argc==3 && std::string(argv[1])=="--snapshot") return check_demo(argv[2]);
    if (argc!=1) return 2;
    using Clock = std::chrono::steady_clock;
    using namespace std::chrono_literals;
    std::random_device seed;
    Demo demo(seed());
    bool paused = false;
    cv::namedWindow(window,cv::WINDOW_NORMAL);
    auto next = Clock::now()+50ms;
    cv::imshow(window,demo.render(false));
    cv::resizeWindow(window,1000,700);
    while (true) {
        const int key = cv::waitKey(5);
        if (key==27 || key=='q' || key=='Q' || cv::getWindowProperty(window,cv::WND_PROP_VISIBLE)==0) break;
        if (key==' ' || key=='r' || key=='R') {
            if (key==' ') paused = !paused;
            else demo = Demo(seed());
            next = Clock::now()+50ms;
            cv::imshow(window,demo.render(paused));
        }
        if (!paused && Clock::now()>=next) {
            demo.step();
            next += 50ms;
            if (Clock::now()-next>250ms) next = Clock::now()+50ms;
            cv::imshow(window,demo.render(false));
        }
    }
}
