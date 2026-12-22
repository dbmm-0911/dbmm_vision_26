#include "aim_reference.hpp"
#include "app_config.hpp"
#include <cmath>
#include <numbers>
#include <source_location>

using namespace ekf;

static void check(bool ok, std::source_location at=std::source_location::current()) {
    if (!ok) throw std::runtime_error("Reference check at line "+std::to_string(at.line()));
}

int main(int argc, char** argv) {
    check(argc==2);
    const auto app=load_config(argv[1]);
    AimConfig cfg;
    const auto hit=ballistic_intercept([](double){return cv::Vec3d(10,0,0);},{},{},cfg,0);
    check(hit && std::abs(hit->sight.angle[1]-.5*std::asin(cfg.gravity*10/std::pow(cfg.projectile_speed,2)))<1e-10);
    check(!ballistic_intercept([](double){return cv::Vec3d(1000,0,0);},{},{},cfg,0));
    cfg.gravity=0;
    // Two roots in separate grid intervals. Preserve the first crossing.
    const auto first=ballistic_intercept([](double t){
        return cv::Vec3d(25*t+(t-.2)*(t-.7),0,0);
    },{},{},cfg,0);
    check(first && std::abs(first->flight_seconds-.2)<1e-11);
    const auto end=ballistic_intercept([](double){return cv::Vec3d(75,0,0);},{},{},cfg,0);
    check(end && end->flight_seconds==3);

    RobotTracker tracker(app.tracker);
    constexpr double pi=std::numbers::pi;
    check(bool(tracker.initialize({{{4,0,0},pi,1,std::nullopt}})));
    const auto center=tracker.center(), arm=tracker.plates()[0].center-center;
    for(int i=1;i<=60;++i) {
        const double t=i*.02,a=.6*t;
        tracker.predict(.02);
        const auto p=center+cv::Vec3d(0,.3*t,0)+cv::Vec3d(
            std::cos(a)*arm[0]-std::sin(a)*arm[1],std::sin(a)*arm[0]+std::cos(a)*arm[1],arm[2]);
        check(tracker.update(tracker.joint_observation({{p,pi+a,1,std::nullopt}},tracker.plates(),{{0,0}})));
    }
    for (double t : {0.,.01,.2,.4,1.,3.}) for(int slot=0;slot<4;++slot)
        check(cv::norm(tracker.predicted_plate_normal(slot,t)-tracker.predicted_plate(slot,t).outward_normal())<1e-12);
    AimReferenceGenerator gen(app.gimbal.aim);
    const auto samples=gen.generate(tracker,1,1,40,.01,{},0);
    check(samples.size()==40);
    for(const auto& sample:samples) {
        check(sample.residual_m<1e-9);
        const auto expected=tracker.plates((sample.launch_ns-1)*1e-9+sample.flight_seconds)[sample.slot];
        check(cv::norm(sample.target_position-expected.center)<1e-10);
    }
}
