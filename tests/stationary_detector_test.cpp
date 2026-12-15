#include "stationary_detector.hpp"
#include <array>
#include <source_location>
#include <stdexcept>
#include <string>

void check(bool ok, std::source_location loc=std::source_location::current()) {
    if (!ok) throw std::runtime_error("Stationary detector check failed at line "+std::to_string(loc.line()));
}

int main() {
    using namespace ekf;
    StationaryConfig config;
    config.enabled = true;
    StationaryDetector detector(config);
    const auto observe = [&](double t, cv::Vec3d position, std::size_t slot=0) {
        return detector.observe(t,std::array{StationaryMeasurement{slot,position,std::nullopt}});
    };
    for (int i=0;i<60;++i) check(!observe(i/60.0,{1,2,3}));
    for (int i=60;i<180;++i) observe(i/60.0,{1,2,3});
    check(detector.stationary());
    // 固定锚点退出判据独立于滤波速度，实际缓慢位移也不能永久锁死。
    for (int i=180;i<240;++i) observe(i/60.0,{1+0.2*(i/60.0-3),2,3});
    check(!detector.stationary());
    detector.reset();
    for (int i=0;i<180;++i) observe(i/60.0,{1,2,3});
    check(detector.stationary());
    observe(3.0,{2,2,3},1);
    check(!detector.stationary());
    detector.reset();
    for (int i=0;i<180;++i) observe(i/60.0,{1,2,3});
    detector.advance(3.3);
    check(!detector.stationary());
    detector.reset();
    for (int i=0;i<240;++i) observe(i/60.0,{1+0.08*i/60.0,2,3});
    check(!detector.stationary());
    config.enter_speed = config.exit_speed;
    try { StationaryDetector invalid(config); } catch (const std::invalid_argument&) { return 0; }
    throw std::runtime_error("Invalid config accepted");
}
