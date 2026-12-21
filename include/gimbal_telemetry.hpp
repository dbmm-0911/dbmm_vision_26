#pragma once
#include <opencv2/core.hpp>
#include <cstdint>
namespace ekf {
struct GimbalTelemetry {
    std::uint64_t timestamp_ns=0;
    bool following=false,simulator=false,fire_authorized=false;
    cv::Vec2d local_angle{};
    double pitch_limit=0;
    cv::Vec4d parent_wxyz{1,0,0,0},mount_wxyz{1,0,0,0};
    std::uint32_t shots=0,hits=0;
};
}
