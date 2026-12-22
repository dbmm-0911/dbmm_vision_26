#pragma once

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>

#include <opencv2/core/mat.hpp>

namespace ekf {

struct CameraInputConfig {
    int width = 1280;
    int height = 1024;
    std::chrono::milliseconds poll_interval{1};
    std::string serial_device = "/dev/ttyUSB0";
    int serial_baud = 115200;
    std::size_t serial_buffer_capacity = 64;
    std::chrono::milliseconds serial_max_age{50};
    std::size_t serial_send_buffer_capacity = 8;
};

// 同一反馈包中的原始测量值，保留下位机的单位和正方向。
struct GimbalMotion {
    struct Axes { float pitch, yaw, roll; };
    Axes angular_velocity;
    Axes angular_acceleration;
    float device_timestamp;
    std::uint64_t received_ns;
    std::uint64_t synchronized_ns = 0;
};

struct CameraPose {
    std::uint64_t sequence;
    std::uint64_t timestamp_ns;
    std::array<double, 3> position;
    std::array<double, 4> orientation_wxyz;
};

/// 本地 BGR 图像及匹配到该帧的位姿。
struct CameraFrame {
    std::chrono::steady_clock::time_point processing_started;
    std::chrono::steady_clock::time_point color_convert_started;
    double color_convert_ms = 0.0;
    double capture_wait_ms = 0.0;
    std::uint64_t sequence = 0;
    // Unix 纳秒时间戳，对应主机相机取图时间。
    std::uint64_t timestamp_ns = 0;
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    cv::Mat bgr;
    std::optional<CameraPose> axis_origin;
    std::optional<CameraPose> gimbal_pose;
    std::optional<CameraPose> camera_pose;
    std::optional<CameraPose> muzzle_pose;
    std::optional<GimbalMotion> motion;
};

}  // namespace ekf
