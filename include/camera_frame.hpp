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
    std::size_t serial_buffer_capacity = 256;
    std::chrono::milliseconds serial_max_age{50};
    std::size_t serial_send_buffer_capacity = 8;
    // 同一事件的相机时间减去 IMU 时间，仅用于图像姿态匹配。
    std::chrono::nanoseconds imu_to_camera_offset{};
};

// 同一反馈包中的原始测量值，保留下位机的单位和正方向。
struct GimbalMotion {
    struct Axes { float pitch, yaw, roll; };
    Axes angular_velocity;
    Axes angular_acceleration;
    float device_timestamp;
    std::uint64_t received_ns;
    std::uint64_t synchronized_ns = 0;
    // 图像旋转实际对齐到的时刻。原始反馈为 0，沿用 synchronized_ns。
    std::uint64_t orientation_ns = 0;
    std::uint64_t interpolation_end_ns = 0;
    std::uint64_t imu_query_ns = 0;  // 原始 IMU 时间轴上的查询时刻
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
    std::chrono::steady_clock::time_point captured_at{};
    // captured_at 对应的 Unix 纳秒时间戳，仅用于记录和展示。
    std::uint64_t timestamp_ns = 0;
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    cv::Mat bgr;
    std::optional<CameraPose> axis_origin;
    std::optional<CameraPose> gimbal_pose;
    std::optional<CameraPose> camera_pose;
    std::optional<CameraPose> muzzle_pose;
    std::optional<GimbalMotion> motion;
    // 同一次历史查询的诊断快照。即使没有匹配到姿态，也保留最近的串口样本。
    std::uint32_t camera_ticks_100us = 0;
    std::uint64_t clock_reset_count = 0;
    std::uint64_t timestamp_regression_count = 0;
    float latest_imu_device_ms = 0;
    std::uint64_t latest_imu_received_ns = 0;
    std::size_t imu_history_count = 0;
    std::uint64_t imu_oldest_mapped_ns = 0;
    std::int64_t imu_oldest_age_ns = 0;
    std::uint64_t imu_history_span_ns = 0;
    std::uint64_t latest_imu_mapped_ns = 0;
};

}  // namespace ekf
