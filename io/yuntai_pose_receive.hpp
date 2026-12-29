#pragma once

#include "serial_port.hpp"
#include "yuntai_checksum.hpp"

#include <array>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace io {

// 12 个小端 float32：帧头、9 个测量值、时间戳和校验和。
struct Hi229Pose {
    static constexpr float head = 170.0f;
    static constexpr std::size_t frame_size = 48;

    float olj_pitch = 0.0f;  // 度，抬头为负。
    float olj_yaw = 0.0f;  // 映射自下位机第三个角度字段。
    float olj_roll = 0.0f; // 映射自下位机第二个角度字段。
    float jsd_pitch = 0.0f;
    float jsd_yaw = 0.0f;
    float jsd_roll = 0.0f;
    float a_pitch = 0.0f;
    float a_yaw = 0.0f;
    float a_roll = 0.0f;
    float timestamp = 0.0f;  // 保留发送端原值，不与主机时钟混用。
    std::uint64_t received_ns = 0;  // 主机 steady_clock 纳秒，仅本地记录，不占协议字节。

    std::uint64_t synchronized_ns = 0;  // 下位机毫秒映射到 steady_clock。

    std::array<double, 4> orientation_wxyz() const;
};

struct Hi229SerialConfig {
    std::string device = "/dev/ttyACM0";
    int baud = 115200;
    std::size_t buffer_capacity = 256;
};

class Hi229Serial {
public:
    using Clock = std::chrono::steady_clock;

    explicit Hi229Serial(const Hi229SerialConfig& config);
    Hi229Serial(std::shared_ptr<SerialPort> port, std::size_t buffer_capacity);
    ~Hi229Serial() = default;
    Hi229Serial(const Hi229Serial&) = delete;
    Hi229Serial& operator=(const Hi229Serial&) = delete;

    // 顺序消费未读帧。缓冲满时覆盖最早的数据。0 表示不等待，负数表示一直等待。
    bool read_pose(Hi229Pose& pose, int timeout_ms = 100);

    struct Bracket {
        Hi229Pose before;
        std::optional<Hi229Pose> after;
    };
    struct Diagnostics {
        std::uint64_t clock_reset_count = 0;
        std::uint64_t timestamp_regression_count = 0;
        std::optional<Hi229Pose> latest;
        // 当前可查询段。空段时以下值均为零，年龄为查询时间减最老映射时间。
        std::size_t history_count = 0;
        std::uint64_t oldest_mapped_ns = 0;
        std::int64_t oldest_age_ns = 0;
        std::uint64_t history_span_ns = 0;
    };
    std::optional<Bracket> bracket_at(Clock::time_point capture,
                                      std::chrono::nanoseconds max_age,
                                      Diagnostics* diagnostics = nullptr) const;

    // 非阻塞查询取图时刻之前（含该时刻）的最新姿态，与 read_pose 的读指针独立。
    std::optional<Hi229Pose> pose_at(Clock::time_point capture,
                                     std::chrono::nanoseconds max_age) const;

private:
    void receive(std::stop_token stop);
    void receive_session(std::stop_token stop, const SerialPort::Handle& session);
    void publish(std::span<Hi229Pose> batch, std::uint64_t received_ns);

    std::vector<Hi229Pose> history_;
    std::shared_ptr<SerialPort> port_;
    mutable std::mutex mutex_;
    std::condition_variable changed_;
    std::uint64_t written_ = 0;
    std::uint64_t consumed_ = 0;
    std::weak_ptr<SerialPort::Session> session_;
    std::uint64_t disconnects_ = 0;
    std::uint64_t segment_start_ = 0;  // FIFO 保留原始包，时间查询仅看本段。
    std::uint64_t previous_segment_end_ns_ = 0;
    std::uint64_t reset_count_ = 0;
    std::uint64_t regression_count_ = 0;
    bool recovering_ = false;
    std::jthread worker_;
};

}  // namespace io
