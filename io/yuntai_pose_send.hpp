#pragma once

#include "serial_port.hpp"
#include "yuntai_checksum.hpp"

#include <array>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace io {

// 单字节帧头、pitch 和 yaw 两个小端 float32、单字节累加和。
struct send_pose {
    static constexpr std::size_t frame_size = 10;
    static constexpr std::uint8_t head = yuntai_head;

    float olj_pitch = 0.0f;  // 度，抬头为负。

    float olj_yaw = 0.0f;
};

struct YuntaiPoseSenderConfig {
    std::string device = "/dev/ttyACM0";
    int baud = 115200;
    std::size_t buffer_capacity = 8;
};

class YuntaiPoseSender {
public:
    explicit YuntaiPoseSender(const YuntaiPoseSenderConfig& config);
    YuntaiPoseSender(std::shared_ptr<SerialPort> port, std::size_t buffer_capacity);
    ~YuntaiPoseSender();
    YuntaiPoseSender(const YuntaiPoseSender&) = delete;
    YuntaiPoseSender& operator=(const YuntaiPoseSender&) = delete;

    // 只入队，不等待串口。队满覆盖最旧的待发帧，可写时合并为最新指令。角度非有限或已检测到断线时返回 false。
    [[nodiscard]] bool send(const send_pose& pose);
    // 停止跟随时取消等待发送的指令，正在写的帧仍需写完。
    void discard_pending();
    std::uint64_t dropped_frames() const;

    // 等待队列和在写帧全部交给系统驱动，不代表下位机已收到。超时或断线返回 false。
    // 0 表示立即查询，负数表示一直等待。
    [[nodiscard]] bool flush(int timeout_ms = 100);

private:
    using Frame = std::array<std::uint8_t, send_pose::frame_size>;
    void transmit(std::stop_token stop);

    std::vector<Frame> queue_;
    std::shared_ptr<SerialPort> port_;
    mutable std::mutex mutex_;
    std::condition_variable_any changed_;
    std::size_t first_ = 0;
    std::size_t count_ = 0;
    std::uint64_t dropped_ = 0;
    bool writing_ = false;
    std::weak_ptr<SerialPort::Session> queued_session_;
    bool failed_ = false;
    std::jthread worker_;
};

}  // namespace io
