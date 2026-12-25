#pragma once

#include "camera_frame.hpp"
#include "capture_clock.hpp"
#include <memory>

namespace io {
class Hi229Serial;
class YuntaiPoseSender;
}

namespace ekf {

/// 读取迈德威视图像，并按取图时刻匹配串口姿态。
class CameraFrameReader {
public:
    explicit CameraFrameReader(const CameraInputConfig& config, bool enable_commands = false);
    ~CameraFrameReader();

    CameraFrameReader(const CameraFrameReader&) = delete;
    CameraFrameReader& operator=(const CameraFrameReader&) = delete;

    /// 等待相机 SDK 取图最多 100 ms，不等待串口。
    bool try_get_frame(CameraFrame& frame);
    /// 按配置间隔轮询，直到收到新帧或超时。
    bool wait_for_frame(CameraFrame& frame, std::chrono::milliseconds timeout);

    std::optional<CameraFrame> latest_feedback() const;

    /// 发送绝对 yaw 和向上为正的 pitch，rad；distance=-1 解除跟随。仅支持单个命令写端。
    /// 实机仅下发角度，解除跟随时清空待发队列，不发送零角度。
    void command_gimbal(std::uint64_t timestamp_ns, cv::Vec2d angle, double distance_m);

private:
    CameraInputConfig config_;
    CaptureClock capture_clock_;
    int camera_ = 0;
    std::uint64_t sequence_ = 0;
    std::unique_ptr<io::Hi229Serial> imu_;
    std::unique_ptr<io::YuntaiPoseSender> sender_;
};

}  // namespace ekf
