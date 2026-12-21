#pragma once

#include "gimbal_telemetry.hpp"
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>

#include <opencv2/core/mat.hpp>

namespace ekf {

struct SimulatorConfig {
    std::string metadata_path;
    std::string image_pool_path;
    int width;
    int height;
    std::chrono::milliseconds poll_interval;
};

struct SimulatorPose {
    std::uint64_t sequence;
    std::uint64_t timestamp_ns;
    std::array<double, 3> position;
    std::array<double, 4> orientation_wxyz;
};

/// 仿真器图像的本地 BGR 副本及与之同序号、同时间戳的位姿。
struct SimulatorFrame {
    std::chrono::steady_clock::time_point processing_started;
    std::chrono::steady_clock::time_point color_convert_started;
    double color_convert_ms = 0.0;
    std::uint64_t sequence = 0;
    // Talos 提供的 Unix 纳秒时间戳，用于与位姿匹配和计算实际帧间隔。
    std::uint64_t timestamp_ns = 0;
    std::uint32_t width = 0;
    std::uint32_t height = 0;
    cv::Mat bgr;
    std::optional<SimulatorPose> axis_origin;
    std::optional<SimulatorPose> gimbal_pose;
    std::optional<SimulatorPose> camera_pose;
    std::optional<SimulatorPose> muzzle_pose;
    std::optional<GimbalTelemetry> actuator;
};

/// 管理 Talos 共享内存映射，读取图像并匹配同帧位姿。
class SimulatorFrameReader {
public:
    explicit SimulatorFrameReader(const SimulatorConfig& config);
    ~SimulatorFrameReader();

    SimulatorFrameReader(const SimulatorFrameReader&) = delete;
    SimulatorFrameReader& operator=(const SimulatorFrameReader&) = delete;

    /// 非阻塞尝试。只有读到有效的新图像才返回 true。
    bool try_get_frame(SimulatorFrame& frame);
    /// 按配置间隔轮询，直到收到新帧或超时。
    bool wait_for_frame(SimulatorFrame& frame, std::chrono::milliseconds timeout);

    /// 发送绝对 yaw 和向上为正的 pitch，rad；distance=-1 解除跟随。仅支持单个命令写端。
    /// fire=true 仅在新鲜、明确授权的仿真器遥测握手后可写入；默认不发射。
    void command_gimbal(std::uint64_t timestamp_ns, cv::Vec2d angle, double distance_m,bool fire=false);

private:
    SimulatorConfig config_;
    std::size_t image_size_;
    int metadata_fd_ = -1;
    int image_pool_fd_ = -1;
    void* metadata_mapping_ = nullptr;
    void* image_pool_mapping_ = nullptr;
    std::uint8_t read_index_ = 2;
    std::uint8_t pose_read_indices_[4] = {2, 2, 2, 2};
    std::array<std::optional<SimulatorPose>, 4> cached_poses_;
    std::optional<GimbalTelemetry> cached_actuator_;
};

}  // namespace ekf
