#include "camera_frame_reader.hpp"
#include "pose_alignment.hpp"
#include "yuntai_pose_receive.hpp"
#include "yuntai_pose_send.hpp"

#include <CameraApi.h>

#include <chrono>
#include <cmath>
#include <memory>
#include <numbers>
#include <stdexcept>
#include <string>
#include <thread>

namespace ekf {
namespace {

void require_sdk(CameraSdkStatus status, const char* operation) {
    if (status != CAMERA_STATUS_SUCCESS)
        throw std::runtime_error(std::string(operation) + " failed, MindVision SDK status=" + std::to_string(status));
}

}  // namespace

CameraFrameReader::CameraFrameReader(const CameraInputConfig& config, bool enable_commands)
    : config_(config) {
    const auto mode = enable_commands ? io::SerialPort::Mode::Duplex : io::SerialPort::Mode::Receive;
    auto port = std::make_shared<io::SerialPort>(config.serial_device, config.serial_baud, mode);
    imu_ = std::make_unique<io::Hi229Serial>(port, config.serial_buffer_capacity);
    if (enable_commands)
        sender_ = std::make_unique<io::YuntaiPoseSender>(port, config.serial_send_buffer_capacity);

    require_sdk(CameraSdkInit(1), "CameraSdkInit");
    tSdkCameraDevInfo devices[16]{};
    int count = 16;
    require_sdk(CameraEnumerateDevice(devices, &count), "CameraEnumerateDevice");
    if (count == 0) throw std::runtime_error("No MindVision camera found");
    require_sdk(CameraInit(&devices[0], -1, -1, &camera_), "CameraInit");
    try {
        char parameter_file[] = IMCA_CAMERA_CONFIG_PATH;
        require_sdk(CameraReadParameterFromFile(camera_, parameter_file), "CameraReadParameterFromFile");
        require_sdk(CameraSetIspOutFormat(camera_, CAMERA_MEDIA_TYPE_BGR8), "CameraSetIspOutFormat");
        require_sdk(CameraPlay(camera_), "CameraPlay");
    } catch (...) {
        CameraUnInit(camera_);
        throw;
    }
}

CameraFrameReader::~CameraFrameReader() {
    CameraPause(camera_);
    CameraUnInit(camera_);
}

bool CameraFrameReader::try_get_frame(CameraFrame& frame) {
    using Clock = std::chrono::steady_clock;
    tSdkFrameHead info{};
    BYTE* raw = nullptr;
    const auto acquisition_started = Clock::now();
    if (CameraGetImageBuffer(camera_, &info, &raw, 100) != CAMERA_STATUS_SUCCESS) return false;
    frame.processing_started = Clock::now();
    const auto wall = std::chrono::system_clock::now();
    frame.captured_at = capture_clock_.map(info.uiTimeStamp, frame.processing_started);
    frame.camera_ticks_100us = info.uiTimeStamp;
    frame.capture_wait_ms = std::chrono::duration<double,std::milli>(frame.processing_started-acquisition_started).count();
    frame.timestamp_ns = static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
        wall.time_since_epoch() - (frame.processing_started - frame.captured_at)).count());
    frame.sequence = ++sequence_;
    frame.width = info.iWidth;
    frame.height = info.iHeight;

    frame.color_convert_started = Clock::now();
    {
        const auto release = [this](BYTE* data) { CameraReleaseImageBuffer(camera_, data); };
        const std::unique_ptr<BYTE, decltype(release)> buffer(raw, release);
        if (frame.width != config_.width || frame.height != config_.height)
            throw std::runtime_error("MindVision image size " + std::to_string(frame.width) + "x" +
                std::to_string(frame.height) + " differs from configured size " +
                std::to_string(config_.width) + "x" + std::to_string(config_.height));
        frame.bgr.create(info.iHeight, info.iWidth, CV_8UC3);
        require_sdk(CameraImageProcess(camera_, buffer.get(), frame.bgr.data, &info), "CameraImageProcess");
    }
    frame.color_convert_ms = std::chrono::duration<double, std::milli>(
        Clock::now() - frame.color_convert_started).count();

    frame.axis_origin.reset();
    frame.gimbal_pose.reset();
    frame.camera_pose.reset();
    frame.muzzle_pose.reset();
    frame.motion.reset();
    // IMU 与相机刚性连接。转换后查询历史，利用转换期间到达的后样本。
    // T_camera = T_imu + offset。只移动查询时刻，保留原始串口历史和实时反馈。
    const auto query = frame.captured_at - config_.imu_to_camera_offset;
    io::Hi229Serial::Diagnostics diagnostics;
    const auto samples = imu_->bracket_at(query, config_.serial_max_age, &diagnostics);
    frame.clock_reset_count = diagnostics.clock_reset_count;
    frame.timestamp_regression_count = diagnostics.timestamp_regression_count;
    frame.latest_imu_device_ms = diagnostics.latest ? diagnostics.latest->timestamp : 0;
    frame.latest_imu_received_ns = diagnostics.latest ? diagnostics.latest->received_ns : 0;
    frame.latest_imu_mapped_ns = diagnostics.latest ? diagnostics.latest->synchronized_ns : 0;
    frame.imu_history_count = diagnostics.history_count;
    frame.imu_oldest_mapped_ns = diagnostics.oldest_mapped_ns;
    frame.imu_oldest_age_ns = diagnostics.oldest_age_ns;
    frame.imu_history_span_ns = diagnostics.history_span_ns;
    if (samples) {
        const auto& pose = samples->before;
        const auto aligned = aligned_orientation(*samples, query);
        const auto query_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
            query.time_since_epoch()).count();
        // 仅将对齐后的旋转时间转回相机轴，保留外推上限造成的残差。
        const auto orientation_ns = static_cast<std::int64_t>(aligned.time_ns)
                                  + config_.imu_to_camera_offset.count();
        if (orientation_ns <= 0) return true;
        frame.camera_pose = CameraPose{frame.sequence, frame.timestamp_ns, {}, aligned.rotation};
        frame.gimbal_pose = frame.camera_pose;
        frame.motion = GimbalMotion{
            {pose.jsd_pitch, pose.jsd_yaw, pose.jsd_roll},
            {pose.a_pitch, pose.a_yaw, pose.a_roll},
            pose.timestamp, pose.received_ns, pose.synchronized_ns, static_cast<std::uint64_t>(orientation_ns),
            samples->after ? samples->after->synchronized_ns : 0, static_cast<std::uint64_t>(query_ns)};
        frame.axis_origin = CameraPose{frame.sequence, frame.timestamp_ns, {}, {1.0, 0.0, 0.0, 0.0}};
    }
    return true;
}

std::optional<CameraFrame> CameraFrameReader::latest_feedback() const {
    const auto pose = imu_->pose_at(std::chrono::steady_clock::now(), config_.serial_max_age);
    if (!pose) return std::nullopt;
    CameraFrame frame;
    frame.gimbal_pose = CameraPose{0, 0, {}, pose->orientation_wxyz()};
    frame.motion = GimbalMotion{{pose->jsd_pitch, pose->jsd_yaw, pose->jsd_roll},
        {pose->a_pitch, pose->a_yaw, pose->a_roll}, pose->timestamp,
        pose->received_ns, pose->synchronized_ns};
    return frame;
}

bool CameraFrameReader::wait_for_frame(CameraFrame& frame, std::chrono::milliseconds timeout) {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    do {
        if (try_get_frame(frame)) return true;
        std::this_thread::sleep_for(config_.poll_interval);
    } while (std::chrono::steady_clock::now() < deadline);
    return false;
}

void CameraFrameReader::command_gimbal(std::uint64_t, cv::Vec2d angle, double distance_m) {
    // 调度器在启动、停止和失去跟随时用 -1 表示解除。串口协议没有停止字段。
    if (distance_m == -1) {
        if (sender_) sender_->discard_pending();
        return;
    }
    if (!sender_) throw std::logic_error("Gimbal serial output is disabled");
    if (!std::isfinite(distance_m) || distance_m < 0 ||
        !std::isfinite(angle[0]) || !std::isfinite(angle[1]) || std::abs(angle[1]) >= std::numbers::pi / 2)
        throw std::invalid_argument("Invalid serial gimbal command");

    // MPC 为 [yaw, pitch]，弧度、抬头为正。下位机为 [pitch, yaw]，度、抬头为负。
    constexpr double degrees = 180.0 / std::numbers::pi;
    if (!sender_->send({.olj_pitch = static_cast<float>(-angle[1] * degrees),
                        .olj_yaw = static_cast<float>(angle[0] * degrees)}))
        throw std::runtime_error("Failed to enqueue gimbal angles on " + config_.serial_device);
}

}  // namespace ekf
