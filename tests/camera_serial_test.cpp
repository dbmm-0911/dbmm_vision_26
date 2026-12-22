#include "control_scheduler.hpp"
#include "camera_frame_reader.hpp"

#include <CameraApi.h>

#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <iostream>
#include <numbers>
#include <span>
#include <stdexcept>
#include <thread>

#include <poll.h>
#include <pty.h>
#include <termios.h>
#include <unistd.h>

// 仅替换 SDK 的取图接口，姿态解析、坐标变换、控制线程和串口写入都使用实机代码。
extern "C" {
int CameraSdkInit(int) { return 0; }
int CameraEnumerateDevice(tSdkCameraDevInfo*, INT* count) { *count = 1; return 0; }
int CameraInit(tSdkCameraDevInfo*, int, int, CameraHandle* h) { *h = 1; return 0; }
int CameraUnInit(CameraHandle) { return 0; }
int CameraSetIspOutFormat(CameraHandle, UINT) { return 0; }
int CameraPlay(CameraHandle) { return 0; }
int CameraPause(CameraHandle) { return 0; }
int CameraGetImageBuffer(CameraHandle, tSdkFrameHead* info, BYTE** raw, UINT) {
    static BYTE pixel[3]{};
    *raw = pixel;
    info->iWidth = info->iHeight = 1;
    return 0;
}
int CameraImageProcess(CameraHandle, BYTE* raw, BYTE* out, tSdkFrameHead*) {
    std::memcpy(out, raw, 3);
    return 0;
}
int CameraReleaseImageBuffer(CameraHandle, BYTE*) { return 0; }
}

namespace {
using namespace std::chrono_literals;
constexpr double degrees = 180.0 / std::numbers::pi;

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

struct Terminal {
    int master, slave;
    Terminal() { check(::openpty(&master, &slave, nullptr, nullptr, nullptr) == 0, "openpty"); }
    ~Terminal() { ::close(master); ::close(slave); }

    bool readable(int ms) const {
        pollfd p{master, POLLIN, 0};
        return ::poll(&p, 1, ms) == 1 && (p.revents & POLLIN);
    }

    cv::Vec2f read_command() const {
        std::array<std::uint8_t, 10> bytes;
        std::span<std::uint8_t> tail(bytes);
        while (!tail.empty()) {
            check(readable(1000), "missing MPC command");
            const auto n = ::read(master, tail.data(), tail.size());
            check(n > 0, "read command");
            tail = tail.subspan(static_cast<std::size_t>(n));
        }
        check(bytes[0] == 0xaa, "frame header");
        const auto angle = [&](int offset) {
            std::uint32_t bits = 0;
            for (int i = 0; i < 4; ++i) bits |= std::uint32_t(bytes[offset+i]) << (8*i);
            return std::bit_cast<float>(bits);
        };
        return {angle(1), angle(5)};
    }
};

void run(const char* path) {
    Terminal port;
    auto config = ekf::load_config(path);
    config.camera_input.width = config.camera_input.height = 1; // Mock SDK frame size
    config.camera_input.serial_device = ::ttyname(port.slave);
    {
        ekf::CameraFrameReader preview(config.camera_input, false);
        bool refused = false;
        try { preview.command_gimbal(0, {0.1, 0.2}, 4); }
        catch (const std::logic_error&) { refused = true; }
        check(refused && !port.readable(10), "preview sent a command");
    }

    ekf::CameraFrameReader reader(config.camera_input, true);
    reader.command_gimbal(0, {}, -1);
    check(!port.readable(10), "startup sent a zero angle");
    // 反馈为抬头 10 度、yaw +25 度。
    std::array<std::uint8_t, 42> feedback{
        0xaa, 0, 0, 0x20, 0xc1, 0, 0, 0xc8, 0x41, 0, 0, 0, 0};
    feedback[41] = 0x94;
    check(::write(port.master, feedback.data(), feedback.size()) == 42, "write feedback");
    ekf::CameraFrame frame;
    const auto deadline = std::chrono::steady_clock::now() + 500ms;
    while (!frame.camera_pose) {
        check(std::chrono::steady_clock::now() < deadline, "feedback not synchronized");
        std::this_thread::sleep_for(1ms);
        check(reader.try_get_frame(frame), "mock capture");
    }
    ekf::ObservationFrame observation(config.camera);
    const auto camera = observation.camera_transform(frame);
    check(camera.has_value(), "missing camera transform");
    const auto forward = camera->rotation * cv::Vec3d(0, 0, 1);
    check(std::abs(std::asin(forward[2]) * degrees - 10) < 1e-6 &&
          std::abs(std::atan2(forward[1], forward[0]) * degrees - 25) < 1e-6, "feedback sign or units");

    ekf::RobotTracker target(config.tracker);
    check(bool(target.initialize({{{4, 0, 0}, std::numbers::pi, 1., std::nullopt}})), "target init");
    std::vector<cv::Vec2d> dispatched;
    ekf::ControlScheduler controller(config.gimbal, [&](std::uint64_t ns, cv::Vec2d angle, double distance) {
        reader.command_gimbal(ns, angle, distance);
        if (distance >= 0) dispatched.push_back(angle);
    });
    controller.publish({target, frame.timestamp_ns, frame.timestamp_ns, frame.sequence, *camera});
    const auto first = port.read_command();
    const auto next = port.read_command();
    controller.stop();
    const auto measured = controller.report().feedback.angle;
    check(dispatched.size() >= 2 && cv::norm(first - next) > 0.001, "MPC output did not change");
    const auto matches = [](cv::Vec2f wire, cv::Vec2d mpc) {
        return std::abs(wire[0] + mpc[1] * degrees) < 1e-5 && std::abs(wire[1] - mpc[0] * degrees) < 1e-5;
    };
    check(matches(first, dispatched[0]) && matches(next, dispatched[1]), "MPC order, sign or units");
    check(matches(cv::Vec2f(-10, 25), measured), "controller feedback sign or units");
    const double h = config.gimbal.control_period();
    for (int axis = 0; axis < 2; ++axis)
        check(std::abs(dispatched.front()[axis] - measured[axis]) <=
              0.5 * config.gimbal.max_acceleration[axis] * h * h + 1e-9, "first command exceeds acceleration limit");
    check(!port.readable(20), "unexpected command after stop");

    // 暂停写入，验证解除跟随后不会重放旧指令，重新跟随时仍能发送。
    check(::tcflow(port.slave, TCOOFF) == 0, "pause");
    reader.command_gimbal(0, {0.1, 0.2}, 4);
    reader.command_gimbal(0, {}, -1);
    check(::tcflow(port.slave, TCOON) == 0, "resume");
    reader.command_gimbal(0, {-20 / degrees, -5 / degrees}, 4);
    check(cv::norm(port.read_command() - cv::Vec2f(5, -20)) < 1e-5, "stale or inverted command");
    check(!port.readable(20), "extra command bytes");
}
}  // namespace

int main(int argc, char** argv) {
    try {
        check(argc == 2, "expected config path");
        run(argv[1]);
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
