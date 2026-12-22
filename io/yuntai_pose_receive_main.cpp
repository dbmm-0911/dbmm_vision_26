#include "yuntai_pose_receive.hpp"

#include <chrono>
#include <iomanip>
#include <iostream>
#include <string_view>
#include <thread>

#include <unistd.h>

int main(int argc, char** argv) {
    using namespace std::chrono_literals;
    const bool help = argc == 2 && std::string_view(argv[1]) == "--help";
    if (argc > 2 || help) {
        std::cerr << "用法: " << argv[0] << " [串口设备]\n"
                  << "默认 /dev/ttyACM0，115200 8N1，只读 " << io::Hi229Pose::frame_size << " 字节姿态帧，Ctrl+C 退出。\n";
        return help ? 0 : 2;
    }

    try {
        const char* device = argc == 2 ? argv[1] : "/dev/ttyACM0";
        // 显示只取最新一帧，终端刷新慢时也不回放旧姿态。
        io::Hi229Serial receiver({.device = device, .buffer_capacity = 1});
        const bool terminal = ::isatty(STDOUT_FILENO);
        std::cerr << device << "  只读  |  " << io::Hi229Pose::frame_size << " 字节/帧  |  单位 °  |  Ctrl+C 退出\n";
        std::cout << std::fixed << std::setprecision(2) << std::showpos;
        io::Hi229Pose pose;
        for (;;) {
            if (!receiver.read_pose(pose, 1000)) continue;
            std::cout << "pitch=" << std::setw(8) << pose.olj_pitch
                      << "    yaw=" << std::setw(8) << pose.olj_yaw
                      << "    roll=" << std::setw(8) << pose.olj_roll
                      << (terminal ? '\r' : '\n') << std::flush;
            std::this_thread::sleep_for(50ms);
        }
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
