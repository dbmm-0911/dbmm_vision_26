#include "yuntai_pose_send.hpp"

#include <iostream>
#include <sstream>
#include <string>

int main(int argc, char** argv) {
    const bool help = argc == 2 && std::string(argv[1]) == "--help";
    if (argc != 2 || help) {
        std::cerr << "用法: " << argv[0] << " /dev/ttyUSB0\n"
                  << "串口 115200 8N1，每行输入 pitch yaw，单位为度，抬头为负，Ctrl+D 结束。\n";
        return help ? 0 : 2;
    }

    try {
        io::YuntaiPoseSender sender({argv[1]});
        std::string line;
        while (std::getline(std::cin, line)) {
            std::istringstream input(line);
            io::send_pose pose;
            std::string extra;
            if (!(input >> pose.olj_pitch >> pose.olj_yaw) || input >> extra) {
                std::cerr << "输入无效，每行只需两个角度 pitch yaw。\n";
                return 2;
            }
            if (!sender.send(pose)) {
                std::cerr << "入队失败，请检查串口连接和角度值。\n";
                return 1;
            }
        }
        if (!sender.flush(1000)) {
            std::cerr << "串口写入超时或已断开。\n";
            return 1;
        }
        if (const auto dropped = sender.dropped_frames())
            std::cerr << "缓冲已满，共覆盖 " << dropped << " 帧。\n";
        return std::cin.bad() ? 1 : 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
