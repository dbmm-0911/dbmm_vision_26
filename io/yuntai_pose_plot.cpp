#include "yuntai_pose_receive.hpp"

#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>

#include <array>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {
constexpr int width = 1000, height = 620;
constexpr int left = 76, right = 24, top = 60, bottom = 48;
constexpr int history = 1000;
const std::array<cv::Scalar, 3> colors{cv::Scalar(80, 210, 255), cv::Scalar(100, 235, 120), cv::Scalar(255, 150, 90)};
const std::array<const char*, 3> names{"Pitch", "Yaw", "Roll"};

cv::Mat render(const std::array<std::vector<float>, 3>& values, const io::Hi229Pose& pose, bool valid) {
    cv::Mat image(height, width, CV_8UC3, cv::Scalar(20, 23, 29));
    cv::putText(image, "Gimbal attitude (degrees)", {left, 34}, cv::FONT_HERSHEY_SIMPLEX, .85,
                cv::Scalar(240, 240, 240), 2, cv::LINE_AA);
    const std::array<float, 3> current{pose.olj_pitch, pose.olj_yaw, pose.olj_roll};
    for (int i = 0; i < 3; ++i) {
        const int y0 = top + i * 170;
        const int graph_top = y0 + 28, graph_bottom = y0 + 132;
        float extent = 2.f;
        for (float v : values[i]) extent = std::max(extent, std::abs(v) * 1.15f);
        extent = std::ceil(extent * 2.f) / 2.f;
        cv::putText(image, names[i], {left, y0 + 17}, cv::FONT_HERSHEY_SIMPLEX, .55, colors[i], 1, cv::LINE_AA);
        std::ostringstream label; label << std::showpos << std::fixed << std::setprecision(2) << current[i] << " deg";
        cv::putText(image, valid ? label.str() : "waiting for serial", {width - 235, y0 + 17},
                    cv::FONT_HERSHEY_SIMPLEX, .55, colors[i], 1, cv::LINE_AA);
        for (int k = -2; k <= 2; ++k) {
            const int yy = graph_top + (2 - k) * (graph_bottom - graph_top) / 4;
            cv::line(image, {left, yy}, {width - right, yy}, cv::Scalar(52, 57, 66), 1);
            std::ostringstream tick; tick << std::showpos << k * extent / 2.f;
            cv::putText(image, tick.str(), {8, yy + 5}, cv::FONT_HERSHEY_SIMPLEX, .37, cv::Scalar(150, 155, 165), 1, cv::LINE_AA);
        }
        if (values[i].size() > 1) {
            std::vector<cv::Point> points; points.reserve(values[i].size());
            for (std::size_t j = 0; j < values[i].size(); ++j) {
                const int x = left + static_cast<int>(j * (width - left - right) / (history - 1));
                const int y = graph_top + static_cast<int>((extent - values[i][j]) * (graph_bottom - graph_top) / (2 * extent));
                points.emplace_back(x, y);
            }
            cv::polylines(image, points, false, colors[i], 2, cv::LINE_AA);
        }
    }
    cv::putText(image, "Recent 10 seconds  |  Press Q or Esc to quit", {left, height - 14},
                cv::FONT_HERSHEY_SIMPLEX, .45, cv::Scalar(170, 175, 185), 1, cv::LINE_AA);
    return image;
}
}

int main(int argc, char** argv) {
    const std::string device = argc > 1 ? argv[1] : "/dev/ttyACM0";
    try {
        io::Hi229Serial receiver({.device = device, .buffer_capacity = 8});
        std::array<std::vector<float>, 3> values;
        for (auto& v : values) v.reserve(history);
        io::Hi229Pose pose{};
        bool valid = false;
        cv::namedWindow("Gimbal attitude", cv::WINDOW_NORMAL);
        cv::resizeWindow("Gimbal attitude", width, height);
        for (;;) {
            if (receiver.read_pose(pose, 100)) {
                valid = true;
                const std::array<float, 3> sample{pose.olj_pitch, pose.olj_yaw, pose.olj_roll};
                for (int i = 0; i < 3; ++i) {
                    values[i].push_back(sample[i]);
                    if (values[i].size() > history) values[i].erase(values[i].begin());
                }
            }
            cv::imshow("Gimbal attitude", render(values, pose, valid));
            const int key = cv::waitKey(1) & 0xff;
            if (key == 'q' || key == 'Q' || key == 27) break;
        }
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n'; return 1;
    }
    return 0;
}
