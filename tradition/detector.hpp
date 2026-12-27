#pragma once
#include <array>
#include <vector>
#include <opencv2/core.hpp>

namespace tradition {
enum class Color { Any = 0, Red = 1, Blue = 2 };

struct Config {
    Color target_color = Color::Blue;
    float min_length = 20.0f;
    int min_value = 175;
    int side_min_value = 75;
};

struct Light {
    cv::Point2f center, top, bottom;
    float length, width, tilt; // pixels, pixels, degrees from vertical
    int color = 2;             // 1 red, 2 blue
};

struct Armor {
    std::array<cv::Point2f, 4> corners; // LT, LB, RB, RT
    float cost;
    int color = 2;                      // 1 red, 2 blue
};

// Input is an 8-bit BGR image. Optional outputs are overwritten per frame.
std::vector<Armor> detect(const cv::Mat& bgr, const Config& config,
                          std::vector<Light>* lights = nullptr, cv::Mat* mask = nullptr);

inline std::vector<Armor> detect(const cv::Mat& bgr, std::vector<Light>* lights = nullptr,
                                 cv::Mat* mask = nullptr) {
    return detect(bgr, Config{}, lights, mask);
}
}
