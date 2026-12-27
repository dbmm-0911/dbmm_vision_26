#include "app_config.hpp"
#include "light_bar_refinement.hpp"
#include "../tradition/matching.hpp"

#include <chrono>
#include <iostream>
#include <opencv2/imgproc.hpp>
#include <stdexcept>

namespace {
void check(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
}
}  // namespace

int main(int argc, char** argv) {
    check(argc == 2, "expected config yaml path");
    const auto base_config = ekf::load_config(argv[1]).detector;
    check(base_config.backend == ekf::DetectorBackend::Tradition, "expected tradition backend");

    // 1. 蓝色配置检测蓝色装甲板。
    {
        ekf::ArmorPoseDetector detector(base_config);
        detector.warm_up();
        ekf::ArmorPoseDetector::PreparedInput input;
        ekf::DetectorTimings timings{};
        cv::Mat frame = cv::Mat::zeros(240, 480, CV_8UC3);
        for (int x : {120, 210})
            cv::line(frame, {x - 2, 50}, {x + 2, 90}, {255, 180, 0}, 5);
        detector.prepare(frame, input, timings);
        const auto plates = detector.infer(frame, input, timings);
        check(plates.size() == 1, "blue armor not detected under blue config");
        const auto& plate = plates.front();
        check(plate.light_color == 2 && plate.geometric_candidate && plate.light_refined, "blue detection metadata mismatch");
        check(plate.box.contains(cv::Point(165, 70)) && plate.confidence > 0, "blue box/confidence mismatch");
        const auto& p = plate.keypoints;
        check(p[0].y < p[1].y && p[3].y < p[2].y && p[0].x < p[3].x, "blue corner ordering mismatch");
    }

    // 2. 颜色隔离对抗测试：配置打红方时，蓝色图像必须被完全过滤，红色图像正常检出。
    {
        auto red_config = base_config;
        red_config.light_bar.target_color = 1;  // Red
        ekf::ArmorPoseDetector red_detector(red_config);
        ekf::ArmorPoseDetector::PreparedInput input;
        ekf::DetectorTimings timings{};

        cv::Mat blue_frame = cv::Mat::zeros(240, 480, CV_8UC3);
        for (int x : {120, 210})
            cv::line(blue_frame, {x - 2, 50}, {x + 2, 90}, {255, 180, 0}, 5);
        red_detector.prepare(blue_frame, input, timings);
        auto blue_in_red = red_detector.infer(blue_frame, input, timings);
        check(blue_in_red.empty(), "red config leaked a blue armor detection");

        // 即使直接把已标记 light_refined=true 的蓝板塞给精修层，target_color=1 也必须拦住。
        ekf::ArmorDetection spoofed;
        spoofed.light_refined = true;
        spoofed.light_color = 2;
        spoofed.confidence = 0.9F;
        std::vector<ekf::ArmorDetection> spoofed_list{spoofed};
        ekf::refine_armor_keypoints(blue_frame, spoofed_list, red_config.light_bar);
        check(spoofed_list.empty(), "refine_armor_keypoints bypassed target_color for light_refined detection");

        // 红色装甲板在红色配置下应准确检出且标记为红色（1），在蓝色配置下应被过滤。
        cv::Mat red_frame = cv::Mat::zeros(240, 480, CV_8UC3);
        for (int x : {120, 210})
            cv::line(red_frame, {x - 2, 50}, {x + 2, 90}, {0, 40, 255}, 5);
        red_detector.prepare(red_frame, input, timings);
        const auto red_plates = red_detector.infer(red_frame, input, timings);
        check(red_plates.size() == 1 && red_plates.front().light_color == 1,
              "red armor not detected under red config");

        ekf::ArmorPoseDetector blue_detector(base_config);
        blue_detector.prepare(red_frame, input, timings);
        check(blue_detector.infer(red_frame, input, timings).empty(),
              "blue config leaked a red armor detection");
    }

    // 3. target_color = any 时，同屏红蓝两块装甲板均检出且不跨色误配。
    {
        auto any_config = base_config;
        any_config.light_bar.target_color = 0;  // Any
        ekf::ArmorPoseDetector any_detector(any_config);
        ekf::ArmorPoseDetector::PreparedInput input;
        ekf::DetectorTimings timings{};
        cv::Mat mixed = cv::Mat::zeros(240, 480, CV_8UC3);
        for (int x : {60, 150}) cv::line(mixed, {x, 50}, {x, 90}, {255, 180, 0}, 5);   // Blue
        for (int x : {260, 350}) cv::line(mixed, {x, 50}, {x, 90}, {0, 40, 255}, 5);  // Red
        any_detector.prepare(mixed, input, timings);
        const auto both = any_detector.infer(mixed, input, timings);
        check(both.size() == 2, "any color config missed one of red/blue plates");
        const bool has_red = (both[0].light_color == 1 || both[1].light_color == 1);
        const bool has_blue = (both[0].light_color == 2 || both[1].light_color == 2);
        check(has_red && has_blue, "any color config lost color identity");
    }

    // 4. 密集大连通分量匹配必须在有界时间内完成，不得发生指数级卡死。
    {
        constexpr std::size_t n = 26;
        std::vector<tradition::detail::Edge> dense;
        for (std::size_t i = 0; i < n; ++i) {
            for (std::size_t j = i + 1; j < std::min(n, i + 5); ++j) {
                dense.push_back({i, j, static_cast<float>(j - i) * 0.25f + static_cast<float>(i) * 0.01f});
            }
        }
        const auto start = std::chrono::steady_clock::now();
        const auto chosen = tradition::detail::optimalMatching(n, dense);
        const double ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start).count();
        check(chosen.size() >= 10 && ms < 20.0, "dense graph matching exceeded real-time bound");
        std::cout << "dense_matching_26_nodes_ms=" << ms << " chosen=" << chosen.size() << '\n';
    }

    // 5. 第三轮反例 D：亮度下限配置必须严格生效，不得被内部低亮度分支绕过。
    {
        auto dim_check = [&](int target_color, cv::Scalar bgr_color) {
            cv::Mat dim = cv::Mat::zeros(240, 480, CV_8UC3);
            for (int x : {120, 210}) cv::line(dim, {x, 50}, {x, 90}, bgr_color, 5);
            ekf::ArmorPoseDetector::PreparedInput input;
            ekf::DetectorTimings timings{};

            auto high_cfg = base_config;
            high_cfg.light_bar.target_color = target_color;
            high_cfg.tradition_min_value = 175;
            high_cfg.tradition_side_min_value = 175;
            ekf::ArmorPoseDetector high_det(high_cfg);
            high_det.prepare(dim, input, timings);
            check(high_det.infer(dim, input, timings).empty(),
                  "dim V=120 bar bypassed tradition_min_value=175");

            high_cfg.tradition_min_value = 255;
            high_cfg.tradition_side_min_value = 255;
            ekf::ArmorPoseDetector max_det(high_cfg);
            max_det.prepare(dim, input, timings);
            check(max_det.infer(dim, input, timings).empty(),
                  "dim V=120 bar bypassed tradition_min_value=255");

            auto low_cfg = high_cfg;
            low_cfg.tradition_min_value = 105;
            low_cfg.tradition_side_min_value = 75;
            ekf::ArmorPoseDetector low_det(low_cfg);
            low_det.prepare(dim, input, timings);
            check(low_det.infer(dim, input, timings).size() == 1,
                  "dim V=120 bar not detected when tradition_min_value=105");
        };
        dim_check(2, {120, 90, 0});  // Blue/Cyan V=120
        dim_check(1, {0, 20, 120});  // Red V=120
    }

    // 6. 第四轮反例 D：传统后端必须严格遵守 detector.confidence_threshold 配置。
    {
        cv::Mat frame = cv::Mat::zeros(240, 480, CV_8UC3);
        for (int x : {120, 210})
            cv::line(frame, {x - 2, 50}, {x + 2, 90}, {255, 180, 0}, 5);
        ekf::ArmorPoseDetector::PreparedInput input;
        ekf::DetectorTimings timings{};

        ekf::ArmorPoseDetector loose(base_config);
        loose.prepare(frame, input, timings);
        const auto kept = loose.infer(frame, input, timings);
        check(kept.size() == 1, "expected 1 plate at default confidence_threshold");

        auto strict_cfg = base_config;
        strict_cfg.confidence_threshold = std::min(0.99F, kept.front().confidence + 0.05F);
        ekf::ArmorPoseDetector strict(strict_cfg);
        strict.prepare(frame, input, timings);
        check(strict.infer(frame, input, timings).empty(),
              "tradition backend ignored detector.confidence_threshold");
    }

    std::cout << "tradition_test passed\n";
    return 0;
}
