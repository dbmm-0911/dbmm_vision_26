#include "app_config.hpp"
#include "armor_pose_detector.hpp"

#include <chrono>
#include <iostream>
#include <stdexcept>
#include <string_view>

int main(int argc, char** argv) {
    try {
        if (argc != 2) throw std::runtime_error("Expected path to vision YAML");
        const auto config = ekf::load_config(argv[1]);
        ekf::ArmorPoseDetector detector(config.detector);
#ifdef TEST_OPENVINO
        constexpr auto expected = "OpenVINO CPU";
#else
        constexpr auto expected = "TensorRT RTX CUDA";
#endif
        if (std::string_view(detector.backend_name()) != expected)
            throw std::runtime_error("Unexpected inference backend");

        cv::Mat frame(config.camera_input.height, config.camera_input.width, CV_8UC3);
        cv::randu(frame, 0, 256);
        ekf::ArmorPoseDetector::PreparedInput input;
        constexpr int runs = 50;
        double forward_ms = 0;
        for (int i = -5; i < runs; ++i) {
            ekf::DetectorTimings timings{};
            detector.prepare(frame, input, timings);
            (void)detector.infer(frame, input, timings);
            if (i >= 0)
                forward_ms += std::chrono::duration<double, std::milli>(
                    timings.forward_finished - timings.forward_started).count();
        }
        std::cout << detector.backend_name() << " | " << runs << " frames | mean forward "
                  << forward_ms / runs << " ms\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
