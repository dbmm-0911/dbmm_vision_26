#include "detector.hpp"
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>
#include <fstream>
#include <iostream>

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "Usage: tradition_video input.mp4 output_prefix\n";
        return 1;
    }
    cv::VideoCapture input(argv[1]);
    if (!input.isOpened()) return 1;
    std::string prefix(argv[2]);
    cv::VideoWriter output(prefix + ".mp4", cv::VideoWriter::fourcc('m','p','4','v'),
                           input.get(cv::CAP_PROP_FPS), {int(input.get(cv::CAP_PROP_FRAME_WIDTH)),
                                                        int(input.get(cv::CAP_PROP_FRAME_HEIGHT))});
    std::ofstream csv(prefix + ".csv");
    if (!output.isOpened() || !csv) {
        std::cerr << "Cannot open output files\n";
        return 1;
    }
    csv << "frame,cost,LT_x,LT_y,LB_x,LB_y,RB_x,RB_y,RT_x,RT_y\n";
    cv::setNumThreads(4);
    int frames = 0, empty = 0, multiple = 0, total = 0;
    cv::Mat frame;
    while (input.read(frame)) {
        std::vector<tradition::Light> lights;
        auto armors = tradition::detect(frame, &lights);
        empty += armors.empty();
        multiple += armors.size() > 1;
        total += armors.size();
        for (const auto& l : lights)
            cv::line(frame, l.top, l.bottom, {0,165,255}, 2);
        for (const auto& a : armors) {
            csv << frames << ',' << a.cost;
            for (int i = 0; i < 4; ++i) {
                auto p = a.corners[i];
                cv::line(frame, p, a.corners[(i+1)%4], {0,255,0}, 2, cv::LINE_AA);
                csv << ',' << p.x << ',' << p.y;
            }
            csv << '\n';
            cv::circle(frame, a.corners[0], 4, {0,0,255}, -1);
        }
        cv::putText(frame, "Frame " + std::to_string(frames) + "   Armors " +
                    std::to_string(armors.size()), {20,40}, cv::FONT_HERSHEY_SIMPLEX,
                    0.85, {255,255,255}, 2);
        output.write(frame);
        ++frames;
    }
    std::cout << "frames=" << frames << " empty=" << empty << " multi=" << multiple
              << " detections=" << total << '\n';
    return frames && csv.flush() ? 0 : 1;
}
