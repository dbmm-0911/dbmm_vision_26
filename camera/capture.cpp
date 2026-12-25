#include <CameraApi.h>
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

namespace {
void check(CameraSdkStatus status, const char* operation) {
    if (status != CAMERA_STATUS_SUCCESS) {
        std::cerr << operation << " failed, SDK status=" << status << '\n';
        std::exit(EXIT_FAILURE);
    }
}
}

int main(int argc, char** argv) {
    const int requested_index = argc > 1 ? std::stoi(argv[1]) : 0;
    const std::string save_path = argc > 2 ? argv[2] : "capture.jpg";

    check(CameraSdkInit(1), "CameraSdkInit");
    tSdkCameraDevInfo devices[16]{};
    int count = 16;
    check(CameraEnumerateDevice(devices, &count), "CameraEnumerateDevice");
    if (count == 0) {
        std::cerr << "No MindVision camera found. Check USB connection and SDK permissions.\n";
        return EXIT_FAILURE;
    }
    if (requested_index < 0 || requested_index >= count) {
        std::cerr << "Camera index " << requested_index << " is out of range (found " << count << ").\n";
        return EXIT_FAILURE;
    }

    CameraHandle camera = 0;
    check(CameraInit(&devices[requested_index], -1, -1, &camera), "CameraInit");
    char parameter_file[] = IMCA_CAMERA_CONFIG_PATH;
    check(CameraReadParameterFromFile(camera, parameter_file), "CameraReadParameterFromFile");
    tSdkCameraCapbility capability{};
    check(CameraGetCapability(camera, &capability), "CameraGetCapability");
    CameraSetIspOutFormat(camera, CAMERA_MEDIA_TYPE_BGR8);
    check(CameraPlay(camera), "CameraPlay");

    std::cout << "Opened camera " << requested_index << ". Press q/Esc to quit; one frame will be saved to " << save_path << " on exit.\n";
    bool saved = false;
    for (;;) {
        tSdkFrameHead frame_info{};
        BYTE* raw = nullptr;
        const CameraSdkStatus status = CameraGetImageBuffer(camera, &frame_info, &raw, 1000);
        if (status != CAMERA_STATUS_SUCCESS) {
            std::cerr << "CameraGetImageBuffer timed out or failed, SDK status=" << status << '\n';
            continue;
        }
        std::vector<BYTE> bgr(static_cast<size_t>(frame_info.iWidth) * frame_info.iHeight * 3);
        const CameraSdkStatus converted = CameraImageProcess(camera, raw, bgr.data(), &frame_info);
        CameraReleaseImageBuffer(camera, raw);
        if (converted != CAMERA_STATUS_SUCCESS) {
            std::cerr << "CameraImageProcess failed, SDK status=" << converted << '\n';
            continue;
        }
        cv::Mat image(frame_info.iHeight, frame_info.iWidth, CV_8UC3, bgr.data());
        cv::imshow("MindVision", image);
        const int key = cv::waitKey(1);
        if (!saved && !save_path.empty()) {
            if (cv::imwrite(save_path, image)) {
                std::cout << "Saved " << save_path << " (" << image.cols << 'x' << image.rows << ")\n";
                saved = true;
            }
        }
        if (key == 'q' || key == 27) break;
    }

    cv::destroyAllWindows();
    CameraPause(camera);
    CameraUnInit(camera);
    return EXIT_SUCCESS;
}
