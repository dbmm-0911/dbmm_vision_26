// 独立离线播放器，不链接相机、串口或控制器。
#include "recording_format.hpp"
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <thread>

int main(int argc,char** argv) try {
    using namespace std::chrono;
    const bool check=argc==3 && std::string_view(argv[2])=="--check";
    if (argc!=2 && !check) {
        std::cerr << "Usage: recording_replay SESSION_DIR [--check]\n";
        return 1;
    }
    const std::filesystem::path dir=argv[1];
    std::ifstream index(dir/imca::recording::index_file);
    std::ifstream video(dir/imca::recording::video_file,std::ios::binary);
    if (!index || !video) throw std::runtime_error("Cannot open frames.jsonl or raw.mjpg");
    std::string line;
    std::int64_t first=0, last=0;
    steady_clock::time_point start;
    int count=0;
    while (std::getline(index,line)) {
        // OpenCV 4 FileStorage cannot read a JSON null.
        if (line.find("\"video_index\":null")!=std::string::npos) continue;
        cv::FileStorage row(line,cv::FileStorage::READ|cv::FileStorage::MEMORY|cv::FileStorage::FORMAT_JSON);
        const auto stamp=std::stoll(row["capture_steady_ns"].string());
        const int bytes=int(row["byte_count"]);
        if (int(row["video_index"])!=count || (count && stamp<=last) ||
            std::stoll(row["byte_offset"].string())!=video.tellg() || bytes<=0 || bytes>128*1024*1024)
            throw std::runtime_error("Invalid index at frame "+std::to_string(count));
        std::vector<uchar> jpeg(bytes);
        if (!video.read(reinterpret_cast<char*>(jpeg.data()),bytes))
            throw std::runtime_error("Truncated raw.mjpg");
        auto image=cv::imdecode(jpeg,cv::IMREAD_COLOR);
        if (image.empty()) throw std::runtime_error("Cannot decode frame "+std::to_string(count));
        if (!count) {
            if (!check) cv::namedWindow("raw",cv::WINDOW_NORMAL);
            first=stamp;
            start=steady_clock::now();
        }
        if (!check) {
            std::this_thread::sleep_until(start+nanoseconds(stamp-first));
            cv::imshow("raw",image);
            if (cv::waitKey(1)==27) return 0;
        }
        last=stamp;
        ++count;
    }
    if (!count || !index.eof() || video.peek()!=EOF) throw std::runtime_error("Empty or incomplete recording");
    std::cout << count << " frames, capture span " << (last-first)*1e-6 << " ms\n";
} catch (const std::exception& e) {
    std::cerr << "Replay failed: " << e.what() << '\n';
    return 1;
}
