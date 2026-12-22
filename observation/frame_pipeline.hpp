#pragma once

#include "armor_pose_detector.hpp"
#include "camera_frame_reader.hpp"
#include "frame_time.hpp"
#include "thread_runtime.hpp"

#include <condition_variable>
#include <cstdlib>
#include <string_view>
#include <exception>
#include <mutex>
#include <optional>
#include <thread>
#include <utility>
#include <vector>

namespace imca {

// 图像、同步位姿、模型输入和检测结果一起交接，避免不同线程混用不同帧的数据。
// 完成时间在线程交接前记录，用于区分计算时间和等待时间。
struct PreparedFrame {
    ekf::CameraFrame source;
    ekf::ArmorPoseDetector::PreparedInput input;
    ekf::DetectorTimings detector_timings;
    std::vector<ekf::ArmorDetection> detections;
    Clock::time_point preprocess_finished;
    Clock::time_point inference_finished;

    void prepare(const ekf::ArmorPoseDetector& detector) {
        detector.prepare(source.bgr, input, detector_timings);
        preprocess_finished = Clock::now();
    }

    void infer(ekf::ArmorPoseDetector& detector) {
        detections = detector.infer(source.bgr, input, detector_timings);
        inference_finished = Clock::now();
    }
};

// 预取线程独占相机读取，把颜色转换和模型输入打包移到后台。
// 待处理区只保留最新帧，从而避免推理跟不上输入时不断积累旧帧。
class FramePrefetch {
public:
    FramePrefetch(ekf::CameraFrameReader& reader, const ekf::ArmorPoseDetector& detector,
                  std::chrono::milliseconds poll_interval)
        : worker_([this, &reader, &detector, poll_interval](std::stop_token stop) {
              run(stop, reader, detector, poll_interval);
          }) {}

    bool take(PreparedFrame& frame, std::stop_token stop) {
        std::unique_lock lock(mutex_);
        if (!ready_changed_.wait(lock, stop, [&] { return ready_ || error_; }) ||
            stop.stop_requested()) {
            return false;
        }
        if (error_) {
            std::rethrow_exception(error_);
        }
        // 已有更近的帧在预处理时，允许短暂等待，超时就继续处理已就绪的帧。
        if (preparing_ && Clock::now() - pending_.preprocess_finished >= std::chrono::milliseconds(2)) {
            ready_changed_.wait_for(lock, stop, std::chrono::microseconds(750),
                                    [&] { return !preparing_ || error_; });
            if (stop.stop_requested()) {
                return false;
            }
            if (error_) {
                std::rethrow_exception(error_);
            }
        }
        // 交换整帧的所有权。当前帧由消费方独占，旧缓冲可供预取线程复用。
        std::swap(frame, pending_);
        ready_ = false;
        return true;
    }

private:
    void run(std::stop_token stop, ekf::CameraFrameReader& reader,
             const ekf::ArmorPoseDetector& detector, std::chrono::milliseconds poll_interval) {
        imca::configure_thread("CAPTURE");
        try {
            PreparedFrame next;
            while (!stop.stop_requested()) {
                if (!reader.try_get_frame(next.source)) {
                    std::unique_lock lock(mutex_);
                    ready_changed_.wait_for(lock, stop, poll_interval, [] { return false; });
                    continue;
                }
                {
                    const std::lock_guard lock(mutex_);
                    preparing_ = true;
                }
                // 预处理在锁外执行，推理线程仍可取走上一份已准备好的输入。
                next.prepare(detector);
                {
                    // 保留最新的待处理帧。当前推理中的帧仍由推理线程独占。
                    const std::lock_guard lock(mutex_);
                    std::swap(next, pending_);
                    ready_ = true;
                    preparing_ = false;
                }
                ready_changed_.notify_one();
            }
        } catch (...) {
            {
                const std::lock_guard lock(mutex_);
                error_ = std::current_exception();
            }
            ready_changed_.notify_one();
        }
    }

    std::mutex mutex_;
    std::condition_variable_any ready_changed_;
    PreparedFrame pending_;
    bool ready_ = false;
    bool preparing_ = false;
    std::exception_ptr error_;
    // 最后构造，析构时先请求停止并等待线程退出。
    std::jthread worker_;
};

// 推理线程负责预热、前向传播、解码和灯条精修。主线程接过完整检测结果后继续做三维跟踪与显示。
class FramePipeline {
public:
    FramePipeline(ekf::CameraFrameReader& reader, ekf::ArmorPoseDetector& detector,
                  std::chrono::milliseconds poll_interval, Clock::duration inference_interval)
        : worker_([this, &reader, &detector, poll_interval, inference_interval](std::stop_token stop) {
              run(stop, reader, detector, poll_interval, inference_interval);
          }) {}

    double wait_for_warmup() {
        std::unique_lock lock(mutex_);
        changed_.wait(lock, [&] { return warmup_ms_ || error_; });
        if (error_) {
            std::rethrow_exception(error_);
        }
        return *warmup_ms_;
    }

    bool wait_for_frame(PreparedFrame& frame, std::chrono::milliseconds timeout) {
        std::unique_lock lock(mutex_);
        if (!changed_.wait_for(lock, timeout, [&] { return ready_ || error_; })) {
            return false;
        }
        if (error_) {
            std::rethrow_exception(error_);
        }
        std::swap(frame, result_);
        ready_ = false;
        changed_.notify_one();
        return true;
    }

private:
    void run(std::stop_token stop, ekf::CameraFrameReader& reader,
             ekf::ArmorPoseDetector& detector, std::chrono::milliseconds poll_interval,
             Clock::duration inference_interval) {
        imca::configure_thread("INFERENCE");
        try {
            const auto warmup_started = Clock::now();
            detector.warm_up();
            {
                const std::lock_guard lock(mutex_);
                warmup_ms_ = milliseconds(warmup_started);
            }
            changed_.notify_one();

            std::optional<FramePrefetch> prefetch;
            const auto* inline_capture = std::getenv("EKF_INLINE_CAPTURE");
            if (!inline_capture || std::string_view(inline_capture)!="1")
                prefetch.emplace(reader, detector, poll_interval);
            PreparedFrame next;
            auto next_inference = Clock::now();
            while (!stop.stop_requested()) {
                if (Clock::now() < next_inference) {
                    std::unique_lock lock(mutex_);
                    changed_.wait_until(lock, stop, next_inference, [] { return false; });
                }
                // 等到允许启动推理时再取出最新帧，节流期间预取线程继续更新待处理槽。
                if (prefetch) {
                    if (!prefetch->take(next, stop)) return;
                } else {
                    if (stop.stop_requested()) return;
                    if (!reader.wait_for_frame(next.source, std::chrono::milliseconds(100))) continue;
                    next.prepare(detector);
                }
                next_inference = Clock::now() + inference_interval;
                next.infer(detector);
                {
                    std::unique_lock lock(mutex_);
                    // 消费方落后时覆盖旧结果，推理不等待显示。
                    if (stop.stop_requested()) return;
                    std::swap(next, result_);
                    ready_ = true;
                }
                changed_.notify_one();
            }
        } catch (...) {
            {
                const std::lock_guard lock(mutex_);
                error_ = std::current_exception();
            }
            changed_.notify_one();
        }
    }

    std::mutex mutex_;
    std::condition_variable_any changed_;
    std::optional<double> warmup_ms_;
    PreparedFrame result_;
    bool ready_ = false;
    std::exception_ptr error_;
    std::jthread worker_;
};

}  // namespace imca
