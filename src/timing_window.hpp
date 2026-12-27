#pragma once

#include <algorithm>
#include <array>
#include "frame_pipeline.hpp"
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace imca {

enum TimingStage : std::size_t {
    FrameAcquire, ColorConvert, Letterbox, BlobCreate, SetInput, PreprocessTotal,
    PipelineQueue, ResultQueue, PreprocessOverlap, Inference, Decode,
    KeypointRefinement, Classification, PoseEstimation, Tracking, Rendering, Display,
    GuiEvents, PreRenderTotal, FrameTotal, FrameWithGui,
    CaptureToRead, CaptureToTracking, CaptureToGui, CaptureWait, TimingStageCount
};

constexpr std::size_t kTimingWindow = 120;
constexpr std::array<std::string_view, TimingStageCount> kTimingNames{
    "frame_acquire", "color_convert", "letterbox", "blob_create", "set_input", "preprocess_total",
    "pipeline_queue", "result_queue", "preprocess_overlap", "inference",
    "decode_nms", "keypoint_refine", "classification", "pose_estimation", "tracking", "rendering",
    "display", "gui_events", "pre_render_total", "frame_total", "frame_with_gui",
    "capture_to_read", "capture_to_tracking", "capture_to_gui", "capture_wait"};

// 按批次统计各阶段的耗时分布，同时记录实际刷新窗口的帧数。
class TimingWindow {
public:
    TimingWindow() {
        if (const auto* path = std::getenv("EKF_TIMING_CSV"); path && *path != '\0') {
            csv_.open(path);
            if (!csv_) {
                throw std::runtime_error("cannot open timing CSV");
            }
            csv_ << "window,sequence,refreshed";
            for (const auto name : kTimingNames) {
                csv_ << ',' << name;
            }
            csv_ << '\n' << std::fixed << std::setprecision(6);
        }
    }

    std::array<double, TimingStageCount> begin_frame(const PreparedFrame& prepared, bool pipelined) {
        std::array<double, TimingStageCount> sample{};
        const auto& frame = prepared.source;
        const auto& timing = prepared.detector_timings;
        if (pipelined) {
            sample[PipelineQueue] = milliseconds(prepared.preprocess_finished, timing.forward_started)
                                    - timing.set_input_ms;
            sample[ResultQueue] = milliseconds(prepared.inference_finished);
            // 本帧预处理与上一帧前向推理的重叠时间。
            const auto start = std::max(frame.color_convert_started, previous_forward_started_);
            const auto end = std::min(prepared.preprocess_finished, previous_forward_finished_);
            sample[PreprocessOverlap] = std::max(0.0, milliseconds(start, end));
        }
        sample[CaptureWait] = frame.capture_wait_ms;
        sample[FrameAcquire] = milliseconds(frame.processing_started, frame.color_convert_started);
        sample[ColorConvert] = frame.color_convert_ms;
        sample[Letterbox] = timing.letterbox_ms;
        sample[BlobCreate] = timing.blob_ms;
        sample[SetInput] = timing.set_input_ms;
        sample[PreprocessTotal] = sample[ColorConvert] + sample[Letterbox] + sample[BlobCreate] + sample[SetInput];
        sample[Inference] = milliseconds(timing.forward_started, timing.forward_finished);
        sample[Decode] = timing.decode_ms;
        previous_forward_started_ = timing.forward_started;
        previous_forward_finished_ = timing.forward_finished;
        return sample;
    }

    void add(const std::array<double, TimingStageCount>& sample, bool refreshed,
             std::uint64_t sequence, Clock::time_point started, Clock::time_point finished) {
        if (started_ == Clock::time_point{}) {
            started_ = started;
        }
        finished_ = finished;
        refreshes_ += refreshed;
        sequences_[count_] = sequence;
        refreshed_[count_] = refreshed;
        for (std::size_t stage = 0; stage < TimingStageCount; ++stage) {
            samples_[stage][count_] = sample[stage];
        }
        if (++count_ == kTimingWindow) {
            flush();
        }
    }

    void flush() {
        if (count_ != 0) {
            if (csv_.is_open()) {
                for (std::size_t i = 0; i < count_; ++i) {
                    csv_ << window_ << ',' << sequences_[i] << ',' << refreshed_[i];
                    for (const auto& stage : samples_) {
                        csv_ << ',' << stage[i];
                    }
                    csv_ << '\n';
                }
                csv_.flush();
            }
            print();
            ++window_;
            started_ = finished_;
            count_ = 0;
            refreshes_ = 0;
        }
    }

private:
    void print() const {
        std::cout << "\nTiming summary (last " << count_
                  << " frames, milliseconds; avg / p50 / p95 / max)\n";
        const double seconds = Seconds(finished_ - started_).count();
        std::cout << std::fixed << std::setprecision(3)
                  << "Refreshes: " << refreshes_ << " / " << count_
                  << "  elapsed_s=" << seconds
                  << "  processing_fps=" << count_ / seconds
                  << "  display_fps=" << refreshes_ / seconds << '\n';
        for (std::size_t stage = 0; stage < TimingStageCount; ++stage) {
            auto sorted = samples_[stage];
            const auto end = std::remove_if(sorted.begin(), sorted.begin() + count_,
                                            [](double value) { return !std::isfinite(value); });
            const auto valid_count = end - sorted.begin();
            if (valid_count == 0) {
                std::cout << std::left << std::setw(20) << kTimingNames[stage] << "n/a\n";
                continue;
            }
            std::sort(sorted.begin(), end);
            double sum = 0.0;
            for (auto it = sorted.begin(); it != end; ++it) sum += *it;
            const auto percentile = [&](double p) {
                const auto index = static_cast<std::size_t>(std::ceil(p * valid_count)) - 1;
                return sorted[index];
            };
            std::cout << std::left << std::setw(20) << kTimingNames[stage]
                      << std::right << std::fixed << std::setprecision(3)
                      << sum / valid_count << " / " << percentile(0.50)
                      << " / " << percentile(0.95) << " / " << *(end - 1) << '\n';
        }
        std::cout << std::flush;
    }

    std::array<std::array<double, kTimingWindow>, TimingStageCount> samples_{};
    std::array<std::uint64_t, kTimingWindow> sequences_{};
    std::array<bool, kTimingWindow> refreshed_{};
    std::ofstream csv_;
    std::size_t window_ = 0;
    std::size_t count_ = 0;
    std::size_t refreshes_ = 0;
    Clock::time_point previous_forward_started_{};
    Clock::time_point previous_forward_finished_{};
    Clock::time_point started_{};
    Clock::time_point finished_{};
};

}  // namespace imca
