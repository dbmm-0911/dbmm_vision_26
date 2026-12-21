// 模块：程序入口与逐帧处理。将仿真取帧、检测、三维观测、EKF 跟踪和显示串成一条流水线。
#include <array>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include <opencv2/calib3d.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "app_config.hpp"
#include "light_bar_refinement.hpp"
#include "model_view.hpp"
#include "xyz_simulation.hpp"
#include "gimbal_view.hpp"
#include "frame_recording.hpp"
#include "control_scheduler.hpp"

namespace {

using Clock = std::chrono::steady_clock;
using Seconds = std::chrono::duration<double>;

volatile std::sig_atomic_t stop_requested = 0;
void stop_signal(int) { stop_requested = 1; }

std::uint64_t unix_now_ns() {
    return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count());
}

enum TimingStage : std::size_t {
    FrameAcquire, ColorConvert, Letterbox, BlobCreate, SetInput, PreprocessTotal,
    PipelineQueue, ResultQueue, PreprocessOverlap, Inference, Decode,
    KeypointRefinement, PoseEstimation, Tracking, Rendering, Display,
    GuiEvents, PreRenderTotal, FrameTotal, FrameWithGui,
    CaptureToRead, CaptureToTracking, CaptureToGui, TimingStageCount
};

constexpr std::size_t kTimingWindow = 120;
constexpr std::array<std::string_view, TimingStageCount> kTimingNames{
    "frame_acquire", "color_convert", "letterbox", "blob_create", "set_input", "preprocess_total",
    "pipeline_queue", "result_queue", "preprocess_overlap", "inference",
    "decode_nms", "keypoint_refine", "pose_estimation", "tracking", "rendering",
    "display", "gui_events", "pre_render_total", "frame_total", "frame_with_gui",
    "capture_to_read", "capture_to_tracking", "capture_to_gui"};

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
    Clock::time_point started_{};
    Clock::time_point finished_{};
};

double milliseconds(Clock::time_point start, Clock::time_point end = Clock::now()) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

// 图像、同步位姿、模型输入和检测结果一起交接，避免不同线程混用不同帧的数据。
// 完成时间在线程交接前记录，用于区分计算时间和等待时间。
struct PreparedFrame {
    ekf::SimulatorFrame source;
    ekf::ArmorPoseDetector::PreparedInput input;
    ekf::DetectorTimings detector_timings;
    std::vector<ekf::ArmorDetection> detections;
    Clock::time_point preprocess_finished;
    Clock::time_point inference_finished;
};

void prepare_frame(PreparedFrame& frame, const ekf::ArmorPoseDetector& detector) {
    detector.prepare(frame.source.bgr, frame.input, frame.detector_timings);
    frame.preprocess_finished = Clock::now();
}

// 预取线程独占共享内存读取，把颜色转换和模型输入打包移到后台。
// 待处理区只保留最新帧，从而避免推理跟不上输入时不断积累旧帧。
class FramePrefetch {
public:
    FramePrefetch(ekf::SimulatorFrameReader& reader, const ekf::ArmorPoseDetector& detector,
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
    void run(std::stop_token stop, ekf::SimulatorFrameReader& reader,
             const ekf::ArmorPoseDetector& detector, std::chrono::milliseconds poll_interval) {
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
                prepare_frame(next, detector);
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
    FramePipeline(ekf::SimulatorFrameReader& reader, ekf::ArmorPoseDetector& detector,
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
    void run(std::stop_token stop, ekf::SimulatorFrameReader& reader,
             ekf::ArmorPoseDetector& detector, std::chrono::milliseconds poll_interval,
             Clock::duration inference_interval) {
        try {
            const auto warmup_started = Clock::now();
            detector.warm_up();
            {
                const std::lock_guard lock(mutex_);
                warmup_ms_ = milliseconds(warmup_started);
            }
            changed_.notify_one();

            FramePrefetch prefetch(reader, detector, poll_interval);
            PreparedFrame next;
            auto next_inference = Clock::now();
            while (!stop.stop_requested()) {
                if (Clock::now() < next_inference) {
                    std::unique_lock lock(mutex_);
                    changed_.wait_until(lock, stop, next_inference, [] { return false; });
                }
                // 等到允许启动推理时再取出最新帧，节流期间预取线程继续更新待处理槽。
                if (!prefetch.take(next, stop)) {
                    return;
                }
                next_inference = Clock::now() + inference_interval;
                next.detections = detector.infer(next.source.bgr, next.input, next.detector_timings);
                next.inference_finished = Clock::now();
                {
                    std::unique_lock lock(mutex_);
                    // 结果槽已满时等待主线程取走，已经完成推理的结果不会被覆盖。
                    if (!changed_.wait(lock, stop, [&] { return !ready_; }) || stop.stop_requested()) {
                        return;
                    }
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

void show(const std::string& window, cv::Mat image, const ekf::VisualStyle& style,
          const std::string& status, const cv::Mat& suffix = {}) {
    ekf::draw_status(image, status, style, suffix);
    cv::imshow(window, image);
}

}  // namespace

int main(int argc, char** argv) {
    const auto application_started = Clock::now();
    if (argc > 2) {
        std::cerr << "Usage: " << argv[0] << " [config.yaml]\n";
        return 1;
    }
    try {
        const auto config = ekf::load_config(argc == 2 ? argv[1] : EKF_DEFAULT_CONFIG_PATH);
        std::optional<ekf::FrameRecorder> recorder;
        if (const auto* path=std::getenv("EKF_RECORD_DIR");path && *path) {
            recorder.emplace(path,argc==2 ? argv[1] : EKF_DEFAULT_CONFIG_PATH);
            std::cout << "P0 EKF recording: " << recorder->directory() << '\n';
        }
        ekf::SimulatorFrameReader reader(config.simulator);
        if (config.gimbal.enabled) reader.command_gimbal(unix_now_ns(),{},-1);
        std::signal(SIGINT,stop_signal);
        std::signal(SIGTERM,stop_signal);
        ekf::ArmorPoseDetector detector(config.detector);
        std::cout << "Detector backend: " << detector.backend_name()
                  << " (OpenCV thread limit: " << cv::getNumThreads() << ")\n";

        std::optional<FramePipeline> pipeline;
        double warmup_ms;
        if (config.frame_pipeline) {
            const auto inference_interval = config.pipeline_max_fps > 0
                ? std::chrono::ceil<Clock::duration>(Seconds(1.0 / config.pipeline_max_fps))
                : Clock::duration::zero();
            pipeline.emplace(reader, detector, config.simulator.poll_interval, inference_interval);
            warmup_ms = pipeline->wait_for_warmup();
        } else {
            const auto warmup_started = Clock::now();
            detector.warm_up();
            warmup_ms = milliseconds(warmup_started);
        }
        std::cout << std::fixed << std::setprecision(3)
                  << "Model warmup (ms): " << warmup_ms << std::endl;

        ekf::PnPSolver pnp_solver(config.pnp);
        ekf::ObservationFrame observation_frame(config.camera);
        ekf::RobotTracker tracker(config.tracker);
        const ekf::PlateAssociation association(config.association);
        std::optional<ekf::ControlScheduler> gimbal;
        if (config.gimbal.enabled) gimbal.emplace(config.gimbal,
            [&reader, armed=config.gimbal.fire.enabled](std::uint64_t ns,cv::Vec2d angle,double distance,bool fire) {
                reader.command_gimbal(ns,angle,distance,armed && fire);
            });
        std::optional<ekf::GimbalPlan> gimbal_plan;
        ekf::GimbalState gimbal_state{};
        std::string gimbal_fire_status="OFF";
        std::string gimbal_status = "Waiting for target / synchronized pose";
        const auto stop_gimbal = [&](const std::string& reason) {
            if (gimbal) gimbal->clear(reason);
            gimbal_plan.reset();
            gimbal_status = reason;gimbal_fire_status=config.gimbal.fire.enabled?"no_control_solution":"OFF";
        };

        PreparedFrame prepared;
        auto& frame = prepared.source;
        Clock::time_point previous_forward_started{};
        Clock::time_point previous_forward_finished{};
        std::optional<std::uint64_t> previous_sequence;
        std::uint64_t previous_timestamp_ns = 0;
        std::array<std::uint64_t,4> qualified_ns{}, qualified_since{};
        std::uint64_t last_update_ns = 0;
        std::uint64_t last_update_utc = 0;
        ekf::ClockBridge input_clock;

        std::optional<ekf::XYZSimulation> xyz_simulation;
        if (!gimbal && config.show_xyz_mpc) xyz_simulation.emplace();
        ekf::GimbalFeedback preview_feedback(config.gimbal);
        ekf::AimReferenceGenerator preview_generator(config.gimbal.aim);
        ekf::AimPreview preview;
        std::optional<ekf::GimbalMpc> preview_mpc;
        if (config.reference_preview && config.show_gimbal_mpc) {
            auto options = config.gimbal;
            options.mpc.horizon = ekf::AimPreview::intervals;
            options.mpc.dt = ekf::AimPreview::step_ns * 1e-9;
            preview_mpc.emplace(options);
        }
        std::string preview_status = "Waiting for frames";
        std::ofstream preview_csv;
        unsigned preview_frames = 0;
        if (config.reference_preview && recorder) {
            preview_csv.open(recorder->directory() / "preview.csv");
            if (!preview_csv) throw std::runtime_error("Cannot open preview.csv");
            preview_csv << "frame_ns,display_ns,solve_ms,index,launch_ns,slot,yaw_rad,pitch_rad,flight_s,residual_m,stationary_spin,center_displacement_m,mpc_yaw_rad,mpc_pitch_rad,mpc_yaw_rate,mpc_pitch_rate,mpc_ms,mpc_converged\n"
                        << std::setprecision(12);
        }
        const auto clear_preview = [&](const char* reason) {
            preview = {};
            preview_generator.reset();
            preview_feedback.reset();
            preview_status = reason;
        };
        const double panel_aspect = 600.0/900;
        auto model_size = config.style.model_window_size;
        if (config.reference_preview || gimbal || xyz_simulation) model_size.width += cvRound(model_size.height * panel_aspect);
        const auto model_view = [&](const cv::Mat& camera_view) {
            if (!config.reference_preview && !gimbal && !xyz_simulation) return camera_view;
            cv::Mat panel, combined;
            const auto source = config.reference_preview
                ? ekf::preview_panel(preview,preview_status,preview_mpc.has_value())
                : gimbal
                ? ekf::gimbal_panel(gimbal_plan ? &*gimbal_plan : nullptr,gimbal_state,config.gimbal.mpc.dt,gimbal_status,gimbal_fire_status)
                : xyz_simulation->panel();
            cv::resize(source, panel, {std::max(1, cvRound(camera_view.rows * panel_aspect)),
                                      camera_view.rows});
            cv::hconcat(camera_view, panel, combined);
            return combined;
        };
        cv::namedWindow(config.model_window, cv::WINDOW_NORMAL);
        cv::resizeWindow(config.model_window, model_size.width, model_size.height);
        if (!config.single_window) {
            cv::namedWindow(config.detection_window, cv::WINDOW_NORMAL);
            cv::namedWindow(config.blank_model_window, cv::WINDOW_NORMAL);
            cv::resizeWindow(config.blank_model_window, config.style.model_window_size.width,
                             config.style.model_window_size.height);
        }
        const cv::Mat idle_camera(config.simulator.height, config.simulator.width,
                                  CV_8UC3, config.style.background_color);
        const int status_height = cv::getTextSize("FPS", cv::FONT_HERSHEY_SIMPLEX,
            config.style.fps_font_scale, config.style.line_width, nullptr).height;
        const cv::Mat not_tracking = ekf::render_status_label(
            config.not_tracking_text, config.status_font, status_height);
        const auto show_idle = [&] {
            clear_preview("Waiting for frames");
            const std::string status = "FPS: 0.0  Waiting for frames";
            if (!config.single_window) {
                show(config.detection_window, idle_camera.clone(), config.style, status);
                show(config.blank_model_window, idle_camera.clone(), config.style, status, not_tracking);
            }
            auto idle_view = idle_camera.clone();
            ekf::draw_status(idle_view, status, config.style, not_tracking);
            cv::imshow(config.model_window, model_view(idle_view));
        };
        show_idle();

        auto next_status = Clock::now() + config.status_interval;
        auto fps_start = Clock::now();
        auto last_frame_processed = fps_start;
        unsigned frames_counted = 0;
        double fps = 0.0;
        bool idle = true;
        TimingWindow timings;
        const auto refresh_interval = config.max_refresh_hz > 0
            ? std::chrono::ceil<Clock::duration>(Seconds(1.0 / config.max_refresh_hz))
            : Clock::duration::zero();
        auto next_refresh = Clock::now();
        std::cout << "Frame pipeline: " << (pipeline ? "on" : "off") << std::endl;
        int key;

        do {
            // 流水线模式在这里取得完整检测结果。串行模式先取图，检测随后在主线程完成。
            const bool received = pipeline ? pipeline->wait_for_frame(prepared, config.frame_timeout)
                                           : reader.wait_for_frame(frame, config.frame_timeout);
            if (!received) {
                const auto now = Clock::now();
                if (gimbal && Seconds(now-last_frame_processed).count() >= config.gimbal.timeout_seconds)
                    stop_gimbal("Stopped: frame timeout");
                if (!idle && (now - last_frame_processed >= config.fps_interval ||
                    (config.reference_preview && Seconds(now-last_frame_processed).count() >= config.gimbal.timeout_seconds))) {
                    if (xyz_simulation) xyz_simulation->reset();
                    show_idle();
                    idle = true;
                    fps_start = now;
                    fps = 0.0;
                    frames_counted = 0;
                }
                if (now >= next_status) {
                    std::cout << "Waiting for simulator frames.\n";
                    next_status = now + config.status_interval;
                }
                key = cv::waitKey(config.key_poll_ms);
                continue;
            }
            // Use a local monotonic timeline for follow mode. A wall-clock step can
            // invalidate a queued image but must not invalidate the previous good posterior.
            auto frame_time = frame.timestamp_ns;
            const auto steady = std::chrono::duration_cast<std::chrono::nanoseconds>(
                Clock::now().time_since_epoch()).count();
            if (gimbal) {
                const auto capture = ekf::capture_steady_ns(frame.timestamp_ns, unix_now_ns(),
                                                            steady, config.gimbal.timeout_seconds);
                if (!capture) {
                    // The scheduler independently expires the last good input at 200 ms.
                    key=cv::waitKey(config.key_poll_ms);
                    continue;
                }
                frame_time = *capture;
            } else if (!input_clock.observe(steady,unix_now_ns())) {
                clear_preview("Clock reset");
                tracker=ekf::RobotTracker(config.tracker);
                observation_frame=ekf::ObservationFrame(config.camera);
                previous_sequence.reset();previous_timestamp_ns=0;last_update_ns=0;
                if (xyz_simulation) xyz_simulation->reset();
            }
            // 用仿真时间戳计算滤波步长。序号或时间戳未递增的帧不参与处理。
            if (previous_sequence && (*previous_sequence >= frame.sequence ||
                                      previous_timestamp_ns >= frame_time)) {
                std::cerr << "Skipping non-increasing simulator frame " << frame.sequence << '\n';
                key = cv::waitKey(config.key_poll_ms);
                continue;
            }

            const bool first_frame = !previous_sequence;
            const double dt = first_frame ? 0.0
                : Seconds(std::chrono::nanoseconds(frame_time - previous_timestamp_ns)).count();
            previous_sequence = frame.sequence;
            previous_timestamp_ns = frame_time;

            std::array<double, TimingStageCount> timing_sample{};
            if (pipeline) {
                // 推理排队时间扣除输入绑定耗时。结果排队时间从检测完成到主线程取走计算。
                timing_sample[PipelineQueue] = milliseconds(prepared.preprocess_finished,
                    prepared.detector_timings.forward_started) - prepared.detector_timings.set_input_ms;
                timing_sample[ResultQueue] = milliseconds(prepared.inference_finished);
                // 重叠量是本帧预处理时间区间与上一帧前向传播时间区间的交集长度。
                const auto overlap_start = std::max(frame.color_convert_started, previous_forward_started);
                const auto overlap_end = std::min(prepared.preprocess_finished, previous_forward_finished);
                timing_sample[PreprocessOverlap] = std::max(0.0, milliseconds(overlap_start, overlap_end));
            } else {
                prepare_frame(prepared, detector);
                prepared.detections = detector.infer(frame.bgr, prepared.input, prepared.detector_timings);
            }
            timing_sample[FrameAcquire] = milliseconds(frame.processing_started, frame.color_convert_started);
            timing_sample[ColorConvert] = frame.color_convert_ms;

            // 图像检测阶段：网络给出四个粗略角点，灯条精修后得到原图像素坐标。
            auto& bgr = frame.bgr;
            auto& detector_timing = prepared.detector_timings;
            auto& detections = prepared.detections;
            ekf::ProcessingRecord recording;
            if (recorder) recording.raw_detections = detections;
            timing_sample[Letterbox] = detector_timing.letterbox_ms;
            timing_sample[BlobCreate] = detector_timing.blob_ms;
            timing_sample[SetInput] = detector_timing.set_input_ms;
            timing_sample[PreprocessTotal] = timing_sample[ColorConvert] + timing_sample[Letterbox] +
                                             timing_sample[BlobCreate] + timing_sample[SetInput];
            timing_sample[Inference] = milliseconds(detector_timing.forward_started, detector_timing.forward_finished);
            previous_forward_started = detector_timing.forward_started;
            previous_forward_finished = detector_timing.forward_finished;
            timing_sample[Decode] = detector_timing.decode_ms;
            auto stage_started = Clock::now();
            ekf::refine_armor_keypoints(bgr, detections, config.detector.light_bar);
            if (recorder) recording.refined_detections = detections;
            timing_sample[KeypointRefinement] = milliseconds(stage_started);

            stage_started = Clock::now();
            // 三维观测阶段：PnP 求光学坐标系下的位姿，再变换到统一的跟踪坐标系。
            const auto camera = observation_frame.camera_transform(frame);
            std::vector<ekf::PlateMeasurement> observed;
            std::vector<bool> precision_observations;
            std::vector<ekf::PlateOutline> observed_outlines;
            if (camera) {
                observed.reserve(detections.size());
                observed_outlines.reserve(detections.size());
                for (const auto& detection : detections) {
                    std::optional<ekf::ArmorPose> prior;
                    if(tracker.initialized()&&dt<config.gimbal.timeout_seconds){
                        double best=1e100;cv::Point2d center;for(auto point:detection.keypoints)center+=cv::Point2d(point)*.25;
                        for(const auto& plate:tracker.plates(dt)){
                            const auto optical=camera->rotation.t()*(plate.center-camera->origin);if(optical[2]<=.1)continue;
                            const cv::Point2d projected(config.pnp.camera_matrix(0,0)*optical[0]/optical[2]+config.pnp.camera_matrix(0,2),config.pnp.camera_matrix(1,1)*optical[1]/optical[2]+config.pnp.camera_matrix(1,2));
                            const double distance=cv::norm(projected-center);
                            if(distance<best&&distance<std::max(12.,.5*std::hypot(detection.box.width,detection.box.height))){
                                best=distance;ekf::ArmorPose pose;pose.tvec=optical;cv::Rodrigues(camera->rotation.t()*plate.rotation,pose.rvec);prior=pose;
                            }
                        }
                    }
                    ekf::YawConstraint constraint;cv::Matx33d tilt=cv::Matx33d::eye();
                    if(auto snapshot=tracker.snapshot();config.pnp.yaw_support_from_tracker&&snapshot){const double p=snapshot->state[15],r=snapshot->state[16];tilt=cv::Matx33d(std::cos(p),0,std::sin(p),0,1,0,-std::sin(p),0,std::cos(p))*cv::Matx33d(1,0,0,0,std::cos(r),-std::sin(r),0,std::sin(r),std::cos(r));}
                    constraint.optical_from_level=camera->rotation.t()*tilt;
                    std::optional<ekf::YawConstraint> yaw_context=constraint;if(config.pnp.yaw_support_from_tracker&&!tracker.initialized())yaw_context.reset();
                    const auto observation = pnp_solver.solve(detection,prior,yaw_context);
                    if (recorder) recording.pnp.push_back(observation);
                    if (!observation) {
                        continue;
                    }
                    cv::Matx33d model_to_optical;
                    cv::Rodrigues(observation->pose.rvec, model_to_optical);
                    const cv::Matx33d rotation = camera->rotation * model_to_optical;
                    precision_observations.push_back(detection.light_refined&&!detection.network_corner_fallback&&observation->pose.reprojection_error_px<=2.&&detection.confidence>=.5F&&
                        detection.light_color==config.detector.light_bar.target_color&&detection.light_color!=0&&
                        detection.network_keypoint_confidence.has_value() &&
                        std::all_of(detection.network_keypoint_confidence->begin(),detection.network_keypoint_confidence->end(),[](float c){return std::isfinite(c)&&c>=.9F;}));
                    observed.push_back(observation_frame.measurement(*observation, *camera, rotation));
                    precision_observations.back()=precision_observations.back()&&observed.back().rotation.has_value();
                    observed_outlines.push_back(ekf::outline(
                        observed.back().center, rotation * cv::Vec3d(1, 0, 0),
                        rotation * cv::Vec3d(0, 1, 0), config.pnp));
                }
            }
            if (recorder && !camera) recording.pnp.resize(detections.size());
            timing_sample[PoseEstimation] = milliseconds(stage_started);

            stage_started = Clock::now();
            // 跟踪阶段：先预测或初始化，再关联并联合更新。长期没有有效观测时重置状态。
            if (tracker.initialized() &&
                Seconds(std::chrono::nanoseconds(frame_time - last_update_ns)).count() >
                    config.track_timeout_seconds) {
                tracker = ekf::RobotTracker(config.tracker);
                if (xyz_simulation) xyz_simulation->reset();
                clear_preview("Waiting for target");
                if (gimbal) stop_gimbal("Stopped: target lost");
            }
            if(!tracker.initialized()){qualified_ns.fill(0);qualified_since.fill(0);}
            std::size_t associated = 0;
            unsigned qualified_slots=0;
            auto record_quality = [&](const ekf::PlateMatch& match) {
                if(match.slot>=qualified_ns.size())return;
                const bool valid=precision_observations[match.observation];
                const auto last=qualified_ns[match.slot];
                if(!valid || !last || frame.timestamp_ns<=last ||
                   (frame.timestamp_ns-last)*1e-9>config.gimbal.fire.max_observation_age)
                    qualified_since[match.slot]=valid ? frame.timestamp_ns : 0;
                qualified_ns[match.slot]=valid ? frame.timestamp_ns : 0;
                if(valid)qualified_slots |= 1u << match.slot;
            };
            std::optional<ekf::PlateMatch> seed;
            if (tracker.initialized()) {
                tracker.predict(dt);
            } else {
                seed = tracker.initialize(observed);
                if (seed) {
                    if (recorder) recording.matches.push_back(*seed);
                    associated = 1;record_quality(*seed);
                    last_update_ns = frame_time;
                }
            }
            // 初始化已经使用了种子观测。关联时保留它占用的槽位，只融合其余相容观测。
            if (camera && tracker.initialized() && observed.size() > associated) {
                const auto prediction = tracker.plates();
                const auto matches = association.match(tracker, observed, prediction,
                                                       camera->origin, seed);
                if (!matches.empty() &&
                    tracker.update(tracker.joint_observation(observed, prediction, matches))) {
                    associated += matches.size();
                    for(const auto& m:matches)record_quality(m);
                    if (recorder) recording.matches.insert(recording.matches.end(),matches.begin(),matches.end());
                    last_update_ns = frame_time;
                }
            }
            // Reacquire on the next frame so PnP cannot reuse the divergent pose prior.
            const char* divergence = tracker.reset_if_divergent(observed, associated != 0, dt);
            if (divergence) {
                std::cerr << "EKF reset at frame " << frame.sequence << " (" << divergence << ")\n";
                associated = 0;
                last_update_ns = 0;
                recording.matches.clear();
                qualified_slots = 0;
                if (xyz_simulation) xyz_simulation->reset();
                clear_preview("Reacquiring target");
                next_refresh = Clock::time_point{};
            }
            if (associated) {
                last_update_utc = frame.timestamp_ns;
            }
            if (gimbal) {
                if (camera && tracker.initialized()) {
                    if (associated) preview_generator.observe_center(tracker, frame_time);
                    const bool fixed = preview_generator.stationary_spin(tracker, frame_time);
                    gimbal->publish({fixed ? tracker.stationary_center_forecast() : tracker,
                                     frame.timestamp_ns,last_update_utc,frame.sequence,*camera,
                                     qualified_slots!=0,frame_time,last_update_ns,
                                     fixed && std::abs(tracker.snapshot()->state[10])>=3.,qualified_slots,qualified_ns,qualified_since});
                } else {
                    preview_generator.reset();
                    stop_gimbal("Stopped: target / pose unavailable");
                }
                const auto control=gimbal->report();
                gimbal_plan=control.plan;
                recording.aim=control.aim;
                recording.fire=control.fire;recording.mechanical_reachable=control.mechanical_reachable;
                recording.reference_ms=control.reference_ms;
                recording.muzzle_assumed_camera=control.muzzle_assumed_camera;
                gimbal_state=control.feedback;
                gimbal_status=control.status;
                gimbal_fire_status=config.gimbal.fire.enabled?(control.fire.fire?"SHOT":control.fire.reason):"OFF";
                if(camera&&camera->actuator)gimbal_fire_status+=" | hits "+std::to_string(camera->actuator->hits)+"/"+std::to_string(camera->actuator->shots);
                recording.control_source_frame_ns=control.frame_ns;
                recording.control_observation_ns=control.observation_ns;
                // Commands are issued by the control thread, independently of this image frame.
                // Only claim a per-frame command when its feedback source is this exact frame.
                if(control.frame_ns==frame.timestamp_ns && control.command_ns) {
                    recording.command_timestamp_ns=control.command_ns;
                    recording.command_sent_timestamp_ns=control.sent_ns;
                    if(control.plan) recording.command_angle=control.plan->command_angle;
                }
            }
            timing_sample[Tracking] = milliseconds(stage_started);

            // 从接收该帧开始计时，直到跟踪更新结束。两个模型视图共享从同一后验状态外推的结果。
            const auto pre_render_finished = Clock::now();
            const double latency = Seconds(pre_render_finished - frame.processing_started).count();
            timing_sample[PreRenderTotal] = milliseconds(frame.processing_started, pre_render_finished);
            // Talos 的帧时间戳是 Unix 时间，早于图像提交到共享内存。
            // 端到端延迟使用 Unix 时间比较。内部耗时和显示外推使用单调时钟。
            const auto now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::system_clock::now().time_since_epoch()).count();
            const double capture_to_tracking = now_ns > 0 && frame.timestamp_ns > 0 &&
                frame.timestamp_ns <= static_cast<std::uint64_t>(now_ns)
                ? (static_cast<std::uint64_t>(now_ns) - frame.timestamp_ns) / 1'000'000.0
                : std::numeric_limits<double>::quiet_NaN();
            timing_sample[CaptureToTracking] = capture_to_tracking;
            timing_sample[CaptureToRead] = capture_to_tracking - timing_sample[PreRenderTotal];

            if (recorder) {
                recording.camera=camera;
                recording.measurements=observed;
                recording.tracker=tracker.snapshot();
                recording.plan=gimbal_plan;
                recording.feedback=gimbal_state;
                recording.processing_finished_timestamp_ns=unix_now_ns();
                recording.tracking_status=divergence ? std::string("reset_")+divergence :
                    !tracker.initialized() ? "uninitialized" :
                    (seed ? "initialized" : (associated ? "updated" : "predicted"));
                recorder->write(frame,recording);
            }

            last_frame_processed = pre_render_finished;
            next_status = last_frame_processed + config.status_interval;
            idle = false;
            ++frames_counted;
            if (last_frame_processed - fps_start >= config.fps_interval) {
                fps = frames_counted / Seconds(last_frame_processed - fps_start).count();
                frames_counted = 0;
                fps_start = last_frame_processed;
            }
            if (xyz_simulation && tracker.initialized()) {
                std::array<ekf::XYZState, ekf::XYZSimulation::steps> reference;
                for (int i = 0; i < ekf::XYZSimulation::steps; ++i) {
                    const double seconds = (i+1)*ekf::XYZSimulation::dt;
                    reference[i] = {tracker.center(seconds), tracker.velocity(seconds)};
                }
                xyz_simulation->record(frame.timestamp_ns, {tracker.center(), tracker.velocity()}, reference);
            }
            if (config.reference_preview) {
                if (!camera || !preview_feedback.record(frame.timestamp_ns, camera->rotation,
                                                         camera->origin, camera->pivot_origin)) {
                    clear_preview("Pose unavailable");
                } else if (!tracker.initialized() ||
                           (frame.timestamp_ns-last_update_ns)*1e-9 > config.gimbal.timeout_seconds) {
                    preview = {};
                    preview_generator.reset();
                    preview_status = "Waiting for fresh target";
                } else if (associated) {
                    preview_generator.observe_center(tracker, frame.timestamp_ns);
                }
            }
            // 显示刷新独立限频。两次刷新之间的帧仍参与检测和跟踪。
            const bool refresh = pre_render_finished >= next_refresh;
            if (refresh) {
                next_refresh = pre_render_finished + refresh_interval;
                stage_started = Clock::now();
                const bool has_prediction = tracker.initialized();
                std::vector<ekf::PlateOutline> predicted_outlines;
                if (camera && has_prediction) {
                    // 旋转矩阵前两列是板面向右和向下的方向，可结合实体尺寸还原四角。
                    for (const auto& plate : tracker.plates()) {
                        predicted_outlines.push_back(ekf::outline(
                            plate.center, plate.rotation * cv::Vec3d(1, 0, 0),
                            plate.rotation * cv::Vec3d(0, 1, 0), config.pnp));
                    }
                }
                std::array<cv::Mat, 2> views;
                auto& [overlay, blank] = views;
                overlay = config.single_window ? bgr : bgr.clone();
                if (!config.single_window) {
                    blank = cv::Mat(bgr.size(), bgr.type(), config.style.background_color);
                }
                if (camera) {
                    const auto canvases = std::span(views).first(config.single_window ? 1 : 2);
                    ekf::draw_model_views(canvases, observed_outlines, predicted_outlines, *camera,
                                          config.pnp, config.style);
                    if (has_prediction) {
                        ekf::draw_chassis_center(canvases, tracker.center(), *camera,
                                                 config.pnp, config.style);
                    }
                }

                const std::string common_status = cv::format("FPS: %.1f  Frame: %llu", fps,
                    static_cast<unsigned long long>(frame.sequence));
                const auto detail = has_prediction && camera
                    ? cv::format("  Frame prediction  Matches: %zu", associated)
                    : cv::format("  Processing: %.1f ms", latency * 1000);
                const cv::Mat suffix = has_prediction ? cv::Mat{} : not_tracking;
                const auto model_status = common_status + detail + (camera ? "" : "  Pose unavailable");
                ekf::draw_status(overlay, model_status, config.style, suffix);
                if (!config.single_window) {
                    ekf::draw_armor_detections(bgr, detections, config.style);
                    ekf::draw_status(bgr, common_status, config.style);
                    ekf::draw_status(blank, model_status, config.style, suffix);
                }

                if (config.reference_preview && preview_feedback.ready() && has_prediction &&
                    (frame.timestamp_ns-last_update_ns)*1e-9 <= config.gimbal.timeout_seconds) {
                    auto muzzle = preview_feedback.observer();
                    muzzle.position = camera->muzzle_origin.value_or(camera->origin);
                    const auto started = Clock::now();
                    preview = preview_generator.preview(tracker, frame.timestamp_ns, muzzle,
                                                        preview_feedback.state().angle[0]);
                    preview.solve_ms = milliseconds(started);
                    preview.camera_origin = !camera->muzzle_origin;
                    if (preview_mpc) {
                        try {
                            preview.fit_mpc(*preview_mpc, preview_feedback.state());
                        } catch (const std::invalid_argument&) {
                            preview.fit.reset();
                        } catch (const std::runtime_error&) {
                            preview.fit.reset();
                        }
                    }
                    preview_status = !preview.points.front() ? "No solution at frame time"
                                   : cv::format("%s   /   %.2f s forecast",
                                       !associated ? "Prediction only" : preview.stationary_spin ?
                                       "Stationary spin" : "Tracking", ekf::AimPreview::duration);
                }
                const auto combined_view = model_view(overlay);
                const auto rendered = Clock::now();
                timing_sample[Rendering] = milliseconds(stage_started, rendered);
                if (!config.single_window) {
                    cv::imshow(config.detection_window, bgr);
                }
                cv::imshow(config.model_window, combined_view);
                if (!config.single_window) {
                    cv::imshow(config.blank_model_window, blank);
                }
                timing_sample[Display] = milliseconds(rendered);
                if (gimbal && recorder && ++preview_frames % 150 == 0)
                    cv::imwrite((recorder->directory() / ("follow-" + std::to_string(frame.timestamp_ns)
                                + ".jpg")).string(), combined_view);
                if (preview_csv.is_open()) {
                    const auto displayed = unix_now_ns();
                    for (int i=0; i<=ekf::AimPreview::intervals; ++i) {
                        const auto& point = preview.points[i];
                        preview_csv << frame.timestamp_ns << ',' << displayed << ',' << preview.solve_ms
                                    << ',' << i << ',';
                        if (point) {
                            preview_csv << point->launch_ns << ',' << point->slot << ','
                                        << point->reference.angle[0] << ',' << point->reference.angle[1]
                                        << ',' << point->flight_seconds << ',' << point->residual_m;
                        } else preview_csv << ",,,,,";
                        preview_csv << ',' << preview.stationary_spin << ',' << preview.center_displacement_m;
                        if (preview.fit) {
                            const auto& state = preview.fitted(i);
                            preview_csv << ',' << state.angle[0] << ',' << state.angle[1]
                                        << ',' << state.rate[0] << ',' << state.rate[1]
                                        << ',' << preview.fit->solve_ms << ',' << preview.fit->converged;
                        } else preview_csv << ",,,,,,";
                        preview_csv << '\n';
                    }
                    if (++preview_frames % 150 == 0)
                        cv::imwrite((recorder->directory() / ("preview-" + std::to_string(frame.timestamp_ns)
                                     + ".jpg")).string(), combined_view);
                }
            }
            const auto frame_finished = Clock::now();
            timing_sample[FrameTotal] = milliseconds(frame.processing_started, frame_finished);
            key = cv::waitKey(config.key_poll_ms);
            const auto gui_finished = Clock::now();
            timing_sample[GuiEvents] = milliseconds(frame_finished, gui_finished);
            timing_sample[FrameWithGui] = milliseconds(frame.processing_started, gui_finished);
            timing_sample[CaptureToGui] = refresh
                ? capture_to_tracking + milliseconds(pre_render_finished, gui_finished)
                : std::numeric_limits<double>::quiet_NaN();
            if (first_frame) {
                std::cout << std::fixed << std::setprecision(3)
                          << "First frame (ms): inference=" << timing_sample[Inference]
                          << " pre_render=" << timing_sample[PreRenderTotal]
                          << " total=" << timing_sample[FrameTotal]
                          << " since_start=" << milliseconds(application_started, frame_finished)
                          << std::endl;
            }
            timings.add(timing_sample, refresh, frame.sequence, frame.processing_started, gui_finished);
        } while (key != config.exit_key_code && !stop_requested &&
                 cv::getWindowProperty(config.model_window,cv::WND_PROP_VISIBLE) != 0);

        if (gimbal) gimbal->stop();
        timings.flush();
        cv::destroyAllWindows();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "EKF error: " << error.what() << '\n';
        return 1;
    }
}
