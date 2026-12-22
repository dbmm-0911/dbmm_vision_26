#include "thread_runtime.hpp"
// 模块：程序入口与逐帧处理。将相机取帧、检测、三维观测、跟踪和显示串成一条流水线。
#include <array>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <vector>

#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "app_config.hpp"
#include "observation_pipeline.hpp"
#include "model_view.hpp"
#include "xyz_preview.hpp"
#include "gimbal_view.hpp"
#include "frame_recording.hpp"
#include "control_scheduler.hpp"
#include "frame_pipeline.hpp"
#include "timing_window.hpp"
#include "gui_dispatch.hpp"

namespace {

static_assert(std::atomic<bool>::is_always_lock_free);
std::atomic<bool> stop_requested{false};
void stop_signal(int) { stop_requested = 1; }

std::uint64_t unix_now_ns() {
    return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count());
}

void show(GuiDispatch& gui, const std::string& window, cv::Mat image, const ekf::VisualStyle& style,
          const std::string& status, const cv::Mat& suffix = {}) {
    ekf::draw_status(image, status, style, suffix);
    gui.imshow(window, image);
}

}  // namespace

int run_tracking(int argc, char** argv, GuiDispatch& gui) {
    imca::configure_thread("TRACKING");
    using namespace imca;
    const auto application_started = Clock::now();
    if (argc > 2) {
        std::cerr << "Usage: " << argv[0] << " [config.yaml] [--headless]\n";
        return 1;
    }
    try {
        const auto config_path = argc == 2 ? argv[1] : IMCA_DEFAULT_CONFIG_PATH;
        const auto config = ekf::load_config(config_path);
        std::optional<ekf::AsyncFrameRecorder> recorder;
        if (const auto* path=std::getenv("EKF_RECORD_DIR");path && *path) {
            recorder.emplace(path, config_path);
            std::cout << "Vision recording: " << recorder->directory() << '\n';
        }
        ekf::CameraFrameReader reader(config.camera_input, config.gimbal.enabled);
        std::cout << "Gimbal serial: " << config.camera_input.serial_device << " @ " << config.camera_input.serial_baud
                  << (config.gimbal.enabled ? " (feedback + MPC angles)" : " (feedback only)") << '\n';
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
            pipeline.emplace(reader, detector, config.camera_input.poll_interval, inference_interval);
            warmup_ms = pipeline->wait_for_warmup();
        } else {
            const auto warmup_started = Clock::now();
            detector.warm_up();
            warmup_ms = milliseconds(warmup_started);
        }
        std::cout << std::fixed << std::setprecision(3)
                  << "Model warmup (ms): " << warmup_ms << std::endl;

        ekf::ObservationPipeline observation(config);
        ekf::ObservationResult result;
        ekf::RobotTracker tracker(config.tracker);
        const ekf::PlateAssociation association(config.association);
        std::optional<ekf::ControlScheduler> gimbal;
        if (config.gimbal.enabled) gimbal.emplace(config.gimbal,
            [&reader](std::uint64_t ns,cv::Vec2d angle,double distance) {
                reader.command_gimbal(ns,angle,distance);
            }, [&reader] { return reader.latest_feedback(); });
        ekf::ControlReport control;
        const auto stop_gimbal = [&](const std::string& reason) {
            if (gimbal) gimbal->clear(reason);
            control.plan.reset();
            control.status = reason;
        };

        PreparedFrame prepared;
        std::vector<ekf::PlateOutline> predicted_outlines;
        auto& frame = prepared.source;
        std::optional<std::uint64_t> previous_sequence;
        std::uint64_t previous_timestamp_ns = 0;
        std::uint64_t last_update_ns = 0;
        std::uint64_t last_update_utc = 0;
        ekf::ClockBridge input_clock;

        std::optional<ekf::XYZPreview> xyz_preview;
        if (!gimbal && config.show_xyz_mpc) xyz_preview.emplace();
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
        unsigned preview_frames = 0;
        const auto clear_preview = [&](const char* reason) {
            preview = {};
            preview_generator.reset();
            preview_feedback.reset();
            preview_status = reason;
        };
        const double panel_aspect = 600.0/900;
        auto model_size = config.style.model_window_size;
        if (config.reference_preview || gimbal || xyz_preview) model_size.width += cvRound(model_size.height * panel_aspect);
        const auto model_view = [&](const cv::Mat& camera_view) {
            if (!config.reference_preview && !gimbal && !xyz_preview) return camera_view;
            cv::Mat panel, combined;
            const auto source = config.reference_preview
                ? ekf::preview_panel(preview,preview_status,preview_mpc.has_value())
                : gimbal
                ? ekf::gimbal_panel(control.plan ? &*control.plan : nullptr, control.feedback,
                                    config.gimbal.mpc.dt, control.status)
                : xyz_preview->panel();
            cv::resize(source, panel, {std::max(1, cvRound(camera_view.rows * panel_aspect)),
                                      camera_view.rows});
            cv::hconcat(camera_view, panel, combined);
            return combined;
        };
        gui.namedWindow(config.model_window, cv::WINDOW_NORMAL);
        gui.resizeWindow(config.model_window, model_size.width, model_size.height);
        if (!config.single_window) {
            gui.namedWindow(config.detection_window, cv::WINDOW_NORMAL);
            gui.namedWindow(config.blank_model_window, cv::WINDOW_NORMAL);
            gui.resizeWindow(config.blank_model_window, config.style.model_window_size.width,
                             config.style.model_window_size.height);
        }
        const cv::Mat idle_camera(config.camera_input.height, config.camera_input.width,
                                  CV_8UC3, config.style.background_color);
        const int status_height = cv::getTextSize("FPS", cv::FONT_HERSHEY_SIMPLEX,
            config.style.fps_font_scale, config.style.line_width, nullptr).height;
        const cv::Mat not_tracking = ekf::render_status_label(
            config.not_tracking_text, config.status_font, status_height);
        const auto show_idle = [&] {
            clear_preview("Waiting for frames");
            const std::string status = "FPS: 0.0  Waiting for frames";
            if (!config.single_window) {
                show(gui, config.detection_window, idle_camera.clone(), config.style, status);
                show(gui, config.blank_model_window, idle_camera.clone(), config.style, status, not_tracking);
            }
            auto idle_view = idle_camera.clone();
            ekf::draw_status(idle_view, status, config.style, not_tracking);
            gui.imshow(config.model_window, model_view(idle_view));
        };
        if (gui.enabled()) show_idle();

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
                    if (xyz_preview) xyz_preview->reset();
                    if (gui.enabled()) show_idle();
                    idle = true;
                    fps_start = now;
                    fps = 0.0;
                    frames_counted = 0;
                }
                if (now >= next_status) {
                    std::cout << "Waiting for camera frames.\n";
                    next_status = now + config.status_interval;
                }
                key = gui.waitKey(config.key_poll_ms);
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
                    key=gui.waitKey(config.key_poll_ms);
                    continue;
                }
                frame_time = *capture;
            } else if (!input_clock.observe(steady,unix_now_ns())) {
                clear_preview("Clock reset");
                tracker=ekf::RobotTracker(config.tracker);
                observation.reset();
                previous_sequence.reset();previous_timestamp_ns=0;last_update_ns=0;
                if (xyz_preview) xyz_preview->reset();
            }
            // 用取图时间戳计算滤波步长。序号或时间戳未递增的帧不参与处理。
            if (previous_sequence && (*previous_sequence >= frame.sequence ||
                                      previous_timestamp_ns >= frame_time)) {
                std::cerr << "Skipping non-increasing camera frame " << frame.sequence << '\n';
                key = gui.waitKey(config.key_poll_ms);
                continue;
            }

            const bool first_frame = !previous_sequence;
            const double dt = first_frame ? 0.0
                : Seconds(std::chrono::nanoseconds(frame_time - previous_timestamp_ns)).count();
            previous_sequence = frame.sequence;
            previous_timestamp_ns = frame_time;

            if (!pipeline) {
                prepared.prepare(detector);
                prepared.infer(detector);
            }
            auto timing_sample = timings.begin_frame(prepared, pipeline.has_value());
            auto& bgr = frame.bgr;
            auto& detections = prepared.detections;
            ekf::ProcessingRecord recording;
            observation.process(frame, detections, tracker, dt, result,
                                recorder ? &recording.observation : nullptr);
            timing_sample[KeypointRefinement] = result.refinement_ms;
            timing_sample[PoseEstimation] = result.pose_ms;
            const auto& camera = result.camera;
            const auto& observed = result.measurements;

            auto stage_started = Clock::now();
            // 跟踪阶段：先预测或初始化，再关联并联合更新。长期没有有效观测时重置状态。
            if (tracker.initialized() &&
                Seconds(std::chrono::nanoseconds(frame_time - last_update_ns)).count() >
                    config.track_timeout_seconds) {
                tracker = ekf::RobotTracker(config.tracker);
                if (xyz_preview) xyz_preview->reset();
                clear_preview("Waiting for target");
                if (gimbal) stop_gimbal("Stopped: target lost");
            }
            std::size_t associated = 0;
            std::optional<ekf::PlateMatch> seed;
            if (tracker.initialized()) {
                tracker.predict(dt);
            } else {
                seed = tracker.initialize(observed);
                if (seed) {
                    if (recorder) recording.matches.push_back(*seed);
                    associated = 1;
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
                if (xyz_preview) xyz_preview->reset();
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
                                     frame_time,last_update_ns});
                } else {
                    preview_generator.reset();
                    stop_gimbal("Stopped: target / pose unavailable");
                }
            }
            timing_sample[Tracking] = milliseconds(stage_started);

            // 从接收该帧开始计时，直到跟踪更新结束。两个模型视图共享从同一后验状态外推的结果。
            const auto pre_render_finished = Clock::now();
            const double latency = Seconds(pre_render_finished - frame.processing_started).count();
            timing_sample[PreRenderTotal] = milliseconds(frame.processing_started, pre_render_finished);
            // 相机帧时间戳对应图像进入视觉处理流水线的时刻。
            // 端到端延迟使用 Unix 时间比较。内部耗时和显示外推使用单调时钟。
            const auto now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::system_clock::now().time_since_epoch()).count();
            const double capture_to_tracking = now_ns > 0 && frame.timestamp_ns > 0 &&
                frame.timestamp_ns <= static_cast<std::uint64_t>(now_ns)
                ? (static_cast<std::uint64_t>(now_ns) - frame.timestamp_ns) / 1'000'000.0
                : std::numeric_limits<double>::quiet_NaN();
            timing_sample[CaptureToTracking] = capture_to_tracking;
            timing_sample[CaptureToRead] = capture_to_tracking - timing_sample[PreRenderTotal];

            const bool refresh = gui.enabled() && pre_render_finished >= next_refresh;
            // 控制线程独立运行。只有显示和录像需要复制整条规划轨迹。
            if (gimbal && (refresh || recorder)) control = gimbal->report();
            if (recorder) {
                if (gimbal) {
                    recording.aim = std::move(control.aim);
                    recording.reference_ms = control.reference_ms;
                    recording.muzzle_assumed_camera = control.muzzle_assumed_camera;
                    recording.control_source_frame_ns = control.frame_ns;
                    recording.control_observation_ns = control.observation_ns;
                    if (control.frame_ns == frame.timestamp_ns && control.command_ns) {
                        recording.command_timestamp_ns = control.command_ns;
                        recording.command_sent_timestamp_ns = control.sent_ns;
                        if (control.plan) recording.command_angle = control.plan->command_angle;
                    }
                }
                recording.camera=camera;
                recording.measurements=observed;
                recording.tracker=tracker.snapshot();
                recording.plan=control.plan;
                recording.feedback=control.feedback;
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
            if (xyz_preview && tracker.initialized()) {
                std::array<ekf::XYZState, ekf::XYZPreview::steps> reference;
                for (int i = 0; i < ekf::XYZPreview::steps; ++i) {
                    const double seconds = (i+1)*ekf::XYZPreview::dt;
                    reference[i] = {tracker.center(seconds), tracker.velocity(seconds)};
                }
                xyz_preview->record(frame.timestamp_ns, {tracker.center(), tracker.velocity()}, reference);
            }
            if (config.reference_preview) {
                if (!camera || !preview_feedback.record(frame.timestamp_ns, camera->feedback_rotation(),
                                                         camera->origin, camera->pivot_origin, camera->motion)) {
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
            if (refresh) {
                next_refresh = pre_render_finished + refresh_interval;
                stage_started = Clock::now();
                const bool has_prediction = tracker.initialized();
                predicted_outlines.clear();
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
                    ekf::draw_model_views(canvases, result.outlines, predicted_outlines, *camera,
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
                    gui.imshow(config.detection_window, bgr);
                }
                gui.imshow(config.model_window, combined_view);
                if (!config.single_window) {
                    gui.imshow(config.blank_model_window, blank);
                }
                timing_sample[Display] = milliseconds(rendered);
                if (gimbal && recorder && ++preview_frames % 150 == 0)
                    recorder->screenshot("follow-" + std::to_string(frame.timestamp_ns) + ".jpg", combined_view);
                if (config.reference_preview && recorder) {
                    std::ostringstream preview_csv;
                    preview_csv << std::setprecision(12);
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
                    recorder->preview_csv(preview_csv.str());
                    if (++preview_frames % 150 == 0)
                        recorder->screenshot("preview-" + std::to_string(frame.timestamp_ns) + ".jpg", combined_view);
                }
            }
            const auto frame_finished = Clock::now();
            timing_sample[FrameTotal] = milliseconds(frame.processing_started, frame_finished);
            key = gui.waitKey(config.key_poll_ms);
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
                 gui.getWindowProperty(config.model_window,cv::WND_PROP_VISIBLE) != 0);

        if (gimbal) gimbal->stop();
        timings.flush();
        if (recorder) recorder->finish();

        return 0;
    } catch (const std::exception& error) {
        std::cerr << "EKF error: " << error.what() << '\n';
        return 1;
    }
}

int main(int argc, char** argv) {
    bool headless = false;
    std::vector<char*> args{argv[0]};
    for (int i=1;i<argc;++i) {
        if (std::string(argv[i])=="--headless") headless=true;
        else args.push_back(argv[i]);
    }
    GuiDispatch gui(!headless);
    std::atomic<bool> finished{false};
    int result=1;
    std::jthread tracking([&] {
        result=run_tracking(static_cast<int>(args.size()),args.data(),gui);
        finished=true;
    });
    try {
        while (!finished) {
            if (headless) std::this_thread::sleep_for(std::chrono::milliseconds(10));
            else gui.pump(10);
        }
    } catch (const std::exception& error) {
        stop_requested=1;
        tracking.join();
        std::cerr << "GUI error: " << error.what() << '\n';
        return 1;
    }
    tracking.join();
    if (!headless) cv::destroyAllWindows();
    return result;
}
