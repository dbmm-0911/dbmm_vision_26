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
#include "track_pool.hpp"
#include "decision_engine.hpp"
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

int run_tracking(int argc, char** argv, GuiDispatch& gui, const char* video_dir) {
    imca::configure_thread("TRACKING");
    using namespace imca;
    const auto application_started = Clock::now();
    if (argc > 2) {
        std::cerr << "Usage: " << argv[0] << " [config.yaml] [--headless] [--record DIR]\n";
        return 1;
    }
    try {
        const auto config_path = argc == 2 ? argv[1] : IMCA_DEFAULT_CONFIG_PATH;
        const auto config = ekf::load_config(config_path);
        std::optional<ekf::AsyncFrameRecorder> session;
        const auto* path=video_dir ? video_dir : std::getenv("EKF_RECORD_DIR");
        if (path && *path) {
            try {
                session.emplace(path,config_path,video_dir!=nullptr);
                session->metadata(config,IMCA_CAMERA_CONFIG_PATH);
                std::cout << "Vision recording: " << session->directory() << std::endl;
            } catch (const std::exception& e) {
                std::cerr << "Recording disabled for " << path << ": " << e.what() << '\n';
                session.reset();
            }
        }
        ekf::CameraFrameReader reader(config.camera_input, config.gimbal.enabled);
        std::cout << "Gimbal serial: " << config.camera_input.serial_device << " @ " << config.camera_input.serial_baud
                  << (config.gimbal.enabled ? " (feedback + MPC angles)" : " (feedback only)") << '\n';
        std::signal(SIGINT,stop_signal);
        std::signal(SIGTERM,stop_signal);
        ekf::ArmorPoseDetector detector(config.detector);
        std::cout << "Detector backend: " << detector.backend_name()
                  << " (OpenCV thread limit: " << cv::getNumThreads() << ")\n";
        std::cout << "Armor classifier: "
                  << (config.classifier.enabled ? config.classifier.model_path
                      : (config.fallback_target_class != ekf::ArmorClass::Unknown
                          ? std::string("disabled (fallback class=") +
                            ekf::armor_class_name(config.fallback_target_class) + ")"
                          : std::string("disabled")))
                  << '\n';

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
        ekf::TrackPool track_pool(config.tracker, config.outpost_tracker,
                                  config.association, config.track_pool,
                                  config.outpost_association);
        ekf::DecisionEngine decision_engine(config.decision);
        const ekf::RobotTracker idle_tracker(config.tracker);
        std::optional<ekf::ControlScheduler> gimbal;
        ekf::ControlScheduler::Observe observe;
        if (session) observe=[&session](const ekf::ControlReport& r) { session->control(r); };
        if (config.gimbal.enabled) gimbal.emplace(config.gimbal,
            [&reader](std::uint64_t ns,cv::Vec2d angle,double distance) {
                reader.command_gimbal(ns,angle,distance);
            }, [&reader] { return reader.latest_feedback(); },std::move(observe));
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

        std::optional<ekf::XYZPreview> xyz_preview;
        if (!gimbal && config.show_xyz_mpc) xyz_preview.emplace();
        ekf::GimbalFeedback preview_feedback(config.gimbal);
        ekf::AimReferenceGenerator preview_generator_default(config.gimbal.aim);
        ekf::AimReferenceGenerator preview_generator_outpost(
            config.gimbal.outpost_aim.value_or(config.gimbal.aim));
        auto preview_generator_for = [&](ekf::ArmorClass cls) -> ekf::AimReferenceGenerator& {
            return cls == ekf::ArmorClass::Outpost ? preview_generator_outpost : preview_generator_default;
        };
        auto reset_preview_generators = [&] {
            preview_generator_default.reset();
            preview_generator_outpost.reset();
        };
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
            reset_preview_generators();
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
        // 可选逐帧诊断，仅写文本，不复制图像。按序号与 EKF_RECORD_DIR 对齐。
        std::ofstream tracking_trace;
        if (const char* path = std::getenv("IMCA_TRACK_TRACE"); path && *path) {
            tracking_trace.open(path, std::ios::app);
            if (!tracking_trace) std::cerr << "Cannot open IMCA_TRACK_TRACE: " << path << '\n';
        }
        std::ofstream age_trace;
        if (!gimbal) if (const char* path = std::getenv("IMCA_FRAME_AGE_TRACE")) age_trace.open(path);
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
            // 图像、姿态和 EKF 使用同一单调时钟，避免系统校时改变帧间隔。
            const auto frame_time = static_cast<std::uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(frame.captured_at.time_since_epoch()).count());
            auto* recorder=session && session->active() ? &*session : nullptr;
            const auto frame_age = Seconds(Clock::now() - frame.captured_at).count();
            if (age_trace) age_trace << std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now().time_since_epoch()).count() << "," << frame_age * 1000 << "\n";
            if (tracking_trace.is_open()) {
                tracking_trace << "seq=" << frame.sequence << " capture_ns=" << frame_time
                    << " age_ms=" << frame_age * 1000
                    << " query_ns=" << static_cast<std::int64_t>(frame_time) - config.camera_input.imu_to_camera_offset.count()
                    << " imu_ns=" << frame.latest_imu_mapped_ns << " received_ns=" << frame.latest_imu_received_ns
                    << " imu_history_count=" << frame.imu_history_count
                    << " imu_oldest_mapped_ns=" << frame.imu_oldest_mapped_ns
                    << " imu_oldest_age_ns=" << frame.imu_oldest_age_ns
                    << " imu_history_span_ns=" << frame.imu_history_span_ns
                    << " before_ns=" << (frame.motion ? frame.motion->synchronized_ns : 0)
                    << " after_ns=" << (frame.motion ? frame.motion->interpolation_end_ns : 0)
                    << " resets=" << frame.clock_reset_count << " regressions=" << frame.timestamp_regression_count;
            }
            if (gimbal && frame_age > config.gimbal.timeout_seconds) {
                if (recorder) recorder->skip(frame,"age");
                if (tracking_trace.is_open()) tracking_trace << " skip=age\n";
                key = gui.waitKey(config.key_poll_ms);
                continue;
            }
            // 用取图时间戳计算滤波步长。序号或时间戳未递增的帧不参与处理。
            if (previous_sequence && (*previous_sequence >= frame.sequence ||
                                      previous_timestamp_ns >= frame_time)) {
                if (recorder) recorder->skip(frame,"non_increasing");
                if (tracking_trace.is_open()) tracking_trace << " skip=non_increasing\n";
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
            const auto prior_entries = track_pool.prior_entries();
            const ekf::RobotTracker* yaw_support = nullptr;
            if (const auto active_id = decision_engine.active_track_id()) {
                if (const auto* active = track_pool.find_tracker(*active_id); active && active->initialized()) {
                    yaw_support = &active->active_tracker();
                }
            }
            observation.process(frame, detections, prior_entries, yaw_support, dt, result,
                                recorder ? &recording.observation : nullptr);
            timing_sample[KeypointRefinement] = result.refinement_ms;
            timing_sample[Classification] = result.classification_ms;
            timing_sample[PoseEstimation] = result.pose_ms;
            const auto& camera = result.camera;
            const auto& observed = result.measurements;

            auto stage_started = Clock::now();
            // 多目标跟踪池 + 统一决策状态机：互斥归属、抗干扰仲裁、锁相与短遮挡门控。
            const auto pool_step = track_pool.step(
                observed, camera ? std::optional<cv::Vec3d>(camera->origin) : std::nullopt,
                dt, frame_time, frame.timestamp_ns, decision_engine.active_track_id());
            for (const char* reason : pool_step.divergence_reasons) {
                std::cerr << "EKF reset at frame " << frame.sequence << " (" << reason << ")\n";
            }
            const std::optional<ekf::DecisionCameraView> camera_view = camera
                ? std::optional<ekf::DecisionCameraView>{{camera->origin, camera->rotation * cv::Vec3d(0, 0, 1)}}
                : std::nullopt;
            const auto decision = decision_engine.decide(track_pool, pool_step, camera_view, dt);

            const std::size_t associated = decision.active_matches;
            const bool seeded = decision.active_initialized_this_frame;
            const char* divergence = pool_step.divergence_reasons.empty()
                ? nullptr : pool_step.divergence_reasons.front();
            if (recorder && associated) recording.matches = decision.matches;
            if (decision.last_update_ns) {
                last_update_ns = decision.last_update_ns;
                last_update_utc = decision.last_update_utc;
            }
            if (decision.reset_controller) {
                if (xyz_preview) xyz_preview->reset();
                clear_preview(decision.reason.c_str());
                if (gimbal) stop_gimbal(decision.reason);
                next_refresh = Clock::time_point{};
            }
            const ekf::RobotTracker& tracker = decision.display_tracker
                ? *decision.display_tracker : idle_tracker;
            if (gimbal) {
                if (camera && decision.engage_gimbal && decision.control_tracker) {
                    const auto& control_target = *decision.control_tracker;
                    auto& active_preview = preview_generator_for(decision.target_class);
                    if (decision.active_matched_this_frame && tracker.initialized()) {
                        active_preview.observe_center(tracker, frame_time);
                    }
                    const bool fixed = tracker.initialized() &&
                                       active_preview.stationary_spin(tracker, frame_time);
                    gimbal->publish({fixed ? control_target.stationary_center_forecast() : control_target,
                                     frame.timestamp_ns, decision.last_update_utc, frame.sequence, *camera,
                                     frame_time, decision.last_update_ns, decision.target_class});
                } else {
                    reset_preview_generators();
                    stop_gimbal(decision.reason.empty()
                        ? "Stopped: target / pose unavailable" : decision.reason);
                }
            }
            timing_sample[Tracking] = milliseconds(stage_started);

            // 从接收该帧开始计时，直到跟踪更新结束。两个模型视图共享从同一后验状态外推的结果。
            const auto pre_render_finished = Clock::now();
            const double latency = Seconds(pre_render_finished - frame.processing_started).count();
            timing_sample[PreRenderTotal] = milliseconds(frame.processing_started, pre_render_finished);
            const double capture_to_tracking = milliseconds(frame.captured_at, pre_render_finished);
            timing_sample[CaptureToTracking] = capture_to_tracking;
            timing_sample[CaptureToRead] = capture_to_tracking - timing_sample[PreRenderTotal];

            if (tracking_trace.is_open()) {
                tracking_trace << " dt_s=" << dt << " capture_to_tracking_ms=" << capture_to_tracking
                    << " inference_ms=" << timing_sample[Inference] << " pose_ms=" << result.pose_ms
                    << " camera=" << camera.has_value() << " detections=" << detections.size()
                    << " measurements=" << observed.size() << " assigned=" << pool_step.assigned
                    << " associated=" << pool_step.total_associated << " spawned=" << pool_step.spawned
                    << " recovered=" << pool_step.recovered << " expired=" << pool_step.expired
                    << " merged=" << pool_step.merged << " decision=" << ekf::decision_state_name(decision.state)
                    << " primary=" << decision.active_track_id.value_or(0) << " reason=" << std::quoted(decision.reason);
                for (const auto& det : detections)
                    tracking_trace << " det=" << ekf::armor_class_name(det.armor_class) << ',' << det.class_confidence;
                for (const auto& m : observed)
                    tracking_trace << " obs=" << ekf::armor_class_name(m.armor_class) << ',' << m.center
                                   << ',' << m.yaw.value_or(std::numeric_limits<double>::quiet_NaN());
                for (const auto& t : pool_step.tracks) {
                    tracking_trace << " track=" << t.id << ',' << ekf::track_lifecycle_name(t.lifecycle)
                        << " hits=" << t.hit_frames << " coast_s=" << t.coast_s
                        << " phase=" << t.active_hypotheses << " mean_nis=" << t.mean_nis << " center=" << t.center;
                    for (const auto& m : t.matches) tracking_trace << " match=" << m.observation << '/' << m.slot;
                }
                tracking_trace << '\n';
            }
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
                    recording.control_status=control.status;
                    recording.control_sequence=control.source_sequence;
                    recording.control_tick_ns=control.tick_steady_ns;
                    recording.feedback_valid=control.feedback_valid;
                    if (control.motion) recording.feedback_ns=control.motion->synchronized_ns;
                    if (control.source_sequence==frame.sequence && control.frame_ns==frame.timestamp_ns && control.command_ns) {
                        recording.command_timestamp_ns = control.command_ns;
                        recording.command_sent_timestamp_ns = control.sent_ns;
                        if (control.plan) recording.command_angle = control.plan->command_angle;
                    }
                }
                recording.pool=pool_step;
                for (const auto& t:pool_step.tracks) {
                    if (const auto* target=track_pool.find_tracker(t.id)) {
                        if (auto state=target->active_tracker().snapshot())
                            recording.phases[t.id]={state->height_group,state->state[9],state->state[10]};
                    }
                }
                recording.active_track_id=decision.active_track_id;
                recording.decision=ekf::decision_state_name(decision.state);
                recording.reason=decision.reason;
                recording.aim_mode=ekf::aim_mode_name(decision.aim_mode);
                recording.engage=decision.engage_gimbal;
                recording.reset=decision.reset_controller;
                recording.dt_s=dt;
                recording.imu_query_ns=static_cast<std::int64_t>(frame_time)-config.camera_input.imu_to_camera_offset.count();
                recording.capture_to_tracking_ms=capture_to_tracking;
                recording.inference_ms=timing_sample[Inference];
                recording.classification_ms=result.classification_ms;
                recording.pose_ms=result.pose_ms;
                recording.camera=camera;
                recording.measurements=observed;
                recording.tracker=tracker.snapshot();
                recording.plan=control.plan;
                recording.feedback=control.feedback;
                recording.processing_finished_timestamp_ns=unix_now_ns();
                recording.tracking_status=divergence ? std::string("reset_")+divergence :
                    !tracker.initialized() ? "uninitialized" :
                    (seeded ? "initialized" : (associated ? "updated" : "predicted"));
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
                xyz_preview->record(frame_time, {tracker.center(), tracker.velocity()}, reference);
            }
            if (config.reference_preview) {
                if (!camera || !preview_feedback.record(frame_time, camera->feedback_rotation(),
                                                         camera->origin, camera->pivot_origin, camera->motion)) {
                    clear_preview("Pose unavailable");
                } else if (!tracker.initialized() ||
                           (frame_time-last_update_ns)*1e-9 > config.gimbal.timeout_seconds) {
                    preview = {};
                    reset_preview_generators();
                    preview_status = "Waiting for fresh target";
                } else if (associated) {
                    preview_generator_for(decision.target_class).observe_center(tracker, frame_time);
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
                const std::string target_tag = has_prediction && decision.target_class != ekf::ArmorClass::Unknown
                    ? (decision.phase_locked
                        ? cv::format("  [%s %s T%zu/%zu]",
                                     ekf::decision_state_name(decision.state),
                                     ekf::armor_class_name(decision.target_class),
                                     static_cast<std::size_t>(decision.active_track_id.value_or(0)),
                                     pool_step.tracks.size())
                        : cv::format("  [%s %s phase:%zu T%zu/%zu]",
                                     ekf::decision_state_name(decision.state),
                                     ekf::armor_class_name(decision.target_class),
                                     decision.active_hypotheses,
                                     static_cast<std::size_t>(decision.active_track_id.value_or(0)),
                                     pool_step.tracks.size()))
                    : cv::format("  [%s Tracks:%zu]",
                                 ekf::decision_state_name(decision.state),
                                 pool_step.tracks.size());
                const auto model_status = common_status + detail + target_tag + (camera ? "" : "  Pose unavailable");
                ekf::draw_status(overlay, model_status, config.style, suffix);
                if (!config.gimbal.enabled && frame.gimbal_pose) {
                    const auto& [w, x, y, z] = frame.gimbal_pose->orientation_wxyz;
                    const double pitch = std::asin(std::clamp(2 * (w*y - z*x), -1.0, 1.0));
                    const double yaw = std::atan2(2 * (w*z + x*y), 1 - 2 * (y*y + z*z));
                    cv::putText(overlay, cv::format("IMU  Pitch %+.2f deg   Yaw %+.2f deg",
                                                   pitch * 180 / CV_PI, yaw * 180 / CV_PI),
                                {16, overlay.rows - 20}, cv::FONT_HERSHEY_SIMPLEX, 0.7,
                                {255, 255, 255}, 2, cv::LINE_AA);
                }
                if (!config.single_window) {
                    ekf::draw_armor_detections(bgr, detections, config.style);
                    ekf::draw_status(bgr, common_status, config.style);
                    ekf::draw_status(blank, model_status, config.style, suffix);
                }

                if (config.reference_preview && preview_feedback.ready() && has_prediction &&
                    (frame_time-last_update_ns)*1e-9 <= config.gimbal.timeout_seconds) {
                    auto muzzle = preview_feedback.observer();
                    muzzle.position = camera->muzzle_origin.value_or(camera->origin);
                    const auto started = Clock::now();
                    preview = preview_generator_for(decision.target_class).preview(
                        tracker, frame_time, muzzle, preview_feedback.state().angle[0]);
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
                            preview_csv << (frame.timestamp_ns + (point->launch_ns - frame_time)) << ',' << point->slot << ','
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
        if (session) {
            try { session->finish(); }
            catch (const std::exception& e) { std::cerr << "Incomplete recording: " << e.what() << '\n'; }
        }

        return 0;
    } catch (const std::exception& error) {
        std::cerr << "EKF error: " << error.what() << '\n';
        return 1;
    }
}

int main(int argc, char** argv) {
    bool headless = false;
    const char* video_dir=nullptr;
    std::vector<char*> args{argv[0]};
    for (int i=1;i<argc;++i) {
        if (std::string(argv[i])=="--headless") headless=true;
        else if (std::string(argv[i])=="--record") {
            if (video_dir || ++i==argc || !*argv[i] || std::string_view(argv[i]).starts_with("--")) {
                std::cerr << "Expected one --record DIR\n";
                return 1;
            }
            video_dir=argv[i];
        } else args.push_back(argv[i]);
    }
    GuiDispatch gui(!headless);
    std::atomic<bool> finished{false};
    int result=1;
    std::jthread tracking([&] {
        result=run_tracking(static_cast<int>(args.size()),args.data(),gui,video_dir);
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
