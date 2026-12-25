// 模块：应用配置。将 YAML 参数转换成各模块的配置结构，并在启动时统一校验。
#include "app_config.hpp"
#include "aim_reference.hpp"
#include "actuator_mpc.hpp"

#include <algorithm>
#include <climits>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>

#include <opencv2/core/persistence.hpp>

namespace ekf {
namespace {

// 解析辅助函数负责检查 YAML 节点类型、数值范围和数组长度。

[[noreturn]] void invalid(const std::string& key) {
    throw std::runtime_error("missing or invalid YAML value: " + key);
}

cv::FileNode mapping(const cv::FileNode& parent, const char* key) {
    const auto field = parent[key];
    if (!field.isMap()) {
        invalid(key);
    }
    return field;
}

double number(const cv::FileNode& field, const char* key,
              double min = -std::numeric_limits<double>::infinity(),
              double max = std::numeric_limits<double>::infinity()) {
    if (!field.isInt() && !field.isReal()) {
        invalid(key);
    }
    const double value = static_cast<double>(field);
    if (!std::isfinite(value) || value < min || value > max) {
        invalid(key);
    }
    return value;
}

double scalar(const cv::FileNode& parent, const char* key,
              double min = -std::numeric_limits<double>::infinity(),
              double max = std::numeric_limits<double>::infinity()) {
    return number(parent[key], key, min, max);
}

int integer(const cv::FileNode& parent, const char* key, int min, int max = INT_MAX) {
    const auto field = parent[key];
    if (!field.isInt()) {
        invalid(key);
    }
    return static_cast<int>(number(field, key, min, max));
}

std::string str(const cv::FileNode& parent, const char* key) {
    const auto field = parent[key];
    const std::string value = field.string();
    if (!field.isString() || value.empty()) {
        invalid(key);
    }
    return value;
}

template<std::size_t N>
std::array<double, N> array(const cv::FileNode& parent, const char* key,
                            double min = -std::numeric_limits<double>::infinity(),
                            double max = std::numeric_limits<double>::infinity()) {
    const auto field = parent[key];
    if (!field.isSeq() || field.size() != N) {
        invalid(key);
    }
    std::array<double, N> result{};
    std::size_t i = 0;
    for (const auto& item : field) {
        result[i++] = number(item, key, min, max);
    }
    return result;
}

template<int N, typename T = double>
cv::Vec<T, N> vec(const cv::FileNode& parent, const char* key,
                  double min = -std::numeric_limits<double>::infinity(),
                  double max = std::numeric_limits<double>::infinity()) {
    const auto values = array<N>(parent, key, min, max);
    cv::Vec<T, N> result;
    for (int i = 0; i < N; ++i) {
        result[i] = static_cast<T>(values[i]);
    }
    return result;
}

cv::Scalar color(const cv::FileNode& parent, const char* key, int max = 255) {
    const auto values = array<3>(parent, key, 0, max);
    return {values[0], values[1], values[2]};
}

std::filesystem::path relative_to(const std::filesystem::path& source, const std::string& value) {
    return (source.parent_path() / value).lexically_normal();
}

std::chrono::milliseconds milliseconds(const cv::FileNode& section, const char* key) {
    return std::chrono::milliseconds(integer(section, key, 1));
}

constexpr auto kPositive = std::numeric_limits<double>::min();
constexpr double kRadians = std::numbers::pi / 180.0;
constexpr double kDetectorPixelScale = 1.0 / 255.0;
constexpr int kDetectorPaddingValue = 114;
constexpr int kKeyPollMs = 1;
constexpr int kExitKeyCode = 27;
constexpr char kCudaDetectionWindow[] = "Armor Pose (CUDA)";
constexpr char kModelWindow[] = "Robot Model (Camera Overlay)";
constexpr char kBlankModelWindow[] = "Robot Model (Blank Background)";
constexpr char kStatusFont[] = "Sans";
constexpr char kNotTrackingText[] = "未跟踪";

// 安装角顺序与串口一致。列向量按 Rz(yaw) Ry(pitch) Rx(roll) 旋转。
cv::Matx33d mount_rotation(const cv::Vec3d& degrees) {
    const auto angles = degrees * kRadians;
    const double cp = std::cos(angles[0]), sp = std::sin(angles[0]);
    const double cy = std::cos(angles[1]), sy = std::sin(angles[1]);
    const double cr = std::cos(angles[2]), sr = std::sin(angles[2]);
    return cv::Matx33d(cy,-sy,0, sy,cy,0, 0,0,1) *
           cv::Matx33d(cp,0,sp, 0,1,0, -sp,0,cp) *
           cv::Matx33d(1,0,0, 0,cr,-sr, 0,sr,cr);
}

}  // namespace

AppConfig load_config(const std::filesystem::path& path) {
    // 按功能分区读取，路径相对 YAML 文件定位。启动时校验参数，便于尽早发现配置错误。
    const cv::FileStorage storage(path.string(), cv::FileStorage::READ);
    if (!storage.isOpened()) {
        throw std::runtime_error("cannot open configuration: " + path.string());
    }

    const auto root = storage.root();
    const auto camera_input = mapping(root, "camera_input");
    const auto detector = mapping(root, "detector");
    const auto light = mapping(root, "light_bar");
    const auto pnp = mapping(root, "pnp");
    const auto camera = mapping(root, "camera");
    const auto tracker = mapping(root, "tracker");
    const auto association = mapping(root, "association");
    const auto display = mapping(root, "display");
    const auto runtime = mapping(root, "runtime");

    AppConfig config{};
    if (!root["gimbal"].empty()) {
        const auto gimbal = mapping(root,"gimbal");
        auto& g = config.gimbal;
        if (!gimbal["enabled"].empty()) g.enabled = integer(gimbal,"enabled",0,1) != 0;
        if (!gimbal["horizon"].empty()) g.mpc.horizon = integer(gimbal,"horizon",1,128);
        if (!gimbal["dt"].empty()) g.mpc.dt = scalar(gimbal,"dt",0.001,0.2);
        if (!gimbal["control_period_seconds"].empty())
            g.control_period_seconds=scalar(gimbal,"control_period_seconds",.001,g.mpc.dt);
        if (!gimbal["max_rate_radps"].empty()) g.max_rate = vec<2>(gimbal,"max_rate_radps",kPositive);
        if (!gimbal["max_acceleration_radps2"].empty()) g.max_acceleration = vec<2>(gimbal,"max_acceleration_radps2",kPositive);
        if (!gimbal["yaw_limits_deg"].empty()) {
            const auto limits = vec<2>(gimbal,"yaw_limits_deg",-180,180);
            g.min_yaw = limits[0]*kRadians;
            g.max_yaw = limits[1]*kRadians;
        }
        if (!gimbal["position_deadband_deg"].empty())
            g.position_deadband = vec<2>(gimbal,"position_deadband_deg",0,1)*kRadians;
        if (!gimbal["pitch_limits_deg"].empty()) {
            const auto limits = vec<2>(gimbal,"pitch_limits_deg",-89,89);
            g.min_pitch = limits[0]*kRadians;
            g.max_pitch = limits[1]*kRadians;
        }
        if (!gimbal["angle_weight"].empty()) g.mpc.position_weight = scalar(gimbal,"angle_weight",kPositive);
        if (!gimbal["rate_weight"].empty()) g.mpc.velocity_weight = scalar(gimbal,"rate_weight",kPositive);
        if (!gimbal["acceleration_weight"].empty()) g.mpc.acceleration_weight = scalar(gimbal,"acceleration_weight",kPositive);
        if (!gimbal["max_iterations"].empty()) g.mpc.max_iterations = integer(gimbal,"max_iterations",1,10000);
        if (!gimbal["tolerance"].empty()) g.mpc.tolerance = scalar(gimbal,"tolerance",kPositive);
        if (!gimbal["min_target_distance_m"].empty()) g.min_target_distance = scalar(gimbal,"min_target_distance_m",kPositive);
        if (!gimbal["feedback_filter_seconds"].empty()) g.feedback_filter_seconds = scalar(gimbal,"feedback_filter_seconds",kPositive);
        if (!gimbal["command_delay_seconds"].empty()) g.command_delay_seconds = scalar(gimbal,"command_delay_seconds",0);
        if (!gimbal["timeout_seconds"].empty()) g.timeout_seconds = scalar(gimbal,"timeout_seconds",kPositive);
        if (!gimbal["servo_time_constant"].empty() && cv::norm(vec<2>(gimbal,"servo_time_constant",0)) != 0)
            invalid("gimbal.servo_time_constant: inverse servo compensation has been removed; delete this field");
        if (g.enabled && !integer(camera,"use_synchronized_pose",0,1))
            invalid("gimbal requires camera.use_synchronized_pose=1");
        if (!gimbal["aim"].empty()) {
            const auto a=mapping(gimbal,"aim");
            if(!a["plate_tracking"].empty())g.aim.plate_tracking=integer(a,"plate_tracking",0,1)!=0;
            if(!a["ballistic"].empty())g.aim.ballistic=integer(a,"ballistic",0,1)!=0;
            if(!a["projectile_speed_mps"].empty())g.aim.projectile_speed=scalar(a,"projectile_speed_mps",kPositive);
            if(!a["gravity_mps2"].empty())g.aim.gravity=scalar(a,"gravity_mps2",0);
            if(!a["max_flight_seconds"].empty())g.aim.max_flight_seconds=scalar(a,"max_flight_seconds",kPositive);
            if(!a["intercept_tolerance_m"].empty())g.aim.intercept_tolerance_m=scalar(a,"intercept_tolerance_m",kPositive);
            if(!a["min_view_cosine"].empty())g.aim.min_view_cosine=scalar(a,"min_view_cosine",0,1);
            if(!a["switch_penalty_m"].empty())g.aim.switch_penalty_m=scalar(a,"switch_penalty_m",0);
        }
        if (!gimbal["actuator"].empty()) {
            const auto a=mapping(gimbal,"actuator");
            if(!a["enabled"].empty())g.actuator.enabled=integer(a,"enabled",0,1)!=0;
            if(!a["angle_gain_per_second"].empty())g.actuator.angle_gain=vec<2>(a,"angle_gain_per_second",kPositive);
            if(!a["rate_time_constant_seconds"].empty())g.actuator.rate_time_constant=vec<2>(a,"rate_time_constant_seconds",kPositive);
            if(!a["input_delay_seconds"].empty())g.actuator.input_delay_seconds=scalar(a,"input_delay_seconds",0);
        }
        const GimbalMpc validate(g);
        const AimReferenceGenerator validate_aim(g.aim);
        if(g.actuator.enabled){const ActuatorMpc validate_actuator(g,g.actuator);}
    }
    config.camera_input.width = integer(camera_input, "width", 1);
    config.camera_input.height = integer(camera_input, "height", 1);
    config.camera_input.poll_interval = milliseconds(camera_input, "poll_interval_ms");
    config.camera_input.serial_device = str(camera_input, "serial_device");
    config.camera_input.serial_baud = integer(camera_input, "serial_baud", 9600, 921600);
    config.camera_input.serial_buffer_capacity =
        integer(camera_input, "serial_buffer_capacity", 1, 65536);
    config.camera_input.serial_send_buffer_capacity =
        integer(camera_input, "serial_send_buffer_capacity", 1, 65536);
    // 旧配置仅保留延迟差。显式配置的相对偏移优先。
    const auto old_delay = [&](const char* key) {
        return camera_input[key].empty() ? 0.0 : scalar(camera_input, key, 0, 1000);
    };
    const double offset_ms = camera_input["imu_to_camera_offset_ms"].empty()
        ? old_delay("camera_delay_ms") - old_delay("imu_delay_ms")
        : scalar(camera_input, "imu_to_camera_offset_ms", -1000, 1000);
    config.camera_input.imu_to_camera_offset = std::chrono::nanoseconds(std::llround(offset_ms * 1e6));
    config.camera_input.serial_max_age = milliseconds(camera_input, "serial_max_age_ms");
    config.detector = {
        {},
        {integer(detector, "input_width", 1), integer(detector, "input_height", 1)},
        kDetectorPixelScale, kDetectorPaddingValue,
        static_cast<float>(scalar(detector, "confidence_threshold", 0, 1)),
        static_cast<float>(scalar(detector, "nms_threshold", 0, 1)), {}};
    const auto backend = detector["backend"].empty() ? "cuda" : str(detector, "backend");
    if (backend == "cuda") {
        config.detector.backend = DetectorBackend::Cuda;
        config.detector.cuda_engine_path = relative_to(path, str(detector, "cuda_engine_path")).string();
    } else if (backend == "openvino") {
        config.detector.backend = DetectorBackend::OpenVino;
        config.detector.model_path = relative_to(path, str(detector, "model_path")).string();
    } else {
        invalid("detector.backend (cuda or openvino)");
    }
    auto& refinement = config.detector.light_bar;
    refinement.hsv_min = color(light, "hsv_min");
    refinement.hsv_max = color(light, "hsv_max");
    refinement.min_contour_points = integer(light, "min_contour_points", 2);
    refinement.min_search_half_width = integer(light, "min_search_half_width", 1);
    refinement.min_length = scalar(light, "min_length_px", kPositive);
    refinement.min_area = scalar(light, "min_area_px", kPositive);
    refinement.contour_length_ratio = vec<2, float>(light, "contour_length_ratio", kPositive);
    refinement.min_vertical_component = scalar(light, "min_vertical_component", 0, 1);
    refinement.min_aspect_variance = scalar(light, "min_aspect_variance", 1);
    refinement.max_center_offset_ratio = vec<2, float>(light, "max_center_offset_ratio", 0, 1);
    refinement.search_ratios = vec<3, float>(light, "search_ratios", kPositive);
    refinement.expanded_search_ratios = vec<3, float>(light, "expanded_search_ratios", kPositive);
    refinement.core_length_ratio = scalar(light, "core_length_ratio", kPositive, 0.5);
    refinement.min_core_occupancy = scalar(light, "min_core_occupancy", 0, 1);
    refinement.min_endpoint_occupancy = scalar(light, "min_endpoint_occupancy", 0, 1);
    refinement.relative_endpoint_occupancy = scalar(light, "relative_endpoint_occupancy", 0, 1);
    refinement.min_endpoint_length_ratio = scalar(light, "min_endpoint_length_ratio", 0, 1);
    refinement.area_ratio = vec<2, float>(light, "area_ratio", kPositive);
    refinement.spacing_ratio = vec<2, float>(light, "spacing_ratio", kPositive);
    refinement.length_ratio = vec<2, float>(light, "length_ratio", kPositive);
    if(!light["geometric_fallback"].empty())refinement.geometric_fallback=integer(light,"geometric_fallback",0,1)!=0;
    if(!light["allow_network_fallback"].empty())refinement.allow_network_fallback=integer(light,"allow_network_fallback",0,1)!=0;
    if(!light["target_color"].empty()){
        auto c=str(light,"target_color");if(c=="blue")refinement.target_color=2;else if(c=="red")refinement.target_color=1;else if(c!="any")invalid("target_color");
    }
    refinement.displacement_limit = vec<2, float>(light, "displacement_limit", 0);
    refinement.pca_band_sigma_squared = scalar(light, "pca_band_sigma_squared", kPositive);

    cv::Matx33d intrinsic;
    cv::Vec<double, 5> distortion;
    if (!camera["intrinsics_file"].empty()) {
        const auto file = relative_to(path, str(camera, "intrinsics_file"));
        const cv::FileStorage calibration(file.string(), cv::FileStorage::READ);
        if (!calibration.isOpened())
            throw std::runtime_error("Cannot open camera calibration: " + file.string());
        if (integer(calibration.root(), "image_width", 1) != config.camera_input.width ||
            integer(calibration.root(), "image_height", 1) != config.camera_input.height)
            throw std::runtime_error("camera_input size differs from calibration: " + file.string());
        cv::Mat k, d;
        calibration["camera_matrix"] >> k;
        calibration["distortion_coefficients"] >> d;
        if (k.size() != cv::Size(3, 3) || k.channels() != 1 || !cv::checkRange(k))
            invalid("camera_matrix");
        if (d.total() != 5 || d.channels() != 1 || !cv::checkRange(d))
            invalid("distortion_coefficients");
        k.convertTo(intrinsic, CV_64F);
        d.reshape(1, 5).convertTo(distortion, CV_64F);
    } else {
        intrinsic = cv::Matx33d(array<9>(camera, "camera_matrix").data());
        distortion = vec<5>(camera, "distortion");
    }
    config.pnp = {
        intrinsic, distortion, scalar(pnp, "width_m", kPositive),
        scalar(pnp, "height_m", kPositive), scalar(pnp, "min_keypoint_confidence", 0, 1),
        scalar(pnp, "max_reprojection_error_px", kPositive),
        scalar(pnp, "min_armor_area_px", kPositive)};
    if(!pnp["yaw_only_enabled"].empty())config.pnp.yaw_only_enabled=integer(pnp,"yaw_only_enabled",0,1)!=0;
    if(!pnp["yaw_support_from_tracker"].empty())config.pnp.yaw_support_from_tracker=integer(pnp,"yaw_support_from_tracker",0,1)!=0;
    if (config.pnp.camera_matrix(0, 0) <= 0 || config.pnp.camera_matrix(1, 1) <= 0 ||
        config.pnp.camera_matrix(2, 2) != 1) {
        invalid("camera_matrix");
    }

    const auto extrinsics = mapping(camera, "extrinsics");
    cv::Matx33d optical_to_gimbal;
    if (!extrinsics["optical_to_gimbal_rotation"].empty()) {
        cv::Mat rotation;
        extrinsics["optical_to_gimbal_rotation"] >> rotation;
        if (rotation.rows != 3 || rotation.cols != 3 || rotation.channels() != 1 || !cv::checkRange(rotation))
            invalid("optical_to_gimbal_rotation");
        rotation.convertTo(rotation, CV_64F);
        optical_to_gimbal = cv::Matx33d(rotation);
    } else {
        optical_to_gimbal = mount_rotation(vec<3>(extrinsics, "rotation_deg", -360, 360)) * kOpticalToForwardLeftUp;
    }
    config.camera = {
        integer(camera, "use_synchronized_pose", 0, 1) != 0,
        optical_to_gimbal,
        vec<3>(extrinsics, "translation_mm") * 0.001,
        scalar(camera, "min_normal_horizontal", kPositive, 1)};

    // 四块装甲板的几何布局共同描述一个机器人；这里额外约束两组各含两块。
    const auto groups = array<4>(tracker, "slot_groups", 0, 1);
    const auto azimuths = array<4>(tracker, "slot_azimuth_deg");
    const auto mount_pitches = array<4>(tracker, "slot_mount_pitch_deg", -90, 90);
    int second_group_count = 0;
    for (std::size_t slot = 0; slot < config.tracker.slots.size(); ++slot) {
        if (groups[slot] != 0 && groups[slot] != 1) {
            invalid("slot_groups");
        }
        const auto group = static_cast<int>(groups[slot]);
        second_group_count += group;
        config.tracker.slots[slot] = {group, wrap_angle(azimuths[slot] * kRadians),
                                     mount_pitches[slot] * kRadians};
    }
    if (second_group_count != 2) {
        invalid("slot_groups");
    }
    config.tracker.initial_slot = integer(tracker, "initial_slot", 0, 3);
    config.tracker.geometry_mean = vec<3>(tracker, "geometry_mean");
    config.tracker.geometry_stddev = vec<3>(tracker, "geometry_stddev", kPositive);
    config.tracker.velocity_stddev = vec<3>(tracker, "velocity_stddev", kPositive);
    config.tracker.acceleration_stddev = vec<3>(tracker, "acceleration_stddev", kPositive);
    config.tracker.yaw_rate_stddev = vec<2>(tracker, "yaw_rate_stddev", kPositive);
    if (!tracker["divergence_yaw_rate_radps"].empty())
        config.tracker.divergence_yaw_rate = scalar(tracker, "divergence_yaw_rate_radps", kPositive);
    config.tracker.translation_jerk_density = vec<3>(tracker, "translation_jerk_density", 0);
    config.tracker.yaw_jerk_density = scalar(tracker, "yaw_jerk_density", 0);
    config.tracker.measurement_stddev = vec<4>(tracker, "measurement_stddev", kPositive);
    const double yaw_stddev = config.tracker.measurement_stddev[3];
    config.tracker.orientation_stddev = tracker["orientation_stddev"].empty()
        ? cv::Vec3d(yaw_stddev, yaw_stddev, yaw_stddev)
        : vec<3>(tracker, "orientation_stddev", kPositive);
    config.tracker.initial_tilt_stddev = tracker["initial_tilt_stddev_deg"].empty()
        ? cv::Vec2d(15, 15) * kRadians
        : vec<2>(tracker, "initial_tilt_stddev_deg", kPositive, 90) * kRadians;
    config.tracker.tilt_noise_density = tracker["tilt_noise_density"].empty()
        ? cv::Vec2d(0.04, 0.04) : vec<2>(tracker, "tilt_noise_density", 0);
    config.tracker.tilt_rate_decay_seconds = tracker["tilt_rate_decay_seconds"].empty()
        ? 0.25 : scalar(tracker, "tilt_rate_decay_seconds", kPositive);
    config.tracker.min_radius = scalar(tracker, "min_radius_m", kPositive);
    config.tracker.max_radius = scalar(tracker, "max_radius_m", config.tracker.min_radius);
    const double r1 = config.tracker.geometry_mean[0];
    const double r2 = r1 + config.tracker.geometry_mean[1];
    if (r1 < config.tracker.min_radius || r2 < config.tracker.min_radius ||
        r1 > config.tracker.max_radius || r2 > config.tracker.max_radius) {
        invalid("geometry_mean");
    }

    // 旧配置只覆盖 3 至 16 维。当前每块板最多贡献 6 维，为旧配置补齐 17 至 24 维阈值。
    constexpr std::size_t legacy_limit_count = 14;
    constexpr std::array extra_limits{33.409, 34.805, 36.191, 37.566,
                                      38.932, 40.289, 41.638, 42.980};
    constexpr std::size_t limit_count = legacy_limit_count + extra_limits.size();
    std::array<double, limit_count> chi_square_limits{};
    if (association["chi_square_limits"].size() == legacy_limit_count) {
        const auto legacy = array<legacy_limit_count>(association, "chi_square_limits", kPositive);
        std::copy(legacy.begin(), legacy.end(), chi_square_limits.begin());
        std::copy(extra_limits.begin(), extra_limits.end(), chi_square_limits.begin() + legacy_limit_count);
    } else {
        chi_square_limits = array<limit_count>(association, "chi_square_limits", kPositive);
    }
    config.association = {
        chi_square_limits,
        scalar(association, "yaw_gate_deg", kPositive, 180) * kRadians,
        scalar(association, "min_view_cosine", -1, 1),
        scalar(association, "unmatched_observation_cost", 0),
        scalar(association, "unmatched_slot_cost", 0),
        scalar(association, "min_single_likelihood_ratio", 1)};

    auto& style = config.style;
    style.observation_color = color(display, "observation_bgr");
    style.prediction_color = color(display, "prediction_bgr");
    style.text_color = color(display, "text_bgr");
    style.background_color = color(display, "background_bgr");
    const auto text_origin = vec<2, int>(display, "text_origin", 0, 8192);
    style.text_origin = {text_origin[0], text_origin[1]};
    style.model_window_size = {integer(display, "width", 1), integer(display, "height", 1)};
    style.fps_font_scale = scalar(display, "fps_font_scale", kPositive);
    style.detection_font_scale = scalar(display, "detection_font_scale", kPositive);
    style.line_width = integer(display, "line_width", 1);
    style.prediction_stroke_extra = integer(display, "prediction_stroke_extra", 0);
    style.point_radius = integer(display, "point_radius", 1);
    style.label_gap = integer(display, "label_gap", 0);
    style.projection_near_depth_m = scalar(display, "projection_near_depth_m", kPositive);
    if (!display["show_gimbal_mpc"].empty()) {
        config.show_gimbal_mpc = integer(display, "show_gimbal_mpc", 0, 1) != 0;
    }
    if (!display["show_xyz_mpc"].empty()) {
        config.show_xyz_mpc = integer(display, "show_xyz_mpc", 0, 1) != 0;
    }
    if (!display["single_window"].empty()) {
        config.single_window = integer(display, "single_window", 0, 1) != 0;
    }
    if (!display["max_refresh_hz"].empty()) {
        config.max_refresh_hz = integer(display, "max_refresh_hz", 0);
    }
    if (config.detector.backend == DetectorBackend::OpenVino) {
        config.detection_window = "Armor Pose (OpenVINO CPU)";
    } else {
        config.detection_window = kCudaDetectionWindow;
    }
    config.model_window = kModelWindow;
    config.blank_model_window = kBlankModelWindow;
    config.status_font = kStatusFont;
    config.not_tracking_text = kNotTrackingText;
    if (config.detection_window == config.model_window) {
        invalid("model_window");
    }
    if (config.blank_model_window == config.detection_window ||
        config.blank_model_window == config.model_window) {
        invalid("blank_model_window");
    }

    if (!runtime["frame_pipeline"].empty()) {
        config.frame_pipeline = integer(runtime, "frame_pipeline", 0, 1) != 0;
    }
    if (!runtime["pipeline_max_fps"].empty()) {
        config.pipeline_max_fps = integer(runtime, "pipeline_max_fps", 0);
    }
    config.frame_timeout = milliseconds(runtime, "frame_timeout_ms");
    config.status_interval = milliseconds(runtime, "status_interval_ms");
    config.fps_interval = milliseconds(runtime, "fps_interval_ms");
    config.track_timeout_seconds = scalar(runtime, "track_timeout_seconds", kPositive);
    config.key_poll_ms = kKeyPollMs;
    config.exit_key_code = kExitKeyCode;
    const auto stage = runtime["stage"].empty() ? std::string("ekf_only") : runtime["stage"].string();
    if(stage!="ekf_only" && stage!="reference_preview" && stage!="mpc_follow") invalid("runtime.stage");
    config.reference_preview = stage == "reference_preview";
    if (config.reference_preview) {
        if (!config.gimbal.aim.ballistic || !config.gimbal.aim.plate_tracking)
            invalid("reference_preview requires gimbal.aim.ballistic and plate_tracking");
        config.show_xyz_mpc = false;
    }
    auto& g = config.gimbal;
    g.enabled = stage == "mpc_follow" && g.enabled;
    if (g.enabled) config.show_xyz_mpc = false;
    return config;
}

}  // namespace ekf
