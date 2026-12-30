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

std::vector<double> number_list(const cv::FileNode& parent, const char* key,
                                std::size_t min_size, std::size_t max_size,
                                double min = -std::numeric_limits<double>::infinity(),
                                double max = std::numeric_limits<double>::infinity()) {
    const auto field = parent[key];
    if (!field.isSeq() || field.size() < min_size || field.size() > max_size) {
        invalid(key);
    }
    std::vector<double> result;
    result.reserve(field.size());
    for (const auto& item : field) {
        result.push_back(number(item, key, min, max));
    }
    return result;
}

std::vector<std::string> string_list(const cv::FileNode& parent, const char* key) {
    const auto field = parent[key];
    if (!field.isSeq()) {
        invalid(key);
    }
    std::vector<std::string> result;
    result.reserve(field.size());
    for (const auto& item : field) {
        const std::string value = item.string();
        if (!item.isString() || value.empty()) {
            invalid(key);
        }
        result.push_back(value);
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
        const auto parse_aim = [&](const cv::FileNode& a, const AimConfig& base) {
            AimConfig out = base;
            if(!a["plate_tracking"].empty())out.plate_tracking=integer(a,"plate_tracking",0,1)!=0;
            if(!a["ballistic"].empty())out.ballistic=integer(a,"ballistic",0,1)!=0;
            if(!a["projectile_speed_mps"].empty())out.projectile_speed=scalar(a,"projectile_speed_mps",kPositive);
            if(!a["gravity_mps2"].empty())out.gravity=scalar(a,"gravity_mps2",0);
            if(!a["max_flight_seconds"].empty())out.max_flight_seconds=scalar(a,"max_flight_seconds",kPositive);
            if(!a["intercept_tolerance_m"].empty())out.intercept_tolerance_m=scalar(a,"intercept_tolerance_m",kPositive);
            if(!a["min_view_cosine"].empty())out.min_view_cosine=scalar(a,"min_view_cosine",0,1);
            if(!a["switch_penalty_m"].empty())out.switch_penalty_m=scalar(a,"switch_penalty_m",0);
            return out;
        };
        if (!gimbal["aim"].empty()) {
            g.aim = parse_aim(mapping(gimbal, "aim"), g.aim);
        }
        if (!gimbal["aim_outpost"].empty()) {
            g.outpost_aim = parse_aim(mapping(gimbal, "aim_outpost"), g.aim);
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
        if (g.outpost_aim) {
            const AimReferenceGenerator validate_outpost_aim(*g.outpost_aim);
        }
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
    const auto backend = detector["backend"].empty() ? "tradition" : str(detector, "backend");
    if (backend == "tradition") {
        config.detector.backend = DetectorBackend::Tradition;
        if (!detector["tradition_min_length_px"].empty())
            config.detector.tradition_min_length_px = static_cast<float>(scalar(detector, "tradition_min_length_px", 4.0, 200.0));
        if (!detector["tradition_min_value"].empty())
            config.detector.tradition_min_value = integer(detector, "tradition_min_value", 20, 255);
        if (!detector["tradition_side_min_value"].empty())
            config.detector.tradition_side_min_value = integer(detector, "tradition_side_min_value", 20, 255);
    } else if (backend == "cuda") {
        config.detector.backend = DetectorBackend::Cuda;
        config.detector.cuda_engine_path = relative_to(path, str(detector, "cuda_engine_path")).string();
    } else if (backend == "openvino") {
        config.detector.backend = DetectorBackend::OpenVino;
        config.detector.model_path = relative_to(path, str(detector, "model_path")).string();
    } else {
        invalid("detector.backend (tradition, cuda or openvino)");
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

    if (!root["classifier"].empty()) {
        const auto cls = mapping(root, "classifier");
        auto& c = config.classifier;
        if (!cls["enabled"].empty()) c.enabled = integer(cls, "enabled", 0, 1) != 0;
        if (c.enabled) {
            c.model_path = relative_to(path, str(cls, "model_path")).string();
        } else if (!cls["model_path"].empty()) {
            c.model_path = relative_to(path, str(cls, "model_path")).string();
        }
        if (!cls["input_width"].empty()) c.input_size.width = integer(cls, "input_width", 1);
        if (!cls["input_height"].empty()) c.input_size.height = integer(cls, "input_height", 1);
        if (!cls["grayscale"].empty()) c.grayscale = integer(cls, "grayscale", 0, 1) != 0;
        if (!cls["swap_rb"].empty()) c.swap_rb = integer(cls, "swap_rb", 0, 1) != 0;
        if (!cls["binarize"].empty()) c.binarize = integer(cls, "binarize", 0, 1) != 0;
        if (!cls["roi_gamma"].empty()) c.roi_gamma = scalar(cls, "roi_gamma", kPositive);
        if (!cls["pixel_scale"].empty()) c.pixel_scale = scalar(cls, "pixel_scale", kPositive);
        if (!cls["mean"].empty()) c.mean = scalar(cls, "mean");
        if (!cls["std_dev"].empty()) c.std_dev = scalar(cls, "std_dev", kPositive);
        if (!cls["has_objectness"].empty()) c.has_objectness = integer(cls, "has_objectness", 0, 1) != 0;
        if (!cls["objectness_threshold"].empty())
            c.objectness_threshold = static_cast<float>(scalar(cls, "objectness_threshold", 0.0, 1.0));
        if (!cls["apply_softmax"].empty()) c.apply_softmax = integer(cls, "apply_softmax", 0, 1) != 0;
        if (!cls["light_bar_height_ratio"].empty())
            c.light_bar_height_ratio = static_cast<float>(scalar(cls, "light_bar_height_ratio", 1.0, 5.0));
        if (!cls["horizontal_crop_ratio"].empty())
            c.horizontal_crop_ratio = static_cast<float>(scalar(cls, "horizontal_crop_ratio", 0.0, 0.44));
        if (!cls["warp_width"].empty()) c.warp_size.width = integer(cls, "warp_width", 2);
        if (!cls["warp_height"].empty()) c.warp_size.height = integer(cls, "warp_height", 2);
        if (!cls["confidence_threshold"].empty())
            c.confidence_threshold = static_cast<float>(scalar(cls, "confidence_threshold", 0.0, 1.0));
        if (!cls["labels"].empty()) c.labels = string_list(cls, "labels");
        if (!cls["ignore_classes"].empty()) c.ignore_classes = string_list(cls, "ignore_classes");
        if (!cls["fallback_target_class"].empty()) {
            const auto name = str(cls, "fallback_target_class");
            const auto parsed = parse_armor_class(name);
            if (name != "unknown" && parsed == ArmorClass::Unknown) {
                invalid("classifier.fallback_target_class");
            }
            if (!is_valid_target_class(parsed)) {
                invalid("classifier.fallback_target_class");
            }
            config.fallback_target_class = parsed;
        }
    }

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
    if(!pnp["outpost_yaw_only_enabled"].empty())config.pnp.outpost_yaw_only_enabled=integer(pnp,"outpost_yaw_only_enabled",0,1)!=0;
    if(!pnp["yaw_support_from_tracker"].empty())config.pnp.yaw_support_from_tracker=integer(pnp,"yaw_support_from_tracker",0,1)!=0;
    if(!pnp["vehicle_pitch_prior_enabled"].empty())
        config.pnp.vehicle_pitch_prior_enabled=integer(pnp,"vehicle_pitch_prior_enabled",0,1)!=0;
    if(!pnp["vehicle_pitch_prior_sigma_rad"].empty())
        config.pnp.vehicle_pitch_prior_sigma_rad=scalar(pnp,"vehicle_pitch_prior_sigma_rad",kPositive,CV_PI);
    if(!pnp["outpost_pitch_prior_sigma_rad"].empty())
        config.pnp.outpost_pitch_prior_sigma_rad=scalar(pnp,"outpost_pitch_prior_sigma_rad",kPositive,CV_PI);
    if(!pnp["position_noise_floor_m"].empty())
        config.pnp.position_noise_floor_m=scalar(pnp,"position_noise_floor_m",0.0,0.5);
    if(!pnp["rotation_noise_floor_rad"].empty())
        config.pnp.rotation_noise_floor_rad=scalar(pnp,"rotation_noise_floor_rad",0.0,1.0);
    if(!pnp["outpost_position_noise_floor_m"].empty())
        config.pnp.outpost_position_noise_floor_m=scalar(pnp,"outpost_position_noise_floor_m",0.0,0.5);
    if(!pnp["outpost_rotation_noise_floor_rad"].empty())
        config.pnp.outpost_rotation_noise_floor_rad=scalar(pnp,"outpost_rotation_noise_floor_rad",0.0,1.0);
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

    // 解析跟踪器构型（支持 1–4 块装甲板、可选固定高度偏移，兼容四板车与三板错高前哨站）。
    const auto parse_tracker = [&](const cv::FileNode& node, const TrackerConfig* base) {
        TrackerConfig t = base ? *base : TrackerConfig{};
        if (!base || !node["slot_groups"].empty() || !node["slot_azimuth_deg"].empty() ||
            !node["slot_mount_pitch_deg"].empty() || !node["slot_height_offset_m"].empty()) {
            const auto groups = number_list(node, "slot_groups", 1, kMaxSlots, 0, 1);
            const std::size_t slot_count = groups.size();
            const auto azimuths = number_list(node, "slot_azimuth_deg", slot_count, slot_count);
            const auto mount_pitches = number_list(node, "slot_mount_pitch_deg", slot_count, slot_count, -90, 90);
            const std::vector<double> heights = node["slot_height_offset_m"].empty()
                ? std::vector<double>(slot_count, 0.0)
                : number_list(node, "slot_height_offset_m", slot_count, slot_count, -2.0, 2.0);
            t.slots.resize(slot_count);
            for (std::size_t slot = 0; slot < slot_count; ++slot) {
                if (groups[slot] != 0 && groups[slot] != 1) {
                    invalid("slot_groups");
                }
                t.slots[slot] = {static_cast<int>(groups[slot]),
                                 wrap_angle(azimuths[slot] * kRadians),
                                 mount_pitches[slot] * kRadians,
                                 heights[slot]};
            }
            t.initial_slot = 0;
        }
        if (!base || !node["initial_slot"].empty())
            t.initial_slot = integer(node, "initial_slot", 0, static_cast<int>(t.slots.size()) - 1);
        if (!base || !node["geometry_mean"].empty()) t.geometry_mean = vec<3>(node, "geometry_mean");
        if (!base || !node["geometry_stddev"].empty()) t.geometry_stddev = vec<3>(node, "geometry_stddev", kPositive);
        if (!base || !node["velocity_stddev"].empty()) t.velocity_stddev = vec<3>(node, "velocity_stddev", kPositive);
        if (!base || !node["acceleration_stddev"].empty()) t.acceleration_stddev = vec<3>(node, "acceleration_stddev", kPositive);
        if (!base || !node["yaw_rate_stddev"].empty()) t.yaw_rate_stddev = vec<2>(node, "yaw_rate_stddev", kPositive);
        if (!node["divergence_yaw_rate_radps"].empty())
            t.divergence_yaw_rate = scalar(node, "divergence_yaw_rate_radps", kPositive);
        if (!base || !node["translation_jerk_density"].empty())
            t.translation_jerk_density = vec<3>(node, "translation_jerk_density", 0);
        if (!base || !node["yaw_jerk_density"].empty()) t.yaw_jerk_density = scalar(node, "yaw_jerk_density", 0);
        if (!base || !node["measurement_stddev"].empty()) t.measurement_stddev = vec<4>(node, "measurement_stddev", kPositive);
        const double yaw_stddev = t.measurement_stddev[3];
        if (!node["orientation_stddev"].empty()) {
            t.orientation_stddev = vec<3>(node, "orientation_stddev", kPositive);
        } else if (!base) {
            t.orientation_stddev = cv::Vec3d(yaw_stddev, yaw_stddev, yaw_stddev);
        }
        if (!node["initial_tilt_stddev_deg"].empty()) {
            t.initial_tilt_stddev = vec<2>(node, "initial_tilt_stddev_deg", kPositive, 90) * kRadians;
        } else if (!base) {
            t.initial_tilt_stddev = cv::Vec2d(15, 15) * kRadians;
        }
        if (!node["tilt_noise_density"].empty()) {
            t.tilt_noise_density = vec<2>(node, "tilt_noise_density", 0);
        } else if (!base) {
            t.tilt_noise_density = cv::Vec2d(0.04, 0.04);
        }
        if (!node["tilt_rate_decay_seconds"].empty()) {
            t.tilt_rate_decay_seconds = scalar(node, "tilt_rate_decay_seconds", kPositive);
        } else if (!base) {
            t.tilt_rate_decay_seconds = 0.25;
        }
        if (!base || !node["min_radius_m"].empty()) t.min_radius = scalar(node, "min_radius_m", kPositive);
        if (!base || !node["max_radius_m"].empty()) t.max_radius = scalar(node, "max_radius_m", t.min_radius);
        const double r1 = t.geometry_mean[0];
        const double r2 = r1 + t.geometry_mean[1];
        if (r1 < t.min_radius || r2 < t.min_radius || r1 > t.max_radius || r2 > t.max_radius) {
            invalid("geometry_mean");
        }
        return t;
    };

    config.tracker = parse_tracker(tracker, nullptr);
    if (!root["tracker_outpost"].empty()) {
        config.outpost_tracker = parse_tracker(mapping(root, "tracker_outpost"), &config.tracker);
    }

    // 旧配置只覆盖 3 至 16 维。当前每块板最多贡献 6 维，为旧配置补齐 17 至 24 维阈值。
    const auto parse_association = [&](const cv::FileNode& node, const AssociationConfig* base) {
        AssociationConfig out = base ? *base : AssociationConfig{};
        constexpr std::size_t legacy_limit_count = 14;
        constexpr std::array extra_limits{33.409, 34.805, 36.191, 37.566,
                                          38.932, 40.289, 41.638, 42.980};
        constexpr std::size_t limit_count = legacy_limit_count + extra_limits.size();
        if (!base || !node["chi_square_limits"].empty()) {
            std::array<double, limit_count> chi_square_limits{};
            if (node["chi_square_limits"].size() == legacy_limit_count) {
                const auto legacy = array<legacy_limit_count>(node, "chi_square_limits", kPositive);
                std::copy(legacy.begin(), legacy.end(), chi_square_limits.begin());
                std::copy(extra_limits.begin(), extra_limits.end(), chi_square_limits.begin() + legacy_limit_count);
            } else {
                chi_square_limits = array<limit_count>(node, "chi_square_limits", kPositive);
            }
            out.chi_square_limits = chi_square_limits;
        }
        if (!base || !node["yaw_gate_deg"].empty())
            out.yaw_gate = scalar(node, "yaw_gate_deg", kPositive, 180) * kRadians;
        if (!base || !node["min_view_cosine"].empty())
            out.min_view_cosine = scalar(node, "min_view_cosine", -1, 1);
        if (!base || !node["unmatched_observation_cost"].empty())
            out.unmatched_observation_cost = scalar(node, "unmatched_observation_cost", 0);
        if (!base || !node["unmatched_slot_cost"].empty())
            out.unmatched_slot_cost = scalar(node, "unmatched_slot_cost", 0);
        if (!base || !node["min_single_likelihood_ratio"].empty())
            out.min_single_likelihood_ratio = scalar(node, "min_single_likelihood_ratio", 1);
        return out;
    };
    config.association = parse_association(association, nullptr);
    if (!root["association_outpost"].empty()) {
        config.outpost_association = parse_association(mapping(root, "association_outpost"), &config.association);
    }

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
    } else if (config.detector.backend == DetectorBackend::Tradition) {
        config.detection_window = "Armor Pose (Tradition)";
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

    if (!root["track_pool"].empty()) {
        const auto tp = mapping(root, "track_pool");
        auto& p = config.track_pool;
        if (!tp["max_tracks"].empty()) p.max_tracks = static_cast<std::size_t>(integer(tp, "max_tracks", 1, 16));
        if (!tp["confirm_hits"].empty()) p.confirm_hits = static_cast<std::size_t>(integer(tp, "confirm_hits", 1, 20));
        if (!tp["tentative_timeout_s"].empty()) p.tentative_timeout_s = scalar(tp, "tentative_timeout_s", kPositive, 5.0);
        if (!tp["coast_timeout_s"].empty()) p.coast_timeout_s = scalar(tp, "coast_timeout_s", kPositive, 5.0);
        if (!tp["outpost_coast_timeout_s"].empty()) p.outpost_coast_timeout_s = scalar(tp, "outpost_coast_timeout_s", kPositive, 5.0);
        if (!tp["max_match_position_error_m"].empty())
            p.max_match_position_error_m = scalar(tp, "max_match_position_error_m", kPositive, 5.0);
        if (!tp["spawn_cluster_distance_m"].empty())
            p.spawn_cluster_distance_m = scalar(tp, "spawn_cluster_distance_m", kPositive, 5.0);
        if (!tp["same_plate_spawn_suppress_distance_m"].empty())
            p.same_plate_spawn_suppress_distance_m = scalar(tp, "same_plate_spawn_suppress_distance_m", 0.0, 2.0);
        if (!tp["duplicate_merge_distance_m"].empty())
            p.duplicate_merge_distance_m = scalar(tp, "duplicate_merge_distance_m", 0.0, 2.0);
        if (!tp["duplicate_merge_frames"].empty())
            p.duplicate_merge_frames = static_cast<std::size_t>(integer(tp, "duplicate_merge_frames", 1, 30));
        if (!tp["confirmed_cost_bonus"].empty()) p.confirmed_cost_bonus = scalar(tp, "confirmed_cost_bonus", 0.0, 50.0);
        if (!tp["primary_cost_bonus"].empty()) p.primary_cost_bonus = scalar(tp, "primary_cost_bonus", 0.0, 50.0);
        if (!tp["protect_default_primary"].empty())
            p.protect_default_primary = integer(tp, "protect_default_primary", 0, 1) != 0;
    }

    if (!root["decision"].empty()) {
        const auto dec = mapping(root, "decision");
        auto& d = config.decision;
        if (!dec["outpost_class_weight"].empty()) d.outpost_class_weight = scalar(dec, "outpost_class_weight", 0.0);
        if (!dec["default_class_weight"].empty()) d.default_class_weight = scalar(dec, "default_class_weight", 0.0);
        if (!dec["angle_weight"].empty()) d.angle_weight = scalar(dec, "angle_weight", 0.0);
        if (!dec["distance_weight"].empty()) d.distance_weight = scalar(dec, "distance_weight", 0.0);
        if (!dec["phase_locked_weight"].empty()) d.phase_locked_weight = scalar(dec, "phase_locked_weight", 0.0);
        if (!dec["quality_weight"].empty()) d.quality_weight = scalar(dec, "quality_weight", 0.0);
        if (!dec["coast_penalty_per_s"].empty()) d.coast_penalty_per_s = scalar(dec, "coast_penalty_per_s", 0.0);
        if (!dec["sticky_bonus"].empty()) d.sticky_bonus = scalar(dec, "sticky_bonus", 0.0);
        if (!dec["switch_hold_seconds"].empty()) d.switch_hold_seconds = scalar(dec, "switch_hold_seconds", 0.0, 5.0);
        if (!dec["switch_cooldown_seconds"].empty())
            d.switch_cooldown_seconds = scalar(dec, "switch_cooldown_seconds", 0.0, 5.0);
        if (!dec["acquire_coast_limit_s"].empty()) d.acquire_coast_limit_s = scalar(dec, "acquire_coast_limit_s", 0.0, 5.0);
        if (!dec["lock_coast_limit_s"].empty()) d.lock_coast_limit_s = scalar(dec, "lock_coast_limit_s", 0.0, 5.0);
        if (!dec["outpost_acquire_coast_limit_s"].empty())
            d.outpost_acquire_coast_limit_s = scalar(dec, "outpost_acquire_coast_limit_s", 0.0, 5.0);
        if (!dec["outpost_lock_coast_limit_s"].empty())
            d.outpost_lock_coast_limit_s = scalar(dec, "outpost_lock_coast_limit_s", 0.0, 5.0);
        if (!dec["occlusion_shield_s"].empty()) d.occlusion_shield_s = scalar(dec, "occlusion_shield_s", 0.0, 5.0);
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
