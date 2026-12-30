#pragma once

#include <filesystem>

#include "armor_classifier.hpp"
#include "decision_engine.hpp"
#include "plate_association.hpp"
#include "pnp_solver.hpp"
#include "camera_transform.hpp"
#include "gimbal_mpc.hpp"
#include "track_pool.hpp"

namespace ekf {

/// 程序启动时加载的完整配置，包含各处理模块的参数和运行选项。
struct AppConfig {
    CameraInputConfig camera_input;
    DetectorConfig detector;
    ArmorClassifierConfig classifier;
    ArmorClass fallback_target_class = ArmorClass::Unknown;
    PnPConfig pnp;
    CameraTransformConfig camera;
    TrackerConfig tracker;
    std::optional<TrackerConfig> outpost_tracker;
    AssociationConfig association;
    std::optional<AssociationConfig> outpost_association;
    TrackPoolConfig track_pool;
    DecisionConfig decision;
    GimbalConfig gimbal;
    VisualStyle style;
    bool reference_preview = false;
    bool show_gimbal_mpc = true;
    bool show_xyz_mpc = false;
    bool single_window = true;
    int max_refresh_hz;
    std::string detection_window;
    std::string model_window;
    std::string blank_model_window;
    std::string status_font;
    std::string not_tracking_text;
    bool frame_pipeline = true;
    int pipeline_max_fps = 0;
    std::chrono::milliseconds frame_timeout;
    std::chrono::milliseconds status_interval;
    std::chrono::milliseconds fps_interval;
    double track_timeout_seconds;
    int key_poll_ms;
    int exit_key_code;
};

/// 读取并校验 YAML，路径字段以配置文件所在目录为基准。
AppConfig load_config(const std::filesystem::path& path);

}  // namespace ekf
