#pragma once

#include <filesystem>

#include "plate_association.hpp"
#include "pnp_solver.hpp"
#include "simulator_frame_reader.hpp"
#include "gimbal_mpc.hpp"

namespace ekf {

/// 相机外参配置，支持仿真器同步位姿与固定外参两种模式。
struct CameraTransformConfig {
    bool use_synchronized_pose;
    cv::Matx33d raw_gimbal_to_published;
    cv::Matx33d optical_to_published_camera;
    cv::Matx33d fixed_optical_to_tracking;
    cv::Vec3d fixed_translation_m;
    double min_normal_horizontal;
};

/// 程序启动时加载的完整配置，包含各处理模块的参数和运行选项。
struct AppConfig {
    SimulatorConfig simulator;
    DetectorConfig detector;
    PnPConfig pnp;
    CameraTransformConfig camera;
    TrackerConfig tracker;
    AssociationConfig association;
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
