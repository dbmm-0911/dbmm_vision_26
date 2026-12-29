#pragma once

#include "xyz_mpc.hpp"
#include "camera_frame.hpp"
#include "aim_config.hpp"
#include "armor_class.hpp"
#include <cstdint>
#include <optional>
#include <limits>

namespace ekf {

struct GimbalConfig {
    bool enabled = false;
    AimConfig aim;
    std::optional<AimConfig> outpost_aim;
    ActuatorConfig actuator;
    const AimConfig& aim_for(ArmorClass cls) const {
        return (cls == ArmorClass::Outpost && outpost_aim) ? *outpost_aim : aim;
    }
    MotionMpcConfig mpc{.horizon=20, .dt=0.05, .position_weight=80,
                        .velocity_weight=1, .acceleration_weight=0.005, .max_iterations=600};
    cv::Vec2d max_rate{3,2};                 // yaw、pitch，rad/s
    cv::Vec2d max_acceleration{12,8};        // rad/s²
    double min_yaw = -std::numeric_limits<double>::infinity();
    double max_yaw = std::numeric_limits<double>::infinity();
    cv::Vec2d position_deadband{};
    double lower(int axis) const { return axis ? min_pitch : min_yaw; }
    double upper(int axis) const { return axis ? max_pitch : max_yaw; }
    double min_pitch = -0.78;
    double max_pitch = 0.78;
    double min_target_distance = 0.2;
    double feedback_filter_seconds = 0.06;
    double command_delay_seconds = 0.03;
    double timeout_seconds = 0.2;
    // Both planners can replan inside the prediction grid.
    double control_period_seconds = 0;
    double control_period() const {
        return control_period_seconds>0 ? control_period_seconds : mpc.dt;
    }
};

struct GimbalState {
    cv::Vec2d angle{};       // yaw 绕 +Z，pitch 向上为正；rad，yaw 连续展开。
    cv::Vec2d rate{};        // rad/s
};

struct GimbalPlan {
    cv::Vec2d acceleration{};
    cv::Vec2d command_angle{};   // 绝对 yaw、向上为正的 pitch，rad。
    std::vector<GimbalState> predicted;
    std::vector<GimbalState> reference;
    int iterations = 0;
    bool converged = false;
    bool pitch_limited = false;
    bool recovering = false;
    double primal_residual = 0, dual_residual = 0, solve_ms = 0;
};

double unwrap_near(double angle, double previous);
cv::Vec3d sight_direction(cv::Vec2d angle);
// 世界坐标 +X 向前、+Y 向左、+Z 向上。返回位置角度及解析视线角速度。
GimbalState line_of_sight(const XYZState& target, const XYZState& observer,
                         double yaw_near, double min_distance = 0.2);

class GimbalMpc {
public:
    explicit GimbalMpc(GimbalConfig config = {});
    // Angular references at dt, 2*dt, ... in tracking coordinates.
    GimbalPlan solve_angles(const GimbalState& current, std::span<const GimbalState> target) const;
    // target 对应未来 dt..horizon*dt；observer 为当前相机光心位置及平移速度。
    GimbalPlan solve(const GimbalState& current, std::span<const XYZState> target,
                     const XYZState& observer = {}) const;
private:
    GimbalConfig config_;
    MotionMpc<2> solver_;
};

// MPC 规划连续的角度设定值，由串口下位机闭合实际角度环。
// 多速率控制时沿第一段恒加速度轨迹推进一个控制周期。
class GimbalFollower {
public:
    explicit GimbalFollower(GimbalConfig config = {}) : config_(config), solver_(config) {}
    void reset();
    // 返回空值表示尚未到下一控制周期。
    std::optional<GimbalPlan> update(std::uint64_t command_timestamp_ns,
        const GimbalState& feedback, std::span<const XYZState> target, const XYZState& observer = {},
        bool enforce_period = true);
private:
    GimbalConfig config_;
    GimbalMpc solver_;
    GimbalState command_{};
    bool started_ = false;
    std::uint64_t previous_ns_ = 0;
};

// 从同帧相机姿态估计云台视线及角速度。时间戳非递增或反馈间隔过长时拒绝/重置。
class GimbalFeedback {
public:
    explicit GimbalFeedback(GimbalConfig config = {}) : config_(config) {}
    void reset();
    bool record(std::uint64_t timestamp_ns, const cv::Matx33d& optical_to_tracking,
                cv::Vec3d camera_origin, std::optional<cv::Vec3d> pivot_origin = std::nullopt,
                const std::optional<GimbalMotion>& motion = std::nullopt);
    GimbalState state(double latency_seconds = 0) const;
    XYZState observer(double latency_seconds = 0) const;
    bool ready() const { return ready_; }
private:
    GimbalConfig config_;
    GimbalState state_{};
    cv::Vec2d acceleration_{};
    XYZState observer_{};
    std::optional<cv::Vec3d> previous_pivot_;
    std::uint64_t previous_ns_ = 0;
    bool ready_ = false;
};

}  // namespace ekf
