#pragma once

#include "armor_class.hpp"
#include "robot_tracker.hpp"
#include "track_pool.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace ekf {

/// 决策器所需的轻量相机视线信息（跟踪坐标系下的光心位置与光轴前向单位向量）。
struct DecisionCameraView {
    cv::Vec3d origin{0.0, 0.0, 0.0};
    cv::Vec3d optical_axis{1.0, 0.0, 0.0};
};

enum class DecisionState {
    Idle,       // 无可用目标，停控等待
    Acquiring,  // 已锁定目标但错高相位尚未唯一收敛，软跟踪当前可见单板
    Locked,     // 稳定跟踪，使用完整多板模型进行提前预测
    Coasting,   // 短时遮挡滑行（<= max_coast），惯性预测并屏蔽低优先级抢锁
    Lost        // 超出遮挡上限或目标发散，触发单拍干净停控与控制器重置
};

inline const char* decision_state_name(DecisionState state) {
    switch (state) {
        case DecisionState::Idle: return "IDLE";
        case DecisionState::Acquiring: return "ACQUIRING";
        case DecisionState::Locked: return "LOCKED";
        case DecisionState::Coasting: return "COASTING";
        case DecisionState::Lost: return "LOST";
    }
    return "IDLE";
}

enum class AimMode {
    None,
    FollowVisiblePlate,  // 未锁相：仅跟当前可见单板，禁止跨槽位跳变
    ContinuousTrack,     // 已锁相：完整多板连续跟踪
    CoastPredict         // 短遮挡：惯性预测滑行
};

inline const char* aim_mode_name(AimMode mode) {
    switch (mode) {
        case AimMode::None: return "none";
        case AimMode::FollowVisiblePlate: return "visible_plate";
        case AimMode::ContinuousTrack: return "continuous";
        case AimMode::CoastPredict: return "coast";
    }
    return "none";
}

struct DecisionConfig {
    // 固定采用“前哨站绝对高优（OutpostPriority）”：前哨站确认后压倒性优先，
    // 仅在前哨站彻底丢失（超过 0.20s 遮挡上限）后才退化接管其他已确认目标。
    double outpost_class_weight = 100.0;
    double default_class_weight = 15.0;
    double angle_weight = 8.0;
    double distance_weight = 5.0;
    double phase_locked_weight = 3.0;
    double quality_weight = 2.0;
    double coast_penalty_per_s = 15.0;

    double sticky_bonus = 6.0;             // 当前主锁粘性加分，抑制双目标边缘抖动
    double switch_hold_seconds = 0.18;     // 挑战者连续胜出达到该时长才切目标
    double switch_cooldown_seconds = 0.30; // 切目标后冷却期，避免来回切换
    double acquire_coast_limit_s = 0.15;   // 未锁相阶段允许的最大遮挡滑行时长（秒）
    double lock_coast_limit_s = 0.20;      // 锁相阶段允许的最大遮挡滑行时长（秒）
    std::optional<double> outpost_acquire_coast_limit_s; // 前哨站未锁相滑行上限（缺省沿用 acquire_coast_limit_s）
    std::optional<double> outpost_lock_coast_limit_s;    // 前哨站锁相滑行上限（缺省沿用 lock_coast_limit_s）
    double occlusion_shield_s = 0.20;      // 短遮挡期间禁止非更高优先级目标抢锁（秒）
};

struct CandidateDebug {
    std::uint64_t track_id = 0;
    ArmorClass armor_class = ArmorClass::Unknown;
    TrackLifecycle lifecycle = TrackLifecycle::Tentative;
    double score = 0.0;
    double coast_s = 0.0;
    bool phase_locked = false;
    bool eligible = false;
    bool selected = false;
};

struct DecisionOutput {
    DecisionState state = DecisionState::Idle;
    AimMode aim_mode = AimMode::None;
    std::optional<std::uint64_t> active_track_id;
    ArmorClass target_class = ArmorClass::Unknown;
    bool phase_locked = false;
    std::size_t active_hypotheses = 0;
    std::size_t active_matches = 0;
    bool active_matched_this_frame = false;
    bool active_initialized_this_frame = false;
    std::vector<PlateMatch> matches;

    bool engage_gimbal = false;       // false -> 停控
    bool reset_controller = false;    // 切目标 / 切模型 / 丢锁时显式重置控制器与预览
    bool fire_ready = false;          // 一期保留占位（二期接入发射门控）

    std::optional<RobotTracker> control_tracker;
    std::optional<RobotTracker> display_tracker;
    std::uint64_t last_update_ns = 0;
    std::uint64_t last_update_utc = 0;
    std::string reason;
    std::vector<CandidateDebug> candidates;
};

/// 统一决策状态机：
/// 唯一拥有“目标仲裁、锁相/遮挡状态转移、控制器启停与重置”权力的纯逻辑模块。
class DecisionEngine {
public:
    explicit DecisionEngine(DecisionConfig config = {});

    void reset();
    DecisionState state() const { return state_; }
    std::optional<std::uint64_t> active_track_id() const { return active_track_id_; }
    const DecisionConfig& config() const { return config_; }

    DecisionOutput decide(const TrackPool& pool,
                          const TrackPoolStep& pool_step,
                          const std::optional<DecisionCameraView>& camera,
                          double dt);

private:
    double score_track(const TrackSummary& track, const DecisionCameraView& camera) const;
    static int class_tier(ArmorClass cls);
    void populate_active_output(const TrackPool& pool,
                                const TrackSummary& active,
                                DecisionOutput& out) const;

    DecisionConfig config_;
    DecisionState state_ = DecisionState::Idle;
    std::optional<std::uint64_t> active_track_id_;
    std::optional<std::uint64_t> pending_challenger_id_;
    double challenger_hold_s_ = 0.0;
    double switch_cooldown_remaining_s_ = 0.0;
};

}  // namespace ekf
