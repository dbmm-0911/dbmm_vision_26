#include "decision_engine.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace ekf {
namespace {

constexpr double kEps = 1e-9;

void validate_decision_config(const DecisionConfig& cfg) {
    if (!std::isfinite(cfg.outpost_class_weight) || cfg.outpost_class_weight < 0.0 ||
        !std::isfinite(cfg.default_class_weight) || cfg.default_class_weight < 0.0 ||
        !std::isfinite(cfg.angle_weight) || cfg.angle_weight < 0.0 ||
        !std::isfinite(cfg.distance_weight) || cfg.distance_weight < 0.0 ||
        !std::isfinite(cfg.phase_locked_weight) || cfg.phase_locked_weight < 0.0 ||
        !std::isfinite(cfg.quality_weight) || cfg.quality_weight < 0.0 ||
        !std::isfinite(cfg.coast_penalty_per_s) || cfg.coast_penalty_per_s < 0.0 ||
        !std::isfinite(cfg.sticky_bonus) || cfg.sticky_bonus < 0.0 ||
        !std::isfinite(cfg.switch_hold_seconds) || cfg.switch_hold_seconds < 0.0 ||
        !std::isfinite(cfg.switch_cooldown_seconds) || cfg.switch_cooldown_seconds < 0.0 ||
        !std::isfinite(cfg.acquire_coast_limit_s) || cfg.acquire_coast_limit_s < 0.0 ||
        !std::isfinite(cfg.lock_coast_limit_s) || cfg.lock_coast_limit_s < 0.0 ||
        (cfg.outpost_acquire_coast_limit_s &&
         (!std::isfinite(*cfg.outpost_acquire_coast_limit_s) || *cfg.outpost_acquire_coast_limit_s < 0.0)) ||
        (cfg.outpost_lock_coast_limit_s &&
         (!std::isfinite(*cfg.outpost_lock_coast_limit_s) || *cfg.outpost_lock_coast_limit_s < 0.0)) ||
        !std::isfinite(cfg.occlusion_shield_s) || cfg.occlusion_shield_s < 0.0) {
        throw std::invalid_argument("Invalid DecisionConfig");
    }
}

const TrackSummary* find_summary(const std::vector<TrackSummary>& tracks, std::uint64_t id) {
    for (const auto& t : tracks) {
        if (t.id == id) return &t;
    }
    return nullptr;
}

}  // namespace

DecisionEngine::DecisionEngine(DecisionConfig config) : config_(config) {
    validate_decision_config(config_);
}

void DecisionEngine::reset() {
    state_ = DecisionState::Idle;
    active_track_id_.reset();
    pending_challenger_id_.reset();
    challenger_hold_s_ = 0.0;
    switch_cooldown_remaining_s_ = 0.0;
}

int DecisionEngine::class_tier(ArmorClass cls) {
    return cls == ArmorClass::Outpost ? 2 : 1;
}

double DecisionEngine::score_track(const TrackSummary& track, const DecisionCameraView& camera) const {
    const double base_weight = (track.armor_class == ArmorClass::Outpost)
        ? config_.outpost_class_weight
        : config_.default_class_weight;

    const cv::Vec3d view = track.center - camera.origin;
    const double dist = cv::norm(view);
    double cos_ray = 0.0;
    if (std::isfinite(dist) && dist > 1e-6) {
        const double axis_norm = cv::norm(camera.optical_axis);
        if (axis_norm > 1e-6) {
            cos_ray = std::clamp(view.dot(camera.optical_axis) / (dist * axis_norm), -1.0, 1.0);
        }
    }
    const double dist_term = std::isfinite(dist) ? (1.0 / (1.0 + std::max(0.0, dist))) : 0.0;
    const double quality = std::isfinite(track.quality_ema) ? std::max(0.0, track.quality_ema) : 0.0;

    return base_weight +
           config_.angle_weight * cos_ray +
           config_.distance_weight * dist_term +
           (track.phase_locked ? config_.phase_locked_weight : 0.0) +
           config_.quality_weight * quality -
           config_.coast_penalty_per_s * std::max(0.0, track.coast_s);
}

void DecisionEngine::populate_active_output(const TrackPool& pool,
                                            const TrackSummary& active,
                                            DecisionOutput& out) const {
    out.active_track_id = active.id;
    out.target_class = active.armor_class;
    out.phase_locked = active.phase_locked;
    out.active_hypotheses = active.active_hypotheses;
    out.active_matches = active.matches.size();
    out.active_matched_this_frame = active.matched_this_frame;
    out.active_initialized_this_frame = active.initialized_this_frame;
    out.matches = active.matches;
    out.last_update_ns = active.last_update_ns;
    out.last_update_utc = active.last_update_utc;

    if (const auto* tracker = pool.find_tracker(active.id); tracker && tracker->initialized()) {
        out.control_tracker = tracker->control_tracker();
        out.display_tracker = tracker->active_tracker();
    }
}

DecisionOutput DecisionEngine::decide(const TrackPool& pool,
                                      const TrackPoolStep& pool_step,
                                      const std::optional<DecisionCameraView>& camera,
                                      double dt) {
    DecisionOutput out;
    const double safe_dt = (std::isfinite(dt) && dt > 0.0) ? dt : 0.0;
    switch_cooldown_remaining_s_ = std::max(0.0, switch_cooldown_remaining_s_ - safe_dt);

    // 1) 相机同步位姿不可用时强制停控回 IDLE。
    if (!camera) {
        const bool was_engaged = (state_ != DecisionState::Idle);
        reset();
        out.state = DecisionState::Idle;
        out.aim_mode = AimMode::None;
        out.engage_gimbal = false;
        out.reset_controller = was_engaged;
        out.reason = "Stopped: pose unavailable";
        return out;
    }

    // 2) 对所有存活轨计算评分（仅 Confirmed 可作为新锁/挑战者，Tentative 永不参与竞争）。
    out.candidates.reserve(pool_step.tracks.size());
    std::optional<std::size_t> best_confirmed_idx;
    double best_confirmed_score = -std::numeric_limits<double>::infinity();

    for (std::size_t i = 0; i < pool_step.tracks.size(); ++i) {
        const auto& t = pool_step.tracks[i];
        const double score = score_track(t, *camera);
        const bool eligible = (t.lifecycle == TrackLifecycle::Confirmed);
        out.candidates.push_back({
            t.id, t.armor_class, t.lifecycle, score, t.coast_s,
            t.phase_locked, eligible, false});
        if (eligible) {
            const bool better = !best_confirmed_idx ||
                score > best_confirmed_score + 1e-9 ||
                (std::abs(score - best_confirmed_score) <= 1e-9 &&
                 t.id < pool_step.tracks[*best_confirmed_idx].id);
            if (better) {
                best_confirmed_idx = i;
                best_confirmed_score = score;
            }
        }
    }

    auto clear_challenger = [&] {
        pending_challenger_id_.reset();
        challenger_hold_s_ = 0.0;
    };

    auto acquire_best_confirmed = [&](bool reset_ctrl, const char* acquire_reason) {
        clear_challenger();
        if (!best_confirmed_idx) {
            state_ = DecisionState::Idle;
            active_track_id_.reset();
            out.state = DecisionState::Idle;
            out.aim_mode = AimMode::None;
            out.engage_gimbal = false;
            out.reset_controller = reset_ctrl;
            out.reason = "Waiting for confirmed target";
            return;
        }
        const auto& chosen = pool_step.tracks[*best_confirmed_idx];
        active_track_id_ = chosen.id;
        out.candidates[*best_confirmed_idx].selected = true;
        populate_active_output(pool, chosen, out);
        if (chosen.phase_locked) {
            state_ = DecisionState::Locked;
            out.state = DecisionState::Locked;
            out.aim_mode = AimMode::ContinuousTrack;
        } else {
            state_ = DecisionState::Acquiring;
            out.state = DecisionState::Acquiring;
            out.aim_mode = AimMode::FollowVisiblePlate;
        }
        out.engage_gimbal = out.control_tracker.has_value();
        out.reset_controller = reset_ctrl;
        out.reason = acquire_reason;
    };

    // 3) 若上一拍处于 LOST（已干净停控一拍），本拍立刻检查重捕或回 IDLE。
    if (state_ == DecisionState::Lost) {
        acquire_best_confirmed(false, "Reacquired confirmed target");
        return out;
    }

    // 4) 若当前在 IDLE，有 Confirmed 目标即进入 ACQUIRING / LOCKED。
    if (state_ == DecisionState::Idle || !active_track_id_) {
        acquire_best_confirmed(false, "Acquired confirmed target");
        return out;
    }

    // 5) 当前持有主锁（ACQUIRING / LOCKED / COASTING）：校验存活与遮挡时长上限。
    const TrackSummary* primary = find_summary(pool_step.tracks, *active_track_id_);
    const bool is_outpost = primary && primary->armor_class == ArmorClass::Outpost;
    const double acquire_limit = (is_outpost && config_.outpost_acquire_coast_limit_s)
        ? *config_.outpost_acquire_coast_limit_s
        : config_.acquire_coast_limit_s;
    const double lock_limit = (is_outpost && config_.outpost_lock_coast_limit_s)
        ? *config_.outpost_lock_coast_limit_s
        : config_.lock_coast_limit_s;
    const double coast_limit = (state_ == DecisionState::Acquiring ||
                                (primary && !primary->phase_locked && state_ == DecisionState::Coasting))
        ? acquire_limit
        : lock_limit;

    if (!primary || primary->coast_s > coast_limit + kEps) {
        state_ = DecisionState::Lost;
        active_track_id_.reset();
        clear_challenger();
        out.state = DecisionState::Lost;
        out.aim_mode = AimMode::None;
        out.engage_gimbal = false;
        out.reset_controller = true;
        out.reason = "Stopped: target lost";
        return out;
    }

    // 查找主锁在 candidates 中的索引与分数。
    std::size_t primary_idx = 0;
    for (std::size_t i = 0; i < pool_step.tracks.size(); ++i) {
        if (pool_step.tracks[i].id == primary->id) {
            primary_idx = i;
            break;
        }
    }
    const double primary_score = out.candidates[primary_idx].score;

    // 6) 检查合法切目标（迟滞 + 连续胜出 + 切后冷却 + 短遮挡保护期）。
    bool switched = false;
    if (best_confirmed_idx &&
        pool_step.tracks[*best_confirmed_idx].id != primary->id &&
        switch_cooldown_remaining_s_ <= kEps) {
        const auto& challenger = pool_step.tracks[*best_confirmed_idx];
        const double challenger_score = out.candidates[*best_confirmed_idx].score;

        const bool in_occlusion_shield = (primary->lifecycle == TrackLifecycle::Coasting) &&
                                         (primary->coast_s <= config_.occlusion_shield_s + kEps);
        const bool strictly_higher_tier = class_tier(challenger.armor_class) >
                                          class_tier(primary->armor_class);

        if ((!in_occlusion_shield || strictly_higher_tier) &&
            challenger_score > primary_score + config_.sticky_bonus) {
            if (pending_challenger_id_ && *pending_challenger_id_ == challenger.id) {
                challenger_hold_s_ += safe_dt;
            } else {
                pending_challenger_id_ = challenger.id;
                challenger_hold_s_ = safe_dt;
            }
            if (challenger_hold_s_ + kEps >= config_.switch_hold_seconds) {
                active_track_id_ = challenger.id;
                primary = &challenger;
                primary_idx = *best_confirmed_idx;
                switch_cooldown_remaining_s_ = config_.switch_cooldown_seconds;
                clear_challenger();
                switched = true;
            }
        } else {
            clear_challenger();
        }
    } else {
        clear_challenger();
    }

    // 7) 生成最终输出状态与控制门控。
    out.candidates[primary_idx].selected = true;
    populate_active_output(pool, *primary, out);
    out.reset_controller = switched || primary->class_switched;

    if (primary->lifecycle == TrackLifecycle::Coasting) {
        state_ = DecisionState::Coasting;
        out.state = DecisionState::Coasting;
        out.aim_mode = AimMode::CoastPredict;
        out.reason = "Coasting through occlusion";
    } else if (!primary->phase_locked) {
        state_ = DecisionState::Acquiring;
        out.state = DecisionState::Acquiring;
        out.aim_mode = AimMode::FollowVisiblePlate;
        out.reason = switched ? "Switched target (acquiring phase)"
                              : "Acquiring outpost phase";
    } else {
        state_ = DecisionState::Locked;
        out.state = DecisionState::Locked;
        out.aim_mode = AimMode::ContinuousTrack;
        out.reason = switched ? "Switched target"
                              : (primary->class_switched ? "Switched target model" : "Locked");
    }
    out.engage_gimbal = out.control_tracker.has_value();
    return out;
}

}  // namespace ekf
