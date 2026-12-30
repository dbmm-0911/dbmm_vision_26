#include "target_tracker.hpp"
#include "detail/observation_rank.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <utility>

namespace ekf {
namespace {

constexpr std::size_t kClassUpgradeFrames = 3;      // 同一已关联目标 Unknown -> 异构模型连续确认帧数
constexpr std::size_t kClassOverrideFrames = 5;     // 同位置首帧误分类连续纠错帧数
constexpr double kMaxPendingNoiseM = 0.06;          // 单帧 3D 测距抖动容差（米）
constexpr double kMaxPendingWindowNoiseM = 0.08;    // 整个确认窗口内的累计噪声容差（米，与帧率无关）
constexpr double kMaxPendingSpeedMps = 4.0;         // 候选轨迹允许的最大物理速度（米/秒）
constexpr double kReversalMinStepM = 0.05;          // 判定高频往返跳变的最小单步位移（米）
constexpr double kMaxOverrideStaleSeconds = 0.25;   // 超过该遮挡时长视为目标丢失，不再走原目标误分类纠错
constexpr double kMaxOverridePositionErrorM = 0.25; // 纠错候选相对预测板心的物理位置误差上限（米）

// 从给定原始下标集合中按排列无关全序选出唯一最优观测下标。
std::optional<std::size_t> select_best_index(const std::vector<PlateMeasurement>& observations,
                                             std::span<const std::size_t> indices,
                                             bool require_known) {
    std::optional<std::size_t> best;
    for (const std::size_t idx : indices) {
        const auto& obs = observations[idx];
        if (!is_valid_target_class(obs.armor_class)) continue;
        if (require_known && obs.armor_class == ArmorClass::Unknown) continue;
        if (!obs.rotation.has_value() && !obs.yaw) continue;
        if (!best || detail::observation_rank_key(obs) > detail::observation_rank_key(observations[*best])) {
            best = idx;
        }
    }
    return best;
}

void fill_step(TargetTrackerStep& out, const outpost::PhaseTracker::Hypothesis& best,
               std::size_t count) {
    out.associated = best.last_matches.size();
    out.matches = best.last_matches;
    out.phase_locked = count == 1;
    out.active_hypotheses = count;
    out.mean_nis = best.matched_frames
        ? best.avg_nis_sum / static_cast<double>(best.matched_frames)
        : std::numeric_limits<double>::infinity();
}

}  // namespace

bool TargetTracker::has_asymmetric_heights(const TrackerConfig& config) {
    return outpost::PhaseTracker::has_asymmetric_heights(config);
}

TargetTracker::TargetTracker(TrackerConfig default_config,
                             std::optional<TrackerConfig> outpost_config,
                             AssociationConfig association_config,
                             std::optional<AssociationConfig> outpost_association_config)
    : default_config_(std::move(default_config)),
      association_(association_config),
      outpost_(std::move(outpost_config), outpost_association_config.value_or(association_config)),
      idle_tracker_(default_config_) {}

void TargetTracker::reset() {
    phases_.reset();
    locked_class_ = ArmorClass::Unknown;
    pending_class_ = ArmorClass::Unknown;
    pending_class_frames_ = 0;
    pending_center_.reset();
    pending_last_delta_.reset();
    pending_elapsed_s_ = 0.0;
    pending_path_m_ = 0.0;
    time_since_match_s_ = 0.0;
}

const TrackerConfig& TargetTracker::profile_for(ArmorClass cls) const {
    return outpost_.applies(cls) ? outpost_.config() : default_config_;
}

const PlateAssociation& TargetTracker::association_for(ArmorClass cls) const {
    return outpost_.applies(cls) ? outpost_.association() : association_;
}

const RobotTracker& TargetTracker::active_tracker() const {
    if (phases_.empty()) return idle_tracker_;
    return phases_.best().tracker;
}

RobotTracker TargetTracker::control_tracker() const {
    if (phases_.empty()) return idle_tracker_;
    return phases_.control_tracker();
}

std::optional<double> TargetTracker::match_cost(const PlateMeasurement& observation,
                                                const cv::Vec3d& camera_origin,
                                                double dt,
                                                double max_position_error_m) const {
    if (phases_.empty() || !is_valid_target_class(observation.armor_class)) {
        return std::nullopt;
    }
    if (locked_class_ != ArmorClass::Unknown &&
        observation.armor_class != ArmorClass::Unknown &&
        observation.armor_class != locked_class_) {
        return std::nullopt;
    }
    const double safe_dt = (std::isfinite(dt) && dt > 0.0) ? dt : 0.0;
    const auto& assoc_cfg = association_for(locked_class_).config();
    double best_d2 = std::numeric_limits<double>::infinity();

    for (const auto& h : phases_.hypotheses()) {
        RobotTracker predicted = h.tracker;
        predicted.predict(safe_dt);
        const auto pred_plates = predicted.plates();
        const auto default_noise = predicted.measurement_noise(kPositionSize);
        for (const auto& plate : pred_plates) {
            const cv::Vec3d normal = plate.outward_normal();
            const double horizontal = std::hypot(normal[0], normal[1]);
            const double plate_azimuth = std::atan2(normal[1], normal[0]);
            const cv::Vec3d view = camera_origin - plate.center;
            const double view_norm = cv::norm(view);
            if (!std::isfinite(view_norm) || view_norm <= 1e-6 ||
                normal.dot(view) < assoc_cfg.min_view_cosine * view_norm) {
                continue;
            }
            if (observation.yaw && horizontal > 1e-3 &&
                std::abs(wrap_angle(*observation.yaw - plate_azimuth)) > assoc_cfg.yaw_gate) {
                continue;
            }
            const cv::Vec3d residual = observation.center - plate.center;
            const double pos_err = cv::norm(residual);
            if (!std::isfinite(pos_err) || pos_err > max_position_error_m) {
                continue;
            }
            auto noise = default_noise;
            if (observation.position_covariance) {
                for (int r = 0; r < kPositionSize; ++r) {
                    for (int c = 0; c < kPositionSize; ++c) {
                        noise(r, c) = (*observation.position_covariance)(r, c);
                    }
                }
            }
            const auto cov = predicted.covariance_for(plate.jacobian.topRows<kPositionSize>(), noise);
            const double d2 = mahalanobis_squared(Eigen::Vector3d(residual.val), cov);
            if (std::isfinite(d2) && d2 <= assoc_cfg.chi_square_limits[0] && d2 < best_d2) {
                best_d2 = d2;
            }
        }
    }
    if (!std::isfinite(best_d2)) return std::nullopt;
    return best_d2;
}

TargetTrackerStep TargetTracker::initialize_from(const std::vector<PlateMeasurement>& observations,
                                                 std::span<const std::size_t> allowed_indices,
                                                 std::size_t seed_orig_index,
                                                 const std::optional<cv::Vec3d>& camera_origin,
                                                 ArmorClass target_class) {
    TargetTrackerStep out;
    std::vector<PlateMeasurement> filtered;
    std::vector<std::size_t> orig_indices;
    filtered.reserve(allowed_indices.size());
    orig_indices.reserve(allowed_indices.size());
    std::optional<std::size_t> seed_filtered_index;
    for (const std::size_t idx : allowed_indices) {
        const auto& obs = observations[idx];
        if (!is_valid_target_class(obs.armor_class)) continue;
        if (target_class != ArmorClass::Unknown && obs.armor_class != target_class) continue;
        if (idx == seed_orig_index) {
            seed_filtered_index = filtered.size();
        }
        filtered.push_back(obs);
        orig_indices.push_back(idx);
    }
    if (filtered.empty() || !seed_filtered_index) return out;

    const TrackerConfig& profile = profile_for(target_class);
    phases_.initialize(profile, association_for(target_class), filtered, orig_indices,
                       *seed_filtered_index, camera_origin);

    if (phases_.empty()) return out;
    locked_class_ = target_class;
    pending_class_ = ArmorClass::Unknown;
    pending_class_frames_ = 0;
    pending_center_.reset();
    pending_last_delta_.reset();
    pending_elapsed_s_ = 0.0;
    pending_path_m_ = 0.0;
    time_since_match_s_ = 0.0;
    const auto& best = phases_.select_for_frame();
    out.initialized_this_frame = true;
    fill_step(out, best, phases_.size());
    return out;
}

TargetTrackerStep TargetTracker::step(const std::vector<PlateMeasurement>& observations,
                                      const std::optional<cv::Vec3d>& camera_origin,
                                      double dt) {
    TargetTrackerStep out;
    const auto clear_pending = [&] {
        pending_class_ = ArmorClass::Unknown;
        pending_class_frames_ = 0;
        pending_center_.reset();
        pending_last_delta_.reset();
        pending_elapsed_s_ = 0.0;
        pending_path_m_ = 0.0;
    };

    // 帧率无关的候选轨迹连续性推进：同时约束单步位移、窗口累计路程与高频反向跳变。
    const auto advance_pending = [&](ArmorClass cls, const cv::Vec3d& pos) {
        const double safe_dt = std::max(0.0, dt);
        if (pending_class_ == cls && pending_center_) {
            const cv::Vec3d delta = pos - *pending_center_;
            const double step_dist = cv::norm(delta);
            const double max_step = kMaxPendingNoiseM + kMaxPendingSpeedMps * safe_dt;
            const double next_elapsed = pending_elapsed_s_ + safe_dt;
            const double next_path = pending_path_m_ + step_dist;
            const double max_path = kMaxPendingWindowNoiseM + kMaxPendingSpeedMps * next_elapsed;

            bool sharp_reversal = false;
            if (pending_last_delta_) {
                const double prev_dist = cv::norm(*pending_last_delta_);
                if (step_dist > kReversalMinStepM && prev_dist > kReversalMinStepM &&
                    delta.dot(*pending_last_delta_) < -0.5 * step_dist * prev_dist) {
                    sharp_reversal = true;
                }
            }

            if (step_dist <= max_step && next_path <= max_path && !sharp_reversal) {
                ++pending_class_frames_;
                pending_last_delta_ = delta;
                pending_center_ = pos;
                pending_elapsed_s_ = next_elapsed;
                pending_path_m_ = next_path;
                return;
            }
        }
        pending_class_ = cls;
        pending_class_frames_ = 1;
        pending_center_ = pos;
        pending_last_delta_.reset();
        pending_elapsed_s_ = 0.0;
        pending_path_m_ = 0.0;
    };

    // 1) 未初始化：使用统一、排列无关的全序优先级同时确定目标类别与唯一初始化种子。
    if (phases_.empty()) {
        if (observations.empty()) return out;
        std::vector<std::size_t> all_indices(observations.size());
        std::iota(all_indices.begin(), all_indices.end(), 0);
        const auto best_idx = select_best_index(observations, all_indices, false);
        if (!best_idx) return out;
        return initialize_from(observations, all_indices, *best_idx, camera_origin,
                               observations[*best_idx].armor_class);
    }

    // 2) 已初始化：按当前锁定类别执行预测、数据关联与滤波更新，严格绑定目标身份。
    std::vector<PlateMeasurement> filtered;
    std::vector<std::size_t> orig_indices;
    filtered.reserve(observations.size());
    orig_indices.reserve(observations.size());
    for (std::size_t i = 0; i < observations.size(); ++i) {
        const auto& obs = observations[i];
        if (!is_valid_target_class(obs.armor_class)) continue;
        if (locked_class_ != ArmorClass::Unknown && obs.armor_class != ArmorClass::Unknown &&
            obs.armor_class != locked_class_) {
            continue;
        }
        filtered.push_back(obs);
        orig_indices.push_back(i);
    }

    const auto [any_matched, last_divergence] = phases_.advance(
        association_for(locked_class_), filtered, orig_indices, camera_origin, dt);
    if (phases_.empty()) {
        reset();
        out.reset_reason = last_divergence;
        return out;
    }

    if (any_matched) {
        time_since_match_s_ = 0.0;
    } else {
        time_since_match_s_ += std::max(0.0, dt);
    }

    const auto& best = phases_.select_for_frame();

    // 3) 类别升级与首帧误分类纠错：
    //    - 仅允许通过数据关联验证的观测参与模型切换；
    //    - 校验帧率无关的累计路径连续性与反跳抑制；
    //    - 长遮挡（time_since_match_s_ 超限或物理位置偏离预测板心超限）不归入误分类纠错。
    if (locked_class_ == ArmorClass::Unknown) {
        std::vector<std::size_t> matched_indices;
        matched_indices.reserve(best.last_matches.size());
        for (const auto& m : best.last_matches) {
            matched_indices.push_back(m.observation);
        }
        const auto chosen = select_best_index(observations, matched_indices, true);
        if (!chosen) {
            clear_pending();
        } else {
            const ArmorClass matched_class = observations[*chosen].armor_class;
            if (!outpost_.applies(matched_class)) {
                locked_class_ = matched_class;
                clear_pending();
            } else {
                advance_pending(matched_class, observations[*chosen].center);
                if (pending_class_frames_ >= kClassUpgradeFrames) {
                    auto switched = initialize_from(observations, matched_indices, *chosen,
                                                    camera_origin, matched_class);
                    switched.class_switched = switched.initialized_this_frame;
                    return switched;
                }
            }
        }
    } else if (any_matched) {
        clear_pending();
    } else if (camera_origin && !observations.empty() && time_since_match_s_ <= kMaxOverrideStaleSeconds) {
        std::vector<PlateMeasurement> alt_obs;
        std::vector<std::size_t> alt_orig_indices;
        alt_obs.reserve(observations.size());
        alt_orig_indices.reserve(observations.size());
        for (std::size_t i = 0; i < observations.size(); ++i) {
            const auto& obs = observations[i];
            if (!is_valid_target_class(obs.armor_class) ||
                obs.armor_class == ArmorClass::Unknown ||
                obs.armor_class == locked_class_) {
                continue;
            }
            alt_obs.push_back(obs);
            alt_orig_indices.push_back(i);
        }
        std::vector<std::size_t> geom_matched_orig;
        if (!alt_obs.empty()) {
            const auto pred = best.tracker.plates();
            const auto geom_matches = association_for(locked_class_).match(best.tracker, alt_obs, pred, *camera_origin);
            geom_matched_orig.reserve(geom_matches.size());
            for (const auto& m : geom_matches) {
                const std::size_t orig_idx = alt_orig_indices[m.observation];
                // 除卡方门限外额外限制物理空间误差，防止协方差扩张后把远处目标误认成原目标。
                if (cv::norm(observations[orig_idx].center - pred[m.slot].center) <= kMaxOverridePositionErrorM) {
                    geom_matched_orig.push_back(orig_idx);
                }
            }
        }
        const auto chosen = select_best_index(observations, geom_matched_orig, true);
        if (!chosen) {
            clear_pending();
        } else {
            const ArmorClass alt_class = observations[*chosen].armor_class;
            advance_pending(alt_class, observations[*chosen].center);
            if (pending_class_frames_ >= kClassOverrideFrames) {
                auto switched = initialize_from(observations, geom_matched_orig, *chosen,
                                                camera_origin, alt_class);
                switched.class_switched = switched.initialized_this_frame;
                return switched;
            }
        }
    } else {
        clear_pending();
    }

    fill_step(out, best, phases_.size());
    return out;
}

}  // namespace ekf
