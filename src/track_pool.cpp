#include "track_pool.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <set>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace ekf {
namespace {

constexpr double kEps = 1e-9;

// 排列无关的确定性观测全序键（与 TargetTracker 保持一致，保证任意检测顺序产生一致起轨）。
auto spawn_rank_key(const PlateMeasurement& obs) {
    const bool is_outpost = obs.armor_class == ArmorClass::Outpost;
    const bool known = obs.armor_class != ArmorClass::Unknown;
    const bool full = obs.rotation.has_value();
    const double cls_conf = known ? std::clamp(static_cast<double>(obs.class_confidence), 0.0, 1.0) : 0.0;
    const double score = obs.quality * (known ? (0.5 + cls_conf) : 1.0);
    const double neg_dist = -cv::norm(obs.center);
    return std::tuple<bool, bool, bool, double, double, double, int, double, double, double, double>{
        is_outpost, known, full, score, cls_conf, obs.quality, static_cast<int>(obs.armor_class),
        neg_dist, obs.center[0], obs.center[1], obs.center[2]};
}

double observation_quality_score(const PlateMeasurement& obs) {
    const double q = std::isfinite(obs.quality) ? std::max(0.0, obs.quality) : 0.0;
    const double conf = obs.armor_class != ArmorClass::Unknown
        ? std::clamp(static_cast<double>(obs.class_confidence), 0.0, 1.0)
        : 0.5;
    return q * (0.5 + 0.5 * conf);
}

int lifecycle_rank(TrackLifecycle lifecycle) {
    switch (lifecycle) {
        case TrackLifecycle::Confirmed: return 2;
        case TrackLifecycle::Coasting: return 1;
        case TrackLifecycle::Tentative: return 0;
    }
    return 0;
}

void validate_pool_config(const TrackPoolConfig& cfg) {
    if (cfg.max_tracks == 0 || cfg.confirm_hits == 0 ||
        !std::isfinite(cfg.tentative_timeout_s) || cfg.tentative_timeout_s <= 0.0 ||
        !std::isfinite(cfg.coast_timeout_s) || cfg.coast_timeout_s <= 0.0 ||
        !std::isfinite(cfg.outpost_coast_timeout_s) || cfg.outpost_coast_timeout_s <= 0.0 ||
        !std::isfinite(cfg.max_match_position_error_m) || cfg.max_match_position_error_m <= 0.0 ||
        !std::isfinite(cfg.spawn_cluster_distance_m) || cfg.spawn_cluster_distance_m <= 0.0 ||
        !std::isfinite(cfg.same_plate_spawn_suppress_distance_m) || cfg.same_plate_spawn_suppress_distance_m < 0.0 ||
        !std::isfinite(cfg.duplicate_merge_distance_m) || cfg.duplicate_merge_distance_m < 0.0 ||
        cfg.duplicate_merge_frames == 0 ||
        !std::isfinite(cfg.confirmed_cost_bonus) || cfg.confirmed_cost_bonus < 0.0 ||
        !std::isfinite(cfg.primary_cost_bonus) || cfg.primary_cost_bonus < 0.0) {
        throw std::invalid_argument("Invalid TrackPoolConfig");
    }
}

}  // namespace

TrackPool::TrackPool(TrackerConfig default_config,
                     std::optional<TrackerConfig> outpost_config,
                     AssociationConfig association_config,
                     TrackPoolConfig pool_config,
                     std::optional<AssociationConfig> outpost_association_config)
    : default_config_(std::move(default_config)),
      outpost_config_(std::move(outpost_config)),
      association_config_(association_config),
      outpost_association_config_(outpost_association_config),
      config_(pool_config) {
    validate_pool_config(config_);
}

void TrackPool::reset() {
    tracks_.clear();
    overlap_counts_.clear();
}

double TrackPool::timeout_for(const ManagedTrack& track) const {
    if (track.lifecycle == TrackLifecycle::Tentative) {
        return config_.tentative_timeout_s;
    }
    if (track.dominant_class == ArmorClass::Outpost) {
        return std::max(config_.coast_timeout_s, config_.outpost_coast_timeout_s);
    }
    return config_.coast_timeout_s;
}

bool TrackPool::stronger_track(const ManagedTrack& a, const ManagedTrack& b,
                               std::optional<std::uint64_t> primary_track_id) const {
    // 仅对前哨站在锁主轨提供合并保护，防止其被同位刚晋升的新生竞品轨反向合并删除；
    // 普通目标沿用原有通用排序。若主轨长期无命中且竞品已显著稳定领先，仍允许竞品接管。
    if (primary_track_id) {
        const auto protected_primary = [&](const ManagedTrack& t) {
            return t.id == *primary_track_id && t.lifecycle != TrackLifecycle::Tentative &&
                   (t.dominant_class == ArmorClass::Outpost || config_.protect_default_primary);
        };
        const bool a_prim = protected_primary(a);
        const bool b_prim = protected_primary(b);
        if (a_prim != b_prim) {
            const auto& prim = a_prim ? a : b;
            const auto& other = a_prim ? b : a;
            const bool keep_primary = prim.matched_this_frame ||
                prim.hit_frames >= other.hit_frames ||
                prim.coast_s <= config_.tentative_timeout_s + kEps ||
                other.hit_frames < config_.confirm_hits + 2;
            if (keep_primary) return a_prim;
        }
    }
    const int la = lifecycle_rank(a.lifecycle);
    const int lb = lifecycle_rank(b.lifecycle);
    if (la != lb) return la > lb;
    const bool oa = a.dominant_class == ArmorClass::Outpost;
    const bool ob = b.dominant_class == ArmorClass::Outpost;
    if (oa != ob) return oa;
    if (a.matched_this_frame != b.matched_this_frame) return a.matched_this_frame;
    if (a.hit_frames != b.hit_frames) return a.hit_frames > b.hit_frames;
    if (std::isfinite(a.mean_nis) != std::isfinite(b.mean_nis)) return std::isfinite(a.mean_nis);
    if (std::isfinite(a.mean_nis) && std::abs(a.mean_nis - b.mean_nis) > 1e-6) {
        return a.mean_nis < b.mean_nis;
    }
    return a.id < b.id;
}

bool TrackPool::try_evict_for(ArmorClass incoming_class,
                              std::optional<std::uint64_t> primary_track_id) {
    if (tracks_.size() < config_.max_tracks) return true;
    const bool incoming_outpost = incoming_class == ArmorClass::Outpost;

    std::optional<std::size_t> victim;
    auto victim_key = [&](const ManagedTrack& t) {
        // 数值越小越优先被淘汰：Tentative < Coasting < Confirmed，非前哨站 < 前哨站。
        const int tier = lifecycle_rank(t.lifecycle);
        const bool is_outpost = t.dominant_class == ArmorClass::Outpost;
        return std::tuple<int, bool, double, std::size_t, double, std::uint64_t>{
            tier, is_outpost, -t.coast_s, t.hit_frames, t.quality_ema, t.id};
    };

    for (std::size_t i = 0; i < tracks_.size(); ++i) {
        const auto& t = tracks_[i];
        if (primary_track_id && t.id == *primary_track_id) continue;
        // 非前哨站新生轨不允许挤掉任何已确认轨或前哨站待确认轨。
        if (!incoming_outpost &&
            (t.lifecycle == TrackLifecycle::Confirmed || t.dominant_class == ArmorClass::Outpost)) {
            continue;
        }
        // 即使是前哨站新生轨，也不允许挤掉已确认的前哨站轨。
        if (incoming_outpost &&
            t.lifecycle == TrackLifecycle::Confirmed &&
            t.dominant_class == ArmorClass::Outpost) {
            continue;
        }
        if (!victim || victim_key(t) < victim_key(tracks_[*victim])) {
            victim = i;
        }
    }
    if (!victim) return false;
    tracks_.erase(tracks_.begin() + static_cast<std::ptrdiff_t>(*victim));
    return true;
}

TrackSummary TrackPool::summarize(const ManagedTrack& track) {
    TrackSummary out;
    out.id = track.id;
    out.lifecycle = track.lifecycle;
    out.armor_class = track.dominant_class;
    out.phase_locked = track.tracker.phase_locked();
    out.active_hypotheses = track.tracker.hypothesis_count();
    out.hit_frames = track.hit_frames;
    out.consecutive_hits = track.consecutive_hits;
    out.missed_frames = track.missed_frames;
    out.age_s = track.age_s;
    out.coast_s = track.coast_s;
    out.last_update_ns = track.last_update_ns;
    out.last_update_utc = track.last_update_utc;
    out.quality_ema = track.quality_ema;
    out.mean_nis = track.mean_nis;
    if (track.tracker.initialized()) {
        const auto& active = track.tracker.active_tracker();
        out.center = active.center();
        out.velocity = active.velocity();
    }
    out.matched_this_frame = track.matched_this_frame;
    out.initialized_this_frame = track.initialized_this_frame;
    out.class_switched = track.class_switched;
    out.matches = track.last_matches;
    return out;
}

const TargetTracker* TrackPool::find_tracker(std::uint64_t track_id) const {
    for (const auto& t : tracks_) {
        if (t.id == track_id) return &t.tracker;
    }
    return nullptr;
}

std::vector<PriorTrackerEntry> TrackPool::prior_entries() const {
    std::vector<PriorTrackerEntry> entries;
    entries.reserve(tracks_.size());
    for (const auto& t : tracks_) {
        if (t.lifecycle == TrackLifecycle::Tentative || !t.tracker.initialized()) continue;
        entries.push_back({&t.tracker.active_tracker(), t.dominant_class});
    }
    return entries;
}

TrackPoolStep TrackPool::step(const std::vector<PlateMeasurement>& observations,
                              const std::optional<cv::Vec3d>& camera_origin,
                              double dt,
                              std::uint64_t frame_ns,
                              std::uint64_t frame_utc_ns,
                              std::optional<std::uint64_t> primary_track_id) {
    TrackPoolStep result;
    const double safe_dt = (std::isfinite(dt) && dt > 0.0) ? dt : 0.0;

    // 1) 超时轨通常直接删除。未锁相前哨站在换板漏检后，首个恢复帧可能刚好
    // 跨过超时边界。仅对已脱离主锁的轨给这一次重关联机会，不能延长滑行。
    std::size_t fresh_count = 0;
    {
        std::vector<ManagedTrack> fresh, recovery;
        fresh.reserve(tracks_.size());
        for (auto& t : tracks_) {
            const bool expired = t.coast_s + safe_dt > timeout_for(t) + kEps;
            const bool can_recover = t.dominant_class == ArmorClass::Outpost &&
                !t.tracker.phase_locked() && t.id != primary_track_id && t.missed_frames > 0 &&
                safe_dt <= config_.tentative_timeout_s && camera_origin && !observations.empty();
            if (expired && !can_recover) {
                ++result.expired;
                continue;
            }
            t.matched_this_frame = false;
            t.initialized_this_frame = false;
            t.class_switched = false;
            t.last_matches.clear();
            (expired ? recovery : fresh).push_back(std::move(t));
        }
        fresh_count = fresh.size();
        for (auto& t : recovery) fresh.push_back(std::move(t));
        tracks_ = std::move(fresh);
    }

    // 2) 全局互斥“观测 -> Track”归属分配（排列无关，禁止单块板更新多条轨）。
    std::vector<std::vector<std::size_t>> assigned_obs(tracks_.size());
    std::vector<bool> obs_claimed(observations.size(), false);

    if (camera_origin && !tracks_.empty() && !observations.empty()) {
        for (std::size_t j = 0; j < observations.size(); ++j) {
            const auto& obs = observations[j];
            if (!is_valid_target_class(obs.armor_class)) continue;

            std::optional<std::size_t> best_track;
            double best_cost = std::numeric_limits<double>::infinity();
            for (std::size_t i = 0; i < tracks_.size(); ++i) {
                // 只使用存活轨未认领、明确分类且有方向的当前观测。仍走全部几何门控、
                // 联合关联和 EKF 更新，未真正命中则由步骤 3 的原超时检查删除。
                if (i == fresh_count && (best_track || obs.armor_class != ArmorClass::Outpost ||
                                         (!obs.rotation && !obs.yaw))) break;
                const auto& track = tracks_[i];
                const auto raw_cost = track.tracker.match_cost(
                    obs, *camera_origin, safe_dt, config_.max_match_position_error_m);
                if (!raw_cost) continue;

                double adjusted = *raw_cost;
                if (track.lifecycle == TrackLifecycle::Confirmed) {
                    adjusted -= config_.confirmed_cost_bonus;
                }
                if (primary_track_id && track.id == *primary_track_id) {
                    adjusted -= config_.primary_cost_bonus;
                }
                const bool better = !best_track ||
                    adjusted < best_cost - 1e-9 ||
                    (std::abs(adjusted - best_cost) <= 1e-9 &&
                     track.id < tracks_[*best_track].id);
                if (better) {
                    best_track = i;
                    best_cost = adjusted;
                }
            }
            if (best_track) {
                ++result.assigned;
                assigned_obs[*best_track].push_back(j);
                obs_claimed[j] = true;
            }
        }
    }

    // 3) 各条 Track 独立执行预测、联合更新与生命周期推进；被内部拒绝的观测退回未认领池。
    std::vector<ManagedTrack> survivors;
    survivors.reserve(tracks_.size());
    for (std::size_t i = 0; i < tracks_.size(); ++i) {
        auto& track = tracks_[i];
        std::vector<PlateMeasurement> slice;
        slice.reserve(assigned_obs[i].size());
        for (const std::size_t orig_idx : assigned_obs[i]) {
            slice.push_back(observations[orig_idx]);
        }

        const auto step_out = track.tracker.step(slice, camera_origin, safe_dt);
        if (step_out.reset_reason || !track.tracker.initialized()) {
            if (step_out.reset_reason) {
                result.divergence_reasons.push_back(step_out.reset_reason);
            }
            // 轨发散时把原本分给它的观测退回未认领池，允许立刻起新轨重捕。
            for (const std::size_t orig_idx : assigned_obs[i]) {
                obs_claimed[orig_idx] = false;
            }
            ++result.expired;
            continue;
        }

        // 将本轨实际消费的观测下标映射回原始观测下标，未消费的观测退回未认领池。
        std::vector<bool> slice_used(slice.size(), false);
        track.last_matches.clear();
        track.last_matches.reserve(step_out.matches.size());
        double matched_quality_sum = 0.0;
        for (const auto& m : step_out.matches) {
            if (m.observation < slice.size()) {
                slice_used[m.observation] = true;
                const std::size_t orig_idx = assigned_obs[i][m.observation];
                track.last_matches.push_back({orig_idx, m.slot});
                matched_quality_sum += observation_quality_score(observations[orig_idx]);
            }
        }
        for (std::size_t k = 0; k < slice.size(); ++k) {
            if (!slice_used[k]) {
                obs_claimed[assigned_obs[i][k]] = false;
            }
        }

        track.age_s += safe_dt;
        track.dominant_class = track.tracker.locked_class();
        track.class_switched = step_out.class_switched;
        if (std::isfinite(step_out.mean_nis)) {
            track.mean_nis = step_out.mean_nis;
        }

        if (!track.last_matches.empty()) {
            if (i >= fresh_count) ++result.recovered;
            track.matched_this_frame = true;
            ++track.hit_frames;
            ++track.consecutive_hits;
            track.missed_frames = 0;
            track.coast_s = 0.0;
            track.last_update_ns = frame_ns;
            track.last_update_utc = frame_utc_ns;
            const double frame_q = matched_quality_sum / static_cast<double>(track.last_matches.size());
            track.quality_ema = (track.hit_frames == 1)
                ? frame_q
                : (0.7 * track.quality_ema + 0.3 * frame_q);
            result.total_associated += track.last_matches.size();

            if (track.lifecycle == TrackLifecycle::Tentative) {
                const bool outpost_ready = (track.dominant_class == ArmorClass::Outpost) &&
                                           (track.hit_frames >= config_.confirm_hits);
                if (track.consecutive_hits >= config_.confirm_hits || outpost_ready) {
                    track.lifecycle = TrackLifecycle::Confirmed;
                }
            } else {
                track.lifecycle = TrackLifecycle::Confirmed;
            }
        } else {
            track.matched_this_frame = false;
            track.consecutive_hits = 0;
            ++track.missed_frames;
            track.coast_s += safe_dt;
            if (track.coast_s > timeout_for(track) + kEps) {
                ++result.expired;
                continue;
            }
            if (track.lifecycle == TrackLifecycle::Confirmed) {
                track.lifecycle = TrackLifecycle::Coasting;
            }
        }

        survivors.push_back(std::move(track));
    }
    tracks_ = std::move(survivors);

    // 4) 未认领观测按排列无关全序聚类起新轨（Tentative）。
    if (camera_origin && !observations.empty()) {
        // 在起轨（可能触发 tracks_ push_back 扩容或 erase 淘汰）前按值快照在锁主轨及已锁相保活前哨站轨的可见预测板心，
        // 即使 DecisionEngine 因换板超过 0.20s 暂时进入 LOST 清空了 primary_track_id，也能抑制同位旁路重轨。
        std::vector<cv::Vec3d> protected_outpost_visible_plates;
        std::vector<std::pair<ArmorClass, cv::Vec3d>> protected_default_visible_plates;
        const double outpost_min_view_cos = outpost_association_config_
            ? outpost_association_config_->min_view_cosine
            : association_config_.min_view_cosine;
        if (config_.same_plate_spawn_suppress_distance_m > 0.0) {
            for (const auto& t : tracks_) {
                const bool is_primary = primary_track_id && t.id == *primary_track_id;
                if (t.lifecycle == TrackLifecycle::Tentative || !t.tracker.initialized()) continue;
                if (t.dominant_class == ArmorClass::Outpost &&
                    (is_primary || t.tracker.phase_locked())) {
                    for (const auto& plate : t.tracker.active_tracker().plates()) {
                        const cv::Vec3d view = *camera_origin - plate.center;
                        const double view_norm = cv::norm(view);
                        if (!std::isfinite(view_norm) || view_norm <= 1e-6) continue;
                        if (plate.outward_normal().dot(view) < outpost_min_view_cos * view_norm) continue;
                        protected_outpost_visible_plates.push_back(plate.center);
                    }
                } else if (config_.protect_default_primary &&
                           is_primary && t.dominant_class != ArmorClass::Outpost) {
                    for (const auto& plate : t.tracker.active_tracker().plates()) {
                        const cv::Vec3d view = *camera_origin - plate.center;
                        const double view_norm = cv::norm(view);
                        if (!std::isfinite(view_norm) || view_norm <= 1e-6) continue;
                        if (plate.outward_normal().dot(view) < association_config_.min_view_cosine * view_norm) continue;
                        protected_default_visible_plates.emplace_back(t.dominant_class, plate.center);
                    }
                }
            }
        }

        std::vector<std::size_t> unclaimed;
        unclaimed.reserve(observations.size());
        for (std::size_t j = 0; j < observations.size(); ++j) {
            if (obs_claimed[j]) continue;
            const auto& obs = observations[j];
            if (!is_valid_target_class(obs.armor_class)) continue;
            if (!obs.rotation.has_value() && !obs.yaw) continue;
            // 逐观测前置过滤：抑制距受保护主轨可见预测板心 <= 门限的同位同类观测，
            // 其余超门限候选照常参与聚类与起轨，避免同 0.70 m 簇内远候选被连带跳过。
            if (obs.armor_class == ArmorClass::Outpost && !protected_outpost_visible_plates.empty()) {
                const bool near_protected_plate = std::any_of(
                    protected_outpost_visible_plates.begin(), protected_outpost_visible_plates.end(),
                    [&](const cv::Vec3d& plate_center) {
                        return cv::norm(obs.center - plate_center) <= config_.same_plate_spawn_suppress_distance_m;
                    });
                if (near_protected_plate) continue;
            }
            if (obs.armor_class != ArmorClass::Outpost && !protected_default_visible_plates.empty()) {
                const bool near_protected_plate = std::any_of(
                    protected_default_visible_plates.begin(), protected_default_visible_plates.end(),
                    [&](const auto& entry) {
                        const bool compatible = entry.first == ArmorClass::Unknown ||
                                                obs.armor_class == ArmorClass::Unknown ||
                                                entry.first == obs.armor_class;
                        return compatible &&
                               cv::norm(obs.center - entry.second) <= config_.same_plate_spawn_suppress_distance_m;
                    });
                if (near_protected_plate) continue;
            }
            unclaimed.push_back(j);
        }
        std::sort(unclaimed.begin(), unclaimed.end(), [&](std::size_t a, std::size_t b) {
            return spawn_rank_key(observations[a]) > spawn_rank_key(observations[b]);
        });

        std::vector<bool> clustered(observations.size(), false);
        for (const std::size_t seed_idx : unclaimed) {
            if (clustered[seed_idx]) continue;
            const auto& seed_obs = observations[seed_idx];
            std::vector<std::size_t> cluster_orig{seed_idx};
            clustered[seed_idx] = true;
            for (const std::size_t cand_idx : unclaimed) {
                if (clustered[cand_idx]) continue;
                const auto& cand_obs = observations[cand_idx];
                if (cand_obs.armor_class != seed_obs.armor_class) continue;
                if (cv::norm(cand_obs.center - seed_obs.center) <= config_.spawn_cluster_distance_m) {
                    cluster_orig.push_back(cand_idx);
                    clustered[cand_idx] = true;
                }
            }

            if (!try_evict_for(seed_obs.armor_class, primary_track_id)) {
                continue;
            }

            std::vector<PlateMeasurement> cluster_obs;
            cluster_obs.reserve(cluster_orig.size());
            for (const std::size_t orig_idx : cluster_orig) {
                cluster_obs.push_back(observations[orig_idx]);
            }

            ManagedTrack created{next_id_++,
                                 TargetTracker(default_config_, outpost_config_,
                                               association_config_, outpost_association_config_)};
            const auto init_step = created.tracker.step(cluster_obs, camera_origin, safe_dt);
            if (!init_step.initialized_this_frame || !created.tracker.initialized()) {
                continue;
            }

            created.dominant_class = created.tracker.locked_class();
            created.lifecycle = (config_.confirm_hits <= 1)
                ? TrackLifecycle::Confirmed
                : TrackLifecycle::Tentative;
            created.hit_frames = 1;
            created.consecutive_hits = 1;
            created.last_update_ns = frame_ns;
            created.last_update_utc = frame_utc_ns;
            created.matched_this_frame = true;
            created.initialized_this_frame = true;
            created.mean_nis = init_step.mean_nis;

            double q_sum = 0.0;
            for (const auto& m : init_step.matches) {
                if (m.observation < cluster_orig.size()) {
                    const std::size_t orig_idx = cluster_orig[m.observation];
                    created.last_matches.push_back({orig_idx, m.slot});
                    q_sum += observation_quality_score(observations[orig_idx]);
                }
            }
            created.quality_ema = created.last_matches.empty()
                ? observation_quality_score(seed_obs)
                : q_sum / static_cast<double>(created.last_matches.size());
            result.total_associated += created.last_matches.size();
            ++result.spawned;
            tracks_.push_back(std::move(created));
        }
    }

    // 5) 同位重轨去重：连续 duplicate_merge_frames 帧中心距离 <= duplicate_merge_distance_m 时裁剪弱轨。
    std::set<std::pair<std::uint64_t, std::uint64_t>> active_pairs;
    std::set<std::uint64_t> prune_ids;
    if (config_.duplicate_merge_distance_m > 0.0 && tracks_.size() >= 2) {
        for (std::size_t i = 0; i < tracks_.size(); ++i) {
            if (!tracks_[i].tracker.initialized()) continue;
            const cv::Vec3d ci = tracks_[i].tracker.active_tracker().center();
            for (std::size_t j = i + 1; j < tracks_.size(); ++j) {
                if (!tracks_[j].tracker.initialized()) continue;
                const cv::Vec3d cj = tracks_[j].tracker.active_tracker().center();
                if (cv::norm(ci - cj) <= config_.duplicate_merge_distance_m) {
                    const auto key = std::minmax(tracks_[i].id, tracks_[j].id);
                    active_pairs.insert(key);
                    const std::size_t count = ++overlap_counts_[key];
                    if (count >= config_.duplicate_merge_frames) {
                        const bool i_stronger = stronger_track(tracks_[i], tracks_[j], primary_track_id);
                        prune_ids.insert(i_stronger ? tracks_[j].id : tracks_[i].id);
                    }
                }
            }
        }
    }
    for (auto it = overlap_counts_.begin(); it != overlap_counts_.end();) {
        if (!active_pairs.contains(it->first) ||
            prune_ids.contains(it->first.first) ||
            prune_ids.contains(it->first.second)) {
            it = overlap_counts_.erase(it);
        } else {
            ++it;
        }
    }
    if (!prune_ids.empty()) {
        std::vector<ManagedTrack> kept;
        kept.reserve(tracks_.size());
        for (auto& t : tracks_) {
            if (prune_ids.contains(t.id)) {
                ++result.merged;
            } else {
                kept.push_back(std::move(t));
            }
        }
        tracks_ = std::move(kept);
    }

    // 汇总所有存活 Track（按 id 升序输出，保证稳定确定性顺序）。
    std::sort(tracks_.begin(), tracks_.end(), [](const ManagedTrack& a, const ManagedTrack& b) {
        return a.id < b.id;
    });
    result.tracks.reserve(tracks_.size());
    for (const auto& t : tracks_) {
        result.tracks.push_back(summarize(t));
    }
    return result;
}

}  // namespace ekf
