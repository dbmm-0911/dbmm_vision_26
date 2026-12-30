#pragma once

#include "armor_class.hpp"
#include "prior_tracker_entry.hpp"
#include "plate_association.hpp"
#include "robot_tracker.hpp"
#include "target_tracker.hpp"
#include "track_pool_config.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <utility>
#include <vector>

namespace ekf {

struct TrackSummary {
    std::uint64_t id = 0;
    TrackLifecycle lifecycle = TrackLifecycle::Tentative;
    ArmorClass armor_class = ArmorClass::Unknown;
    bool phase_locked = false;
    std::size_t active_hypotheses = 0;
    std::size_t hit_frames = 0;
    std::size_t consecutive_hits = 0;
    std::size_t missed_frames = 0;
    double age_s = 0.0;
    double coast_s = 0.0;
    std::uint64_t last_update_ns = 0;
    std::uint64_t last_update_utc = 0;
    double quality_ema = 0.0;
    double mean_nis = std::numeric_limits<double>::infinity();
    cv::Vec3d center{0.0, 0.0, 0.0};
    cv::Vec3d velocity{0.0, 0.0, 0.0};
    bool matched_this_frame = false;
    bool initialized_this_frame = false;
    bool class_switched = false;
    std::vector<PlateMatch> matches;  // observation 下标已映射回本帧原始观测数组
};

struct TrackPoolStep {
    std::vector<TrackSummary> tracks;
    std::size_t assigned = 0;  // 跨轨门控通过，尚未做轨内联合关联
    std::size_t recovered = 0; // 超时边界由本帧新观测重新关联的前哨站数
    std::size_t total_associated = 0;
    std::size_t spawned = 0;
    std::size_t expired = 0;
    std::size_t merged = 0;
    std::vector<const char*> divergence_reasons;
};

/// 轻量级多目标跟踪池：
/// - 每条 Track 独立持有 TargetTracker（含前哨站错高 3 假设锁相）；
/// - 采用排列无关的确定性互斥归属，禁止单块板更新多条轨、禁止异类互污；
/// - 通过 Tentative 确认期与同位重轨去重隔离干扰板与单帧误分类。
class TrackPool {
public:
    TrackPool(TrackerConfig default_config,
              std::optional<TrackerConfig> outpost_config,
              AssociationConfig association_config,
              TrackPoolConfig pool_config = {},
              std::optional<AssociationConfig> outpost_association_config = std::nullopt);

    void reset();
    const TrackPoolConfig& config() const { return config_; }
    std::size_t size() const { return tracks_.size(); }

    TrackPoolStep step(const std::vector<PlateMeasurement>& observations,
                       const std::optional<cv::Vec3d>& camera_origin,
                       double dt,
                       std::uint64_t frame_ns,
                       std::uint64_t frame_utc_ns,
                       std::optional<std::uint64_t> primary_track_id = std::nullopt);

    const TargetTracker* find_tracker(std::uint64_t track_id) const;
    /// 返回所有已确认/滑行中目标的只读跟踪器及类别，供 ObservationPipeline 做按类隔离的 PnP 先验。
    std::vector<PriorTrackerEntry> prior_entries() const;

private:
    struct ManagedTrack {
        std::uint64_t id = 0;
        TargetTracker tracker;
        TrackLifecycle lifecycle = TrackLifecycle::Tentative;
        ArmorClass dominant_class = ArmorClass::Unknown;
        std::size_t hit_frames = 0;
        std::size_t consecutive_hits = 0;
        std::size_t missed_frames = 0;
        double age_s = 0.0;
        double coast_s = 0.0;
        std::uint64_t last_update_ns = 0;
        std::uint64_t last_update_utc = 0;
        double quality_ema = 0.0;
        double mean_nis = std::numeric_limits<double>::infinity();
        bool matched_this_frame = false;
        bool initialized_this_frame = false;
        bool class_switched = false;
        std::vector<PlateMatch> last_matches;
    };

    double timeout_for(const ManagedTrack& track) const;
    bool try_evict_for(ArmorClass incoming_class, std::optional<std::uint64_t> primary_track_id);
    bool stronger_track(const ManagedTrack& a, const ManagedTrack& b,
                        std::optional<std::uint64_t> primary_track_id) const;
    static TrackSummary summarize(const ManagedTrack& track);

    TrackerConfig default_config_;
    std::optional<TrackerConfig> outpost_config_;
    AssociationConfig association_config_;
    std::optional<AssociationConfig> outpost_association_config_;
    TrackPoolConfig config_;

    std::uint64_t next_id_ = 1;
    std::vector<ManagedTrack> tracks_;
    std::map<std::pair<std::uint64_t, std::uint64_t>, std::size_t> overlap_counts_;
};

}  // namespace ekf
