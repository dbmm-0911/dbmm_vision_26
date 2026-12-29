#pragma once

#include "armor_class.hpp"
#include "plate_association.hpp"
#include "robot_tracker.hpp"
#include "target_tracker.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <utility>
#include <vector>

namespace ekf {

enum class TrackLifecycle {
    Tentative,  // 新生待确认，防止单帧误检/误分类干扰抢锁
    Confirmed,  // 已确认，具备参与决策竞争资格
    Coasting    // 短时失配滑行，仅靠 EKF 预测外推
};

inline const char* track_lifecycle_name(TrackLifecycle lifecycle) {
    switch (lifecycle) {
        case TrackLifecycle::Tentative: return "tentative";
        case TrackLifecycle::Confirmed: return "confirmed";
        case TrackLifecycle::Coasting: return "coasting";
    }
    return "tentative";
}

struct TrackPoolConfig {
    std::size_t max_tracks = 4;               // 池容量上限（低算力 CPU 上最多 4 条 EKF 轨）
    std::size_t confirm_hits = 3;             // 转为 Confirmed 所需命中帧数
    double tentative_timeout_s = 0.12;        // 待确认轨无命中超时（秒）
    double coast_timeout_s = 0.20;            // 普通车辆已确认轨最大遮挡滑行时长（秒）
    double outpost_coast_timeout_s = 0.50;    // 前哨站轨池保活时长（秒，仅用于跨换板盲区保活，不放宽云台停控红线）
    double max_match_position_error_m = 0.45; // 跨轨归属单板 3D 距离硬门限（米）
    double spawn_cluster_distance_m = 0.70;   // 未认领同类观测聚类起轨间距上限（米）
    double same_plate_spawn_suppress_distance_m = 0.25; // 距在锁主轨可见预测板心小于此距离时抑制同位新建竞品轨（米）
    double duplicate_merge_distance_m = 0.22; // 同位重轨判重间距上限（米）
    std::size_t duplicate_merge_frames = 2;   // 连续重轨帧数达到后裁剪弱轨
    double confirmed_cost_bonus = 1.5;        // 观测归属时给予已确认轨的代价优先量
    double primary_cost_bonus = 0.5;          // 观测归属时给予当前主锁轨的代价优先量
    bool protect_default_primary = false;     // 是否将同位防重轨与主轨合并保护同时开放给普通四板车主轨
};

struct PriorTrackerEntry {
    const RobotTracker* tracker = nullptr;
    ArmorClass armor_class = ArmorClass::Unknown;
};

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
