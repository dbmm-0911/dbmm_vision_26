#pragma once

#include "armor_class.hpp"
#include "plate_association.hpp"
#include "robot_tracker.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <vector>

namespace ekf {

struct TargetTrackerStep {
    std::size_t associated = 0;
    std::vector<PlateMatch> matches;
    bool initialized_this_frame = false;
    bool phase_locked = false;
    bool class_switched = false;
    std::size_t active_hypotheses = 0;
    double mean_nis = std::numeric_limits<double>::infinity();
    const char* reset_reason = nullptr;
};

/// 根据检测到的装甲板类别选择对应 EKF 模型（四板车 / 错高三板前哨站），
/// 并在非对称错高槽位下通过多假设并行跟踪自动锁定低/中/高相位，支持运行中持续类别纠错。
class TargetTracker {
public:
    TargetTracker(TrackerConfig default_config,
                  std::optional<TrackerConfig> outpost_config,
                  AssociationConfig association_config,
                  std::optional<AssociationConfig> outpost_association_config = std::nullopt);

    void reset();

    bool initialized() const { return !hypotheses_.empty(); }
    bool phase_locked() const { return hypotheses_.size() == 1; }
    std::size_t hypothesis_count() const { return hypotheses_.size(); }
    ArmorClass locked_class() const { return locked_class_; }
    bool is_outpost() const { return locked_class_ == ArmorClass::Outpost && outpost_config_.has_value(); }

    /// 返回当前最优活动跟踪器（未初始化时返回一个未初始化的占位实例）。
    const RobotTracker& active_tracker() const;

    /// 返回供云台控制线程使用的跟踪器：锁相前仅保留当前可见单板，避免跨板跳向未确认的错高槽位；
    /// 锁相后返回完整多板模型以支持提前切板预测。
    RobotTracker control_tracker() const;

    /// 执行单帧预测、初始化或关联更新，并推进多假设相位裁决与类别纠错。
    TargetTrackerStep step(const std::vector<PlateMeasurement>& observations,
                           const std::optional<cv::Vec3d>& camera_origin,
                           double dt);

    /// 评估单条观测与当前全部活跃假设在预测 dt 后的最佳单板马氏距离平方（不修改内部状态）。
    /// 不满足类别兼容、可见性、偏航门控、物理距离上限或卡方门控时返回空。
    std::optional<double> match_cost(const PlateMeasurement& observation,
                                     const cv::Vec3d& camera_origin,
                                     double dt,
                                     double max_position_error_m) const;

    static bool has_asymmetric_heights(const TrackerConfig& config);

private:
    struct Hypothesis {
        RobotTracker tracker;
        std::size_t initial_slot = 0;
        std::size_t last_slot = 0;
        std::size_t matched_frames = 0;
        std::size_t matched_observations = 0;
        std::size_t unmatched_while_other_matched = 0;
        std::uint32_t seen_slots_mask = 0;
        double avg_nis_sum = 0.0;
        bool matched_last_frame = false;
        std::vector<PlateMatch> last_matches;
    };

    bool uses_outpost_profile(ArmorClass cls) const;
    const TrackerConfig& profile_for(ArmorClass cls) const;
    const PlateAssociation& association_for(ArmorClass cls) const;
    std::size_t best_hypothesis_index() const;
    void prune_hypotheses(bool any_matched);
    TargetTrackerStep initialize_from(const std::vector<PlateMeasurement>& observations,
                                      std::span<const std::size_t> allowed_indices,
                                      std::size_t seed_orig_index,
                                      const std::optional<cv::Vec3d>& camera_origin,
                                      ArmorClass target_class);

    TrackerConfig default_config_;
    std::optional<TrackerConfig> outpost_config_;
    PlateAssociation association_;
    PlateAssociation outpost_association_;
    RobotTracker idle_tracker_;

    ArmorClass locked_class_ = ArmorClass::Unknown;
    ArmorClass pending_class_ = ArmorClass::Unknown;
    std::size_t pending_class_frames_ = 0;
    std::optional<cv::Vec3d> pending_center_;
    std::optional<cv::Vec3d> pending_last_delta_;
    double pending_elapsed_s_ = 0.0;
    double pending_path_m_ = 0.0;
    double time_since_match_s_ = 0.0;
    std::optional<std::size_t> preferred_initial_slot_;
    std::vector<Hypothesis> hypotheses_;
};

}  // namespace ekf
