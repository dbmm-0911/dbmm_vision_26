#pragma once

#include "plate_association.hpp"

#include <utility>

namespace ekf::outpost {

// 无专项模型时，类别仍参与仲裁，但使用默认模型及其关联门限。
class Profile {
public:
    Profile(std::optional<TrackerConfig> config, AssociationConfig association)
        : config_(std::move(config)), association_(association) {}
    bool applies(ArmorClass cls) const { return cls == ArmorClass::Outpost && config_.has_value(); }
    const TrackerConfig& config() const { return config_.value(); }
    const PlateAssociation& association() const { return association_; }

private:
    std::optional<TrackerConfig> config_;
    PlateAssociation association_;
};

// 错高槽位需要并行裁决。等高模型仅走同一更新路径的一条假设。
class PhaseTracker {
public:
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

    struct Update {
        bool any_matched;
        const char* divergence;
    };

    static bool has_asymmetric_heights(const TrackerConfig& config);
    void reset();
    bool empty() const { return hypotheses_.empty(); }
    std::size_t size() const { return hypotheses_.size(); }
    std::span<const Hypothesis> hypotheses() const { return hypotheses_; }
    // 下列三个访问函数在空状态抛出 std::logic_error。
    const Hypothesis& best() const { return hypotheses_[best_hypothesis_index()]; }
    const Hypothesis& select_for_frame();
    RobotTracker control_tracker() const;

    void initialize(const TrackerConfig& profile, const PlateAssociation& association,
                    const std::vector<PlateMeasurement>& filtered,
                    std::span<const std::size_t> orig_indices, std::size_t seed_filtered_index,
                    const std::optional<cv::Vec3d>& camera_origin);
    Update advance(const PlateAssociation& association, const std::vector<PlateMeasurement>& filtered,
                   std::span<const std::size_t> orig_indices,
                   const std::optional<cv::Vec3d>& camera_origin, double dt);

private:
    std::size_t best_hypothesis_index() const;
    void prune_hypotheses(bool any_matched);
    std::optional<std::size_t> preferred_initial_slot_;
    std::vector<Hypothesis> hypotheses_;
};

}  // namespace ekf::outpost
