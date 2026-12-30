#include "outpost/phase_tracker.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace ekf::outpost {
namespace {

constexpr std::size_t kPhaseRejectFrames = 5;
constexpr double kHypothesisNisHysteresis = 0.15;   // 未锁相平分时仅靠 avg_nis 切换假设的迟滞阈值

bool better_hypothesis(const std::size_t a_obs, const std::size_t a_frames,
                       const unsigned a_slots, const std::size_t a_missed, const double a_nis,
                       const std::size_t b_obs, const std::size_t b_frames,
                       const unsigned b_slots, const std::size_t b_missed, const double b_nis,
                       const double nis_margin = 0.0) {
    if (a_frames != b_frames) return a_frames > b_frames;
    if (a_obs != b_obs) return a_obs > b_obs;
    if (a_slots != b_slots) return a_slots > b_slots;
    if (a_missed != b_missed) return a_missed < b_missed;
    return a_nis + nis_margin < b_nis;
}

}  // namespace

bool PhaseTracker::has_asymmetric_heights(const TrackerConfig& config) {
    if (config.slots.size() < 2) return false;
    const double base = config.slots.front().height_offset;
    for (std::size_t i = 1; i < config.slots.size(); ++i) {
        if (std::abs(config.slots[i].height_offset - base) > 1e-3) {
            return true;
        }
    }
    return false;
}

std::size_t PhaseTracker::best_hypothesis_index() const {
    if (empty()) throw std::logic_error("No active phase hypothesis");
    std::size_t best = 0;
    if (preferred_initial_slot_) {
        for (std::size_t i = 0; i < hypotheses_.size(); ++i) {
            if (hypotheses_[i].initial_slot == *preferred_initial_slot_) {
                best = i;
                break;
            }
        }
    }
    for (std::size_t i = 0; i < hypotheses_.size(); ++i) {
        if (i == best) continue;
        const auto& a = hypotheses_[i];
        const auto& b = hypotheses_[best];
        const double a_nis = a.matched_frames ? a.avg_nis_sum / static_cast<double>(a.matched_frames)
                                              : std::numeric_limits<double>::infinity();
        const double b_nis = b.matched_frames ? b.avg_nis_sum / static_cast<double>(b.matched_frames)
                                              : std::numeric_limits<double>::infinity();
        const double nis_margin = (preferred_initial_slot_ && b.initial_slot == *preferred_initial_slot_)
            ? kHypothesisNisHysteresis : 0.0;
        if (better_hypothesis(a.matched_observations, a.matched_frames,
                              std::popcount(a.seen_slots_mask), a.unmatched_while_other_matched, a_nis,
                              b.matched_observations, b.matched_frames,
                              std::popcount(b.seen_slots_mask), b.unmatched_while_other_matched, b_nis,
                              nis_margin)) {
            best = i;
        }
    }
    return best;
}

void PhaseTracker::prune_hypotheses(bool any_matched) {
    if (hypotheses_.size() <= 1 || !any_matched) return;

    const std::size_t best_idx = best_hypothesis_index();
    const std::size_t best_frames = hypotheses_[best_idx].matched_frames;
    const std::size_t best_obs = hypotheses_[best_idx].matched_observations;

    std::vector<Hypothesis> survivors;
    survivors.reserve(hypotheses_.size());
    for (std::size_t i = 0; i < hypotheses_.size(); ++i) {
        auto& h = hypotheses_[i];
        if (!h.matched_last_frame) {
            ++h.unmatched_while_other_matched;
        }
        const bool keep_as_best = (i == best_idx);
        const bool failed_repeatedly = h.unmatched_while_other_matched >= kPhaseRejectFrames;
        const bool lagging_frames = best_frames >= h.matched_frames + kPhaseRejectFrames;
        const bool lagging_obs = best_obs >= h.matched_observations + 2 * kPhaseRejectFrames;
        if (keep_as_best || (!failed_repeatedly && !lagging_frames && !lagging_obs)) {
            survivors.push_back(std::move(h));
        }
    }
    hypotheses_ = std::move(survivors);
}

void PhaseTracker::reset() {
    hypotheses_.clear();
    preferred_initial_slot_.reset();
}

const PhaseTracker::Hypothesis& PhaseTracker::select_for_frame() {
    const auto& selected = best();
    preferred_initial_slot_ = selected.initial_slot;
    return selected;
}

RobotTracker PhaseTracker::control_tracker() const {
    const auto& best = hypotheses_[best_hypothesis_index()];
    if (size() == 1) return best.tracker;
    // 错高相位尚未唯一确认时，保留原始槽位编号但仅允许瞄准当前已观测单板。
    return best.tracker.single_slot_view(best.last_slot);
}

void PhaseTracker::initialize(const TrackerConfig& profile, const PlateAssociation& association,
                              const std::vector<PlateMeasurement>& filtered,
                              std::span<const std::size_t> orig_indices, std::size_t seed_filtered_index,
                              const std::optional<cv::Vec3d>& camera_origin) {
    const bool multi_phase = has_asymmetric_heights(profile);
    const std::size_t count = multi_phase ? profile.slots.size() : 1;

    hypotheses_.clear();
    for (std::size_t k = 0; k < count; ++k) {
        const std::size_t init_slot = multi_phase ? k : profile.initial_slot;
        Hypothesis h{.tracker = RobotTracker(profile), .initial_slot = init_slot,
                     .last_slot = init_slot, .last_matches = {}};
        // 显式指定由统一排序规则选出的唯一 seed，避免 RobotTracker 内部按另一套规则替换种子。
        const auto seed = h.tracker.initialize(filtered, init_slot, seed_filtered_index);
        if (!seed) continue;

        h.last_slot = seed->slot;
        h.matched_frames = 1;
        h.matched_observations = 1;
        h.matched_last_frame = true;
        h.seen_slots_mask = (1U << seed->slot);
        h.last_matches.push_back({orig_indices[seed->observation], seed->slot});

        if (camera_origin && filtered.size() > 1) {
            const auto pred = h.tracker.plates();
            const auto extra = association.match(h.tracker, filtered, pred, *camera_origin, seed);
            if (!extra.empty()) {
                const auto joint = h.tracker.joint_observation(filtered, pred, extra);
                const double nis = mahalanobis_squared(joint.innovation, joint.covariance);
                if (h.tracker.update(joint)) {
                    h.matched_observations += extra.size();
                    h.avg_nis_sum += nis / static_cast<double>(std::max<Eigen::Index>(1, joint.innovation.size()));
                    for (const auto& m : extra) {
                        h.seen_slots_mask |= (1U << m.slot);
                        h.last_matches.push_back({orig_indices[m.observation], m.slot});
                    }
                }
            }
        }
        hypotheses_.push_back(std::move(h));
    }

    if (empty()) return;
    preferred_initial_slot_.reset();
}

PhaseTracker::Update PhaseTracker::advance(const PlateAssociation& association,
                                            const std::vector<PlateMeasurement>& filtered,
                                            std::span<const std::size_t> orig_indices,
                                            const std::optional<cv::Vec3d>& camera_origin, double dt) {
    bool any_matched = false;
    const char* last_divergence = nullptr;
    std::vector<Hypothesis> alive;
    alive.reserve(hypotheses_.size());

    for (auto& h : hypotheses_) {
        h.tracker.predict(dt);
        h.matched_last_frame = false;
        h.last_matches.clear();

        if (camera_origin && !filtered.empty()) {
            const auto pred = h.tracker.plates();
            const auto matches = association.match(h.tracker, filtered, pred, *camera_origin);
            if (!matches.empty()) {
                const auto joint = h.tracker.joint_observation(filtered, pred, matches);
                const double nis = mahalanobis_squared(joint.innovation, joint.covariance);
                if (h.tracker.update(joint)) {
                    h.matched_last_frame = true;
                    ++h.matched_frames;
                    h.matched_observations += matches.size();
                    h.unmatched_while_other_matched = 0;
                    h.avg_nis_sum += nis / static_cast<double>(std::max<Eigen::Index>(1, joint.innovation.size()));
                    h.last_slot = matches.front().slot;
                    for (const auto& m : matches) {
                        h.seen_slots_mask |= (1U << m.slot);
                        h.last_matches.push_back({orig_indices[m.observation], m.slot});
                    }
                    any_matched = true;
                }
            }
        }

        const char* divergence = h.tracker.reset_if_divergent(filtered, h.matched_last_frame, dt);
        if (divergence) {
            last_divergence = divergence;
            continue;
        }
        alive.push_back(std::move(h));
    }

    hypotheses_ = std::move(alive);
    if (empty()) return {any_matched, last_divergence ? last_divergence : "diverged"};
    prune_hypotheses(any_matched);
    return {any_matched, nullptr};
}

}  // namespace ekf::outpost
