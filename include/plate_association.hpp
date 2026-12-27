#pragma once

#include "robot_tracker.hpp"

namespace ekf {

struct AssociationConfig {
    // 下标为联合观测维数减 3，覆盖单块仅有位置到四块均有完整姿态的情况。
    std::array<double, 4 * kPlatePoseSize - kPositionSize + 1> chi_square_limits;
    double yaw_gate;
    double min_view_cosine;
    double unmatched_observation_cost;
    double unmatched_slot_cost;
    double min_single_likelihood_ratio;
};

/// 用几何约束和观测不确定性将检测结果分配到预测槽位。
class PlateAssociation {
public:
    explicit PlateAssociation(AssociationConfig config);
    const AssociationConfig& config() const { return config_; }

    /// seed 标记已用于初始化的观测及其槽位，两者均不参与本次分配。
    std::vector<PlateMatch> match(const RobotTracker& tracker,
                                  const std::vector<PlateMeasurement>& observations,
                                  std::span<const PredictedPlate> prediction,
                                  const cv::Vec3d& camera_origin,
                                  std::optional<PlateMatch> seed = std::nullopt) const;

private:
    AssociationConfig config_;
};

}  // namespace ekf
