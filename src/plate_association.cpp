// 模块：观测关联。在当前帧的观测与四个预测槽位之间寻找相容的一对一匹配。
#include "plate_association.hpp"

#include <Eigen/LU>
#include <algorithm>
#include <cmath>
#include <limits>

namespace ekf {
namespace {

constexpr double kImpossible = std::numeric_limits<double>::infinity();
using Costs = std::vector<std::vector<double>>;

std::vector<int> hungarian(const Costs& costs) {
    // 匈牙利算法逐行寻找增广路径，用行列势和松弛量维护最小代价分配。
    const int rows = static_cast<int>(costs.size());
    const int columns = static_cast<int>(costs[0].size());
    std::vector<double> row_potential(rows + 1);
    std::vector<double> column_potential(columns + 1);
    std::vector<int> column_owner(columns + 1), previous(columns + 1);
    for (int row = 1; row <= rows; ++row) {
        column_owner[0] = row;
        std::vector<double> slack(columns + 1, kImpossible);
        std::vector<bool> used(columns + 1);
        int column = 0;
        do {
            used[column] = true;
            const int current_row = column_owner[column];
            double delta = kImpossible;
            int next = 0;
            for (int j = 1; j <= columns; ++j) {
                if (used[j]) {
                    continue;
                }
                const double reduced = costs[current_row - 1][j - 1] -
                    row_potential[current_row] - column_potential[j];
                if (reduced < slack[j]) {
                    slack[j] = reduced;
                    previous[j] = column;
                }
                if (slack[j] < delta) {
                    delta = slack[j];
                    next = j;
                }
            }
            for (int j = 0; j <= columns; ++j) {
                if (used[j]) {
                    row_potential[column_owner[j]] += delta;
                    column_potential[j] -= delta;
                } else {
                    slack[j] -= delta;
                }
            }
            column = next;
        } while (column_owner[column] != 0);
        do {
            const int from = previous[column];
            column_owner[column] = column_owner[from];
            column = from;
        } while (column != 0);
    }

    std::vector<int> assignment(rows);
    for (int j = 1; j <= columns; ++j) {
        if (column_owner[j] != 0) {
            assignment[column_owner[j] - 1] = j - 1;
        }
    }
    return assignment;
}

}  // namespace

PlateAssociation::PlateAssociation(AssociationConfig config) : config_(config) {}

std::vector<PlateMatch> PlateAssociation::match(
    const RobotTracker& tracker, const std::vector<PlateMeasurement>& observations,
    std::span<const PredictedPlate> prediction, const cv::Vec3d& camera_origin,
    std::optional<PlateMatch> seed) const {
    if (observations.empty() || prediction.empty()) {
        return {};
    }

    // 先用可见性、偏航差和位置马氏距离限制候选。每行对应一个预测槽位。
    const int num_slots = static_cast<int>(prediction.size());
    const std::size_t n = observations.size();
    Costs costs(num_slots);
    const auto position_noise = tracker.measurement_noise(kPositionSize);
    for (int slot = 0; slot < num_slots; ++slot) {
        auto& row = costs[slot];
        row.assign(n + static_cast<std::size_t>(num_slots), kImpossible);
        row[n + static_cast<std::size_t>(slot)] = config_.unmatched_slot_cost;
        if (seed && seed->slot == static_cast<std::size_t>(slot)) {
            continue;
        }
        const auto& plate = prediction[slot];
        const cv::Vec3d normal = plate.outward_normal();
        const double horizontal = std::hypot(normal[0], normal[1]);
        const double plate_azimuth = std::atan2(normal[1], normal[0]);
        // 用外法向与板中心指向光心的夹角判断可见性。除以视线长度即可得到余弦。
        const cv::Vec3d view = camera_origin - plate.center;
        if (normal.dot(view) < config_.min_view_cosine * cv::norm(view)) {
            continue;
        }

        // 单板位置门限只使用位置雅可比的前三行。完整旋转留到联合检验中处理。
        const auto h = plate.jacobian.topRows<kPositionSize>();
        for (std::size_t i = 0; i < n; ++i) {
            if (seed && seed->observation == i) {
                continue;
            }
            // 两边的法向都能提供稳定方位角时才检查角差。将角差折回主值区间以处理跨 ±π 的情况。
            if (observations[i].yaw && horizontal > 1e-3 &&
                std::abs(wrap_angle(*observations[i].yaw - plate_azimuth)) > config_.yaw_gate) {
                continue;
            }
            auto noise = position_noise;
            if (observations[i].position_covariance)
                for (int r = 0; r < kPositionSize; ++r)
                    for (int c = 0; c < kPositionSize; ++c)
                        noise(r,c) = (*observations[i].position_covariance)(r,c);
            const auto covariance = tracker.covariance_for(h, noise);
            const cv::Vec3d residual = observations[i].center - plate.center;
            const double distance = mahalanobis_squared(Eigen::Vector3d(residual.val), covariance);
            if (distance <= config_.chi_square_limits[0]) {
                // 以所有观测均未匹配为基线。关联真实观测可扣除它的未匹配代价，
                // 槽位则可选各自的虚拟列，表示当前帧没有对应观测。
                row[i] = distance - config_.unmatched_observation_cost;
            }
        }
    }

    // 用联合创新协方差检验整组匹配，卡方阈值按联合观测的维数选取。
    const auto compatible = [&](const std::vector<PlateMatch>& matches) {
        if (matches.empty()) {
            return true;
        }
        const auto joint = tracker.joint_observation(observations, prediction, matches);
        return mahalanobis_squared(joint.innovation, joint.covariance) <=
            config_.chi_square_limits[joint.innovation.size() - kPositionSize];
    };
    const auto assignment = hungarian(costs);
    std::vector<PlateMatch> best;
    for (std::size_t slot = 0; slot < assignment.size(); ++slot) {
        const auto observation = static_cast<std::size_t>(assignment[slot]);
        if (observation < n) {
            best.push_back({observation, slot});
        }
    }

    if (!compatible(best)) {
        // 槽位数量不超过 4，初选组合检验失败时可做带代价下界的搜索。
        // 保留通过单项筛选的所有候选，用于重新组合。
        std::vector<std::vector<std::size_t>> choices(num_slots);
        std::vector<double> lower_bound(num_slots + 1);
        for (int slot = num_slots - 1; slot >= 0; --slot) {
            for (std::size_t col = 0; col < costs[slot].size(); ++col) {
                if (std::isfinite(costs[slot][col])) {
                    choices[slot].push_back(col);
                }
            }
            std::stable_sort(choices[slot].begin(), choices[slot].end(), [&](auto a, auto b) {
                return costs[slot][a] < costs[slot][b];
            });
            // 忽略观测占用冲突，累加剩余槽位各自的最低代价，得到可用于剪枝的乐观下界。
            lower_bound[slot] = lower_bound[slot + 1] + costs[slot][choices[slot].front()];
        }
        best.clear();
        double best_cost = num_slots * config_.unmatched_slot_cost;
        std::vector<PlateMatch> candidate;
        std::vector<bool> used(n);
        const auto search = [&](auto&& self, int slot, double cost) -> void {
            if (cost + lower_bound[slot] >= best_cost) {
                return;
            }
            if (slot == num_slots) {
                if (compatible(candidate)) {
                    best = candidate;
                    best_cost = cost;
                }
                return;
            }
            for (const auto observation : choices[slot]) {
                const double next_cost = cost + costs[slot][observation];
                if (observation >= n) {
                    self(self, slot + 1, next_cost);
                } else if (!used[observation]) {
                    used[observation] = true;
                    candidate.push_back({observation, static_cast<std::size_t>(slot)});
                    self(self, slot + 1, next_cost);
                    candidate.pop_back();
                    used[observation] = false;
                }
            }
        };
        search(search, 0, 0.0);
    }

    if (best.size() == 1) {
        // 只剩一个匹配时，比较同一观测分配给不同槽位的似然。
        // 在相同维数下计入协方差行列式，似然过于接近时放弃本次关联。
        const auto selected = best.front();
        const auto log_likelihood = [&](std::size_t slot) {
            const auto joint = tracker.joint_observation(observations, prediction,
                                                        {{selected.observation, slot}});
            return -0.5 * (mahalanobis_squared(joint.innovation, joint.covariance) +
                           std::log(joint.covariance.determinant()));
        };
        const double best_likelihood = log_likelihood(selected.slot);
        for (std::size_t slot = 0; slot < prediction.size(); ++slot) {
            if (slot != selected.slot && std::isfinite(costs[slot][selected.observation]) &&
                compatible({{selected.observation, slot}}) &&
                best_likelihood - log_likelihood(slot) <
                    std::log(config_.min_single_likelihood_ratio)) {
                return {};
            }
        }
    }
    return best;
}

}  // namespace ekf
