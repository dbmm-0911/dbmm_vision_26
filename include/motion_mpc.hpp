#pragma once

#include <Eigen/Cholesky>
#include <opencv2/core.hpp>
#include <span>
#include <vector>
#include <limits>

namespace ekf {

template<int Axes>
struct MotionState {
    static_assert(Axes == 2 || Axes == 3);
    cv::Vec<double, Axes> position{};  // m
    cv::Vec<double, Axes> velocity{};  // m/s
};

struct MotionMpcConfig {
    int horizon = 20;
    double dt = 0.05;
    double max_speed = 2.0;          // 每轴 m/s
    double max_acceleration = 3.0;   // 每轴 m/s²
    double position_weight = 10.0;
    double velocity_weight = 1.0;
    double acceleration_weight = 0.1;
    int max_iterations = 300;
    double tolerance = 1e-5;
};

template<int Axes>
struct MotionLimits {
    cv::Vec<double, Axes> max_speed;
    cv::Vec<double, Axes> max_acceleration;
    cv::Vec<double, Axes> min_position = cv::Vec<double, Axes>::all(-std::numeric_limits<double>::infinity());
    cv::Vec<double, Axes> max_position = cv::Vec<double, Axes>::all(std::numeric_limits<double>::infinity());
};

template<int Axes>
struct MotionPlan {
    cv::Vec<double, Axes> acceleration;           // 本周期执行的加速度
    std::vector<MotionState<Axes>> predicted;   // 从下一步开始
    int iterations;
    bool converged;
    double primal_residual = 0;
    double dual_residual = 0;
    double solve_ms = 0;
};

template<int Axes>
class MotionMpc {
public:
    explicit MotionMpc(MotionMpcConfig config = {});
    MotionMpc(MotionMpcConfig config, MotionLimits<Axes> limits);
    // reference 对应未来 1..horizon 步。初速度须在每轴限速内。
    MotionPlan<Axes> solve(const MotionState<Axes>& current,
                           std::span<const MotionState<Axes>> reference) const;

private:
    MotionMpcConfig config_;
    MotionLimits<Axes> limits_;
    bool bounded_position_ = false;
    Eigen::MatrixXd position_map_, constraints_;
    Eigen::LLT<Eigen::MatrixXd> factor_, free_factor_;
};

}  // namespace ekf
