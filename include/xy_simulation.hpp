#pragma once
#include "xy_mpc.hpp"
#include <cstdint>
#include <deque>

namespace ekf {

// 二维虚拟点和绘图历史。预测折线仅在绘制面板时使用。
class XYSimulation {
public:
    struct Sample {
        double time;
        cv::Vec2d reference;
        cv::Vec2d position;
        double error;
    };
    void reset();
    void record(std::uint64_t timestamp_ns, cv::Vec2d center);
    cv::Mat panel(std::span<const cv::Vec2d> forecast = {}) const;
    const std::deque<Sample>& history() const { return history_; }

private:
    static constexpr std::uint64_t period_ns = 50'000'000;
    XYMpcConfig config_{.dt = period_ns * 1e-9};
    XYMpc controller_{config_};
    std::uint64_t previous_ns_ = 0, remainder_ns_ = 0, start_ns_ = 0;
    cv::Vec2d previous_{};
    XYState state_{};
    std::vector<XYState> future_ = std::vector<XYState>(config_.horizon);
    std::deque<Sample> history_;
    bool converged_ = false;
};
}  // namespace ekf
