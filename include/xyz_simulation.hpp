#pragma once

#include "xyz_mpc.hpp"
#include <cstdint>
#include <deque>

namespace ekf {

// 20 Hz 三维虚拟平台。以 EKF 未来位置和速度为参考，每次只执行 MPC 首步。
class XYZSimulation {
public:
    static constexpr int steps = 20;
    static constexpr double dt = 0.05;
    struct Sample {
        double time;
        XYZState reference;
        XYZState platform;
        double error;
    };

    void reset();
    // forecast 对应 timestamp_ns 之后 dt..steps*dt，空序列使用匀速参考。
    // 非有限输入清空历史；非递增时间戳忽略；超过一秒的间隔重新初始化。
    void record(std::uint64_t timestamp_ns, XYZState target,
                std::span<const XYZState> forecast = {});
    cv::Mat panel() const;
    const std::deque<Sample>& history() const { return history_; }
    const XYZPlan& plan() const { return plan_; }

private:
    static constexpr std::uint64_t period_ns = 50'000'000;
    XYZMpc controller_{XYZMpcConfig{.horizon=steps, .dt=dt}};
    XYZState previous_{}, state_{};
    std::uint64_t previous_ns_ = 0, remainder_ns_ = 0, start_ns_ = 0;
    std::deque<Sample> history_;
    std::vector<XYZState> forecast_;
    XYZPlan plan_{};
};

}  // namespace ekf
