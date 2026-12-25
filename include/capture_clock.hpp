#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>

namespace ekf {

// MindVision uiTimeStamp 每 tick 为 100 us。用最早到达时间估计时钟偏移，
// 允许 500 ppm 漂移。映射结果作为相机主时间轴，保留固定采集延迟。
class CaptureClock {
public:
    using Clock = std::chrono::steady_clock;
    Clock::time_point map(std::uint32_t ticks, Clock::time_point arrival) {
        using namespace std::chrono;
        const std::uint32_t delta = ticks - last_ticks_; // 包括 uint32 回绕
        const auto elapsed = microseconds(std::int64_t(delta) * 100);
        auto mapped = arrival;
        if (ready_ && delta && abs(arrival - anchor_ - elapsed) < milliseconds(250))
            mapped = std::min(arrival, anchor_ + duration_cast<Clock::duration>(
                elapsed + nanoseconds(std::int64_t(delta) * 50)));
        last_ticks_ = ticks;
        ready_ = true;
        return anchor_ = mapped;
    }
private:
    bool ready_ = false;
    std::uint32_t last_ticks_ = 0;
    Clock::time_point anchor_{};
};

} // namespace ekf
