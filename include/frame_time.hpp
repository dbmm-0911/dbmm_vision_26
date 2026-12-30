#pragma once

#include <chrono>

namespace imca {

using Clock = std::chrono::steady_clock;
using Seconds = std::chrono::duration<double>;

// 单调时钟仅用于帧间隔、同步及录像索引，不与 UTC 混算。
inline auto steady_nanoseconds(Clock::time_point time) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(time.time_since_epoch()).count();
}

inline double milliseconds(Clock::time_point start, Clock::time_point end = Clock::now()) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

}  // namespace imca
