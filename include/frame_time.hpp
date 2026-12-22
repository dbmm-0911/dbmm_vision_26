#pragma once

#include <chrono>

namespace imca {

using Clock = std::chrono::steady_clock;
using Seconds = std::chrono::duration<double>;

inline double milliseconds(Clock::time_point start, Clock::time_point end = Clock::now()) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

}  // namespace imca
