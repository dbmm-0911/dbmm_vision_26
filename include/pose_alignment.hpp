#pragma once

#include "yuntai_pose_receive.hpp"
#include <opencv2/core/quaternion.hpp>
#include <algorithm>

namespace ekf {

// 保留原始运动包用于诊断，只有姿态旋转对齐到图像。
struct AlignedOrientation {
    std::array<double, 4> rotation;
    std::uint64_t time_ns;
};

inline AlignedOrientation aligned_orientation(const io::Hi229Serial::Bracket& samples,
                                                 io::Hi229Serial::Clock::time_point capture) {
    const auto& a = samples.before;
    const std::uint64_t ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
        capture.time_since_epoch()).count();
    if (ns <= a.synchronized_ns) return {a.orientation_wxyz(), a.synchronized_ns};
    const auto age = ns - a.synchronized_ns;
    if (samples.after) {
        const auto& b = *samples.after;
        const double t = double(age) / (b.synchronized_ns - a.synchronized_ns);
        const auto q = [](const io::Hi229Pose& pose) {
            const auto v = pose.orientation_wxyz();
            return cv::Quatd(v[0], v[1], v[2], v[3]);
        };
        const auto r = cv::Quatd::slerp(q(a), q(b), t, cv::QUAT_ASSUME_UNIT);
        return {{r.w, r.x, r.y, r.z}, ns};
    }
    // 取图线程不等待下一包。用协议中的欧拉角速度短时外推，超过 5 ms 保持。
    const auto step = std::min<std::uint64_t>(5'000'000, age);
    const double dt = step * 1e-9;
    auto predicted = a;
    predicted.olj_pitch += a.jsd_pitch * dt;
    predicted.olj_yaw += a.jsd_yaw * dt;
    predicted.olj_roll += a.jsd_roll * dt;
    return {predicted.orientation_wxyz(), a.synchronized_ns + step};
}

} // namespace ekf
