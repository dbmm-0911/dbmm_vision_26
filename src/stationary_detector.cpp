#include "stationary_detector.hpp"

#include <opencv2/calib3d.hpp>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace ekf {
namespace {
bool positive(double x) { return std::isfinite(x) && x > 0; }
bool finite(cv::Vec3d p) { return std::isfinite(p[0]) && std::isfinite(p[1]) && std::isfinite(p[2]); }
}

StationaryDetector::StationaryDetector(StationaryConfig config, cv::Vec3d noise)
    : config_(config), observation_stddev_(noise) {
    const auto& c = config_;
    if (!positive(c.window_seconds) || !std::isfinite(c.enter_seconds) || c.enter_seconds < 0 ||
        !positive(c.max_gap_seconds) || !positive(c.enter_speed) || !positive(c.exit_speed) ||
        c.enter_speed >= c.exit_speed || !positive(c.enter_displacement) ||
        !positive(c.exit_displacement) || c.enter_displacement >= c.exit_displacement ||
        !positive(c.recent_seconds) || c.recent_seconds >= c.window_seconds ||
        !positive(c.exit_seconds) || !positive(c.enter_angular_speed) ||
        !positive(c.exit_angular_speed) || c.enter_angular_speed >= c.exit_angular_speed ||
        !positive(c.max_normalized_scatter) || !positive(c.velocity_stddev) ||
        !positive(c.acceleration_stddev) || !positive(c.constraint_interval) ||
        !positive(noise[0]) || !positive(noise[1]) || !positive(noise[2]))
        throw std::invalid_argument("Invalid stationary detector configuration");
}

void StationaryDetector::reset() {
    for (auto& samples : samples_) samples.clear();
    anchors_ = {};
    stable_since_.reset();
    moving_since_.reset();
    last_observation_.reset();
    stationary_ = false;
    observed_speed_ = 0;
}

void StationaryDetector::advance(double seconds) {
    if (!std::isfinite(seconds) || seconds < 0) throw std::invalid_argument("Invalid detector time");
    if (last_observation_ && (seconds < *last_observation_ || seconds-*last_observation_ > config_.max_gap_seconds)) reset();
}

std::optional<StationaryDetector::Motion> StationaryDetector::motion(const std::deque<Sample>& samples) const {
    if (samples.size() < 8 || samples.back().time-samples.front().time < 0.9*config_.window_seconds)
        return std::nullopt;
    double mean_time = 0;
    cv::Vec3d mean{}, early{}, late{}, recent{};
    int early_count = 0, late_count = 0, recent_count = 0;
    const double span = samples.back().time-samples.front().time;
    for (const auto& s : samples) {
        mean_time += s.time;
        mean += s.position;
        if (s.time <= samples.front().time+span/3) { early += s.position; ++early_count; }
        if (s.time >= samples.back().time-span/3) { late += s.position; ++late_count; }
        if (s.time >= samples.back().time-config_.recent_seconds) { recent += s.position; ++recent_count; }
    }
    mean_time /= samples.size();
    mean *= 1.0/samples.size();
    double tt = 0;
    cv::Vec3d slope{};
    for (const auto& s : samples) {
        const double t = s.time-mean_time;
        tt += t*t;
        slope += (s.position-mean)*t;
    }
    slope *= 1/tt;
    double scatter = 0;
    for (const auto& s : samples) {
        const auto residual = s.position-mean-slope*(s.time-mean_time);
        for (int j = 0; j < 3; ++j) scatter += std::pow(residual[j]/observation_stddev_[j],2);
    }
    double angular_speed = 0;
    // 在首个旋转的切空间内拟合角速度，避免端点差分放大姿态噪声。
    if (samples.front().rotation) {
        cv::Vec3d rotation_slope{};
        int count = 0;
        for (const auto& s : samples) {
            if (!s.rotation) continue;
            cv::Vec3d vector;
            cv::Rodrigues(*s.rotation*samples.front().rotation->t(),vector);
            rotation_slope += vector*(s.time-mean_time);
            ++count;
        }
        if (count == static_cast<int>(samples.size())) angular_speed = cv::norm(rotation_slope)/tt;
    }
    return Motion{cv::norm(slope),cv::norm(late*(1.0/late_count)-early*(1.0/early_count)),
                  angular_speed,std::sqrt(scatter/(3*samples.size())),mean,recent*(1.0/recent_count)};
}

bool StationaryDetector::observe(double seconds, std::span<const StationaryMeasurement> measurements) {
    advance(seconds);
    if (!config_.enabled) return false;
    if (measurements.empty()) { reset(); return false; }
    if (last_observation_ && seconds <= *last_observation_) return stationary_;
    bool anchored = false, full_window = false, stable = true, moving = false;
    std::array<std::optional<Motion>,4> motions;
    observed_speed_ = 0;
    for (const auto& m : measurements) {
        if (m.slot >= samples_.size() || !finite(m.position) ||
            (m.rotation && !cv::checkRange(cv::Mat(*m.rotation,false)))) {
            reset();
            return false;
        }
        auto& samples = samples_[m.slot];
        if (!samples.empty() && seconds-samples.back().time > config_.max_gap_seconds) samples.clear();
        samples.push_back({seconds,m.position,m.rotation});
        while (samples.size() > 4096 || seconds-samples.front().time > config_.window_seconds) samples.pop_front();
        motions[m.slot] = motion(samples);
        if (!motions[m.slot]) continue;
        const auto& fit = *motions[m.slot];
        full_window = true;
        observed_speed_ = std::max(observed_speed_,fit.speed);
        stable &= fit.speed <= config_.enter_speed && fit.displacement <= config_.enter_displacement &&
                  fit.angular_speed <= config_.enter_angular_speed && fit.scatter <= config_.max_normalized_scatter;
        moving |= fit.speed > config_.exit_speed || fit.angular_speed > config_.exit_angular_speed ||
                  fit.scatter > config_.max_normalized_scatter;
        if (anchors_[m.slot]) {
            anchored = true;
            moving |= cv::norm(fit.recent-*anchors_[m.slot]) > config_.exit_displacement;
        }
    }
    last_observation_ = seconds;
    if (stationary_) {
        // 槽位更换后不能用新板与旧板锚点比较，重新积累观测。
        if (!anchored) { stationary_ = false; anchors_ = {}; stable_since_.reset(); }
        else if (moving) {
            if (!moving_since_) moving_since_ = seconds;
            if (seconds-*moving_since_+1e-9 >= config_.exit_seconds) {
                stationary_ = false;
                anchors_ = {};
                stable_since_.reset();
            }
        } else moving_since_.reset();
    }
    if (!stationary_) {
        if (full_window && stable && !moving) {
            if (!stable_since_) stable_since_ = seconds;
            if (seconds-*stable_since_+1e-9 >= config_.enter_seconds) {
                stationary_ = true;
                moving_since_.reset();
                for (std::size_t slot = 0; slot < motions.size(); ++slot)
                    if (motions[slot]) anchors_[slot] = motions[slot]->mean;
            }
        } else stable_since_.reset();
    }
    return stationary_;
}

}  // namespace ekf
