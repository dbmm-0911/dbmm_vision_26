#include "yuntai_pose_receive.hpp"

#include <bit>
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <utility>

#include <poll.h>
#include <unistd.h>

namespace io {
namespace {

std::uint64_t steady_ns(Hi229Serial::Clock::time_point time) {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(time.time_since_epoch()).count());
}

float float_le(const std::uint8_t* p) {
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
    const auto bits = std::uint32_t(p[0]) | (std::uint32_t(p[1]) << 8) |
                      (std::uint32_t(p[2]) << 16) | (std::uint32_t(p[3]) << 24);
    return std::bit_cast<float>(bits);
}

std::optional<Hi229Pose> decode(const std::uint8_t* frame) {
    if (float_le(frame) != Hi229Pose::head) return std::nullopt;
    const std::span data(frame + 4, Hi229Pose::frame_size - 8);
    const auto received_sum = float_le(frame + 44);
    std::uint8_t sum = 170;

    std::array<float, 10> fields;
    const auto* payload = data.data();
    for (auto& field : fields) {
        field = float_le(payload);
        if (!std::isfinite(field)) return std::nullopt;
        payload += 4;
    }
    // vofa.c: sum += (uint8_t)send_data[i], i=0..9；时间戳不参与。
    // 实车固件将负值按 0 计入校验。非负值截断后取低 8 位。
    for (std::size_t i = 0; i < 9; ++i) {
        if (fields[i] < 0.0f) continue;
        const int value = static_cast<int>(std::fmod(std::trunc(fields[i]), 256.0f));
        sum = static_cast<std::uint8_t>(static_cast<int>(sum) + value);
    }
    if (!std::isfinite(received_sum) || float(sum) != received_sum)
        return std::nullopt;
    // 反馈帧中的三组测量值均按 pitch、roll、yaw 排列。
    return Hi229Pose{
        .olj_pitch = fields[0], .olj_yaw = fields[2], .olj_roll = fields[1],
        .jsd_pitch = fields[3], .jsd_yaw = fields[5], .jsd_roll = fields[4],
        .a_pitch = fields[6], .a_yaw = fields[8], .a_roll = fields[7],
        .timestamp = fields[9]};
}

}  // namespace

std::array<double, 4> Hi229Pose::orientation_wxyz() const {
    // 下位机抬头为负。绕 +Y 负旋转会将 +X 视线抬向 +Z，MPC 提取的仰角为正。
    constexpr double half_rad = std::numbers::pi / 360.0;
    const double pitch = olj_pitch * half_rad;
    const double yaw = olj_yaw * half_rad;
    const double roll = olj_roll * half_rad;
    const double cp = std::cos(pitch), sp = std::sin(pitch);
    const double cy = std::cos(yaw), sy = std::sin(yaw);
    const double cr = std::cos(roll), sr = std::sin(roll);
    return {cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy};
}

Hi229Serial::Hi229Serial(const Hi229SerialConfig& config)
    : Hi229Serial(std::make_shared<SerialPort>(config.device, config.baud, SerialPort::Mode::Receive),
                  config.buffer_capacity) {}

Hi229Serial::Hi229Serial(std::shared_ptr<SerialPort> port, std::size_t buffer_capacity)
    : history_(buffer_capacity), port_(std::move(port)) {
    if (!port_ || history_.empty()) throw std::invalid_argument("Invalid receive port or buffer capacity");
    worker_ = std::jthread([this](std::stop_token stop) { receive(stop); });
}

void Hi229Serial::receive(std::stop_token stop) {
    while (!stop.stop_requested()) {
        auto session = port_->acquire();
        if (!session) {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            continue;
        }
        {
            const std::lock_guard lock(mutex_);
            session_ = session;
        }
        receive_session(stop, session);
        if (stop.stop_requested()) return;
        port_->disconnect(session);
        {
            const std::lock_guard lock(mutex_);
            if (written_) previous_segment_end_ns_ = history_[(written_ - 1) % history_.size()].received_ns;
            written_ = consumed_ = segment_start_ = 0;
            ++reset_count_;
            recovering_ = true;
            session_.reset();
            ++disconnects_;
        }
        changed_.notify_all();
    }
}

void Hi229Serial::receive_session(std::stop_token stop, const SerialPort::Handle& session) {
    // 每次解析后只保留不足一帧的尾部。缓冲属于当前串口，串口间不会拼帧。
    constexpr auto frame_size = Hi229Pose::frame_size;
    std::array<std::uint8_t, 512 + frame_size - 1> buffer;
    std::size_t used = 0;
    pollfd port{session->fd, POLLIN, 0};
    while (!stop.stop_requested() && port_->current(session)) {
        const int ready = ::poll(&port, 1, 20);
        if (ready == 0 || (ready < 0 && errno == EINTR)) continue;
        if (ready < 0 || (port.revents & (POLLERR | POLLHUP | POLLNVAL)) || !(port.revents & POLLIN)) break;

        const auto n = ::read(port.fd, buffer.data() + used, buffer.size() - used);
        if (n < 0 && (errno == EINTR || errno == EAGAIN)) continue;
        if (n <= 0) break;
        // 同一次 read 补齐的所有帧共用本次收包时间。
        const auto received_ns = steady_ns(Clock::now());
        std::array<Hi229Pose, buffer.size() / frame_size> batch;
        std::size_t count = 0;
        used += static_cast<std::size_t>(n);
        auto* cursor = buffer.data();
        auto* end = cursor + used;
        while (static_cast<std::size_t>(end - cursor) >= frame_size) {
            if (auto pose = decode(cursor)) {
                batch[count++] = *pose;
                cursor += frame_size;
            } else {
                ++cursor;  // 非法帧内可能已经出现下一个帧头。
            }
        }
        if (count) publish(std::span(batch).first(count), received_ns);
        used = static_cast<std::size_t>(end - cursor);
        if (used) std::memmove(buffer.data(), cursor, used);
    }
}

// 同一次 read 的末帧作为锚点。用设备时间差恢复批内间距，
// 跨批取低延迟的时钟偏移，允许偏移以 500 ppm 速度向上漂移。
void Hi229Serial::publish(std::span<Hi229Pose> batch, std::uint64_t received_ns) {
    const std::lock_guard lock(mutex_);
    if (!port_->current(session_.lock())) return;
    constexpr double ns_per_ms = 1e6;
    constexpr double reset_ns = 250e6;
    const auto* previous = written_ ? &history_[(written_-1) % history_.size()] : nullptr;
    // float32 毫秒没有约定回绕模数。回退或时间跳变时切段，不猜测设备位宽。
    // 同批可能包含多个重启点，只有最后一段能用本次收包时间锚定。
    std::size_t start = 0;
    for (std::size_t i = 0; i < batch.size(); ++i) {
        batch[i].received_ns = received_ns;
        const auto* prior = i ? &batch[i - 1] : previous;
        if (!prior) continue;
        const double delta = (double(batch[i].timestamp) - prior->timestamp) * ns_per_ms;
        const double elapsed = i ? 0.0 : double(received_ns - prior->synchronized_ns);
        if (delta < 0 || delta >= reset_ns || std::abs(delta - elapsed) >= reset_ns ||
            (double(batch[i].timestamp) - batch[start].timestamp) * ns_per_ms >= reset_ns) {
            if (delta < 0) ++regression_count_;
            ++reset_count_;
            recovering_ = true;
            segment_start_ = written_ + i;
            // 按批末反推的新段起点可能早于上批收包，不能让旧查询命中新段。
            if (previous) previous_segment_end_ns_ = previous->received_ns;
            start = i;
            previous = nullptr;
        }
    }
    const auto segment = batch.subspan(start);
    const auto floor = previous ? previous->synchronized_ns : 0;
    const auto base = previous ? previous->timestamp : segment.front().timestamp;
    const double dt = (double(segment.back().timestamp) - base) * ns_per_ms;
    auto anchor = received_ns;
    if (previous) {
        // float32 精度不足时相邻时间戳可以相同，不用重复样本刷新映射时间。
        anchor = floor + std::min(received_ns - floor, std::uint64_t(std::llround(dt * 1.0005)));
    }
    for (auto& pose : segment) {
        const double lag = (double(segment.back().timestamp) - pose.timestamp) * ns_per_ms;
        pose.synchronized_ns = anchor - std::min(anchor - floor, std::uint64_t(std::llround(lag)));
    }
    if (dt > 0 && anchor > (previous ? floor : segment.front().synchronized_ns))
        recovering_ = false;
    for (const auto& pose : batch) {
        history_[written_++ % history_.size()] = pose;
        if (written_ - consumed_ > history_.size()) ++consumed_;
    }
    changed_.notify_all();
}

bool Hi229Serial::read_pose(Hi229Pose& pose, int timeout_ms) {
    std::unique_lock lock(mutex_);
    if (timeout_ms < 0 && disconnects_ && session_.expired()) return false;
    const auto ready = [this, epoch = disconnects_] { return written_ != consumed_ || disconnects_ != epoch; };
    if (timeout_ms < 0) {
        changed_.wait(lock, ready);
    } else if (timeout_ms > 0) {
        changed_.wait_for(lock, std::chrono::milliseconds(timeout_ms), ready);
    }
    if (consumed_ == written_ || !port_->current(session_.lock())) return false;
    pose = history_[consumed_++ % history_.size()];
    return true;
}

std::optional<Hi229Pose> Hi229Serial::pose_at(Clock::time_point capture,
                                              std::chrono::nanoseconds max_age) const {
    const auto pair = bracket_at(capture, max_age);
    return pair ? std::optional{pair->before} : std::nullopt;
}

std::optional<Hi229Serial::Bracket> Hi229Serial::bracket_at(
    Clock::time_point capture, std::chrono::nanoseconds max_age,
    Diagnostics* diagnostics) const {
    const auto capture_ns = steady_ns(capture);
    const auto max_age_ns = static_cast<std::uint64_t>(max_age.count());
    const std::lock_guard lock(mutex_);
    const bool connected = port_->current(session_.lock());
    const auto retained = std::min<std::uint64_t>(written_ - segment_start_, history_.size());
    if (diagnostics) {
        *diagnostics = {reset_count_, regression_count_, std::nullopt};
        if (connected && written_) diagnostics->latest = history_[(written_ - 1) % history_.size()];
        if (connected && !recovering_ && retained) {
            const auto oldest = history_[(written_ - retained) % history_.size()].synchronized_ns;
            diagnostics->history_count = retained;
            diagnostics->oldest_mapped_ns = oldest;
            diagnostics->oldest_age_ns = static_cast<std::int64_t>(capture_ns) - static_cast<std::int64_t>(oldest);
            diagnostics->history_span_ns = diagnostics->latest->synchronized_ns - oldest;
        }
    }
    if (!connected || recovering_ || capture <= Clock::time_point{} || capture_ns <= previous_segment_end_ns_ ||
        max_age < std::chrono::nanoseconds::zero()) return std::nullopt;
    std::optional<Hi229Pose> after;
    for (std::uint64_t i = 1; i <= retained; ++i) {
        const auto& sample = history_[(written_ - i) % history_.size()];
        if (sample.synchronized_ns > capture_ns) {
            if (sample.synchronized_ns - capture_ns <= max_age_ns) after = sample;
            continue;
        }
        if (capture_ns - sample.synchronized_ns > max_age_ns) break;
        // 不跨设备时间回退、重启或过大的采样间隔插值。
        if (after && (sample.synchronized_ns == capture_ns ||
                      after->timestamp <= sample.timestamp ||
                      after->timestamp - sample.timestamp >= 250 ||
                      after->synchronized_ns - sample.synchronized_ns > max_age_ns))
            after.reset();
        return Bracket{sample, after};
    }
    return std::nullopt;
}

}  // namespace io
