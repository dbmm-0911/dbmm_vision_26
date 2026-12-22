#include "yuntai_pose_send.hpp"

#include <bit>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <limits>
#include <span>
#include <stdexcept>
#include <utility>

#include <poll.h>
#include <unistd.h>

namespace io {
namespace {

void put_float_le(std::uint8_t* p, float angle) {
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
    const auto value = std::bit_cast<std::uint32_t>(angle);
    for (int i = 0; i < 4; ++i)
        p[i] = static_cast<std::uint8_t>(value >> (8 * i));
}

std::array<std::uint8_t, send_pose::frame_size> encode(const send_pose& pose) {
    std::array<std::uint8_t, send_pose::frame_size> frame;
    frame[0] = pose.head;
    put_float_le(frame.data() + 1, pose.olj_pitch);
    put_float_le(frame.data() + 5, pose.olj_yaw);
    frame.back() = yuntai_checksum(std::span(frame).subspan<1, 8>());
    return frame;
}

}  // namespace

YuntaiPoseSender::YuntaiPoseSender(const YuntaiPoseSenderConfig& config)
    : YuntaiPoseSender(std::make_shared<SerialPort>(config.device, config.baud, SerialPort::Mode::Send),
                       config.buffer_capacity) {}

YuntaiPoseSender::YuntaiPoseSender(std::shared_ptr<SerialPort> port, std::size_t buffer_capacity)
    : queue_(buffer_capacity), port_(std::move(port)) {
    if (!port_ || queue_.empty()) throw std::invalid_argument("Invalid send port or buffer capacity");
    worker_ = std::jthread([this](std::stop_token stop) { transmit(stop); });
}

YuntaiPoseSender::~YuntaiPoseSender() {
    // 正常退出时尽量送完，串口阻塞时由 jthread 请求停止并等待工作线程退出。
    (void)flush(100);
}

bool YuntaiPoseSender::send(const send_pose& pose) {
    if (!std::isfinite(pose.olj_pitch) || !std::isfinite(pose.olj_yaw)) return false;
    const auto frame = encode(pose);
    {
        const std::lock_guard lock(mutex_);
        const auto session = port_->acquire();
        if (!session) return false;
        if (queued_session_.lock() != session) {
            dropped_ += count_;
            count_ = 0;
            queued_session_ = session;
            failed_ = false;
        }
        queue_[(first_ + count_) % queue_.size()] = frame;
        if (count_ == queue_.size()) {
            first_ = (first_ + 1) % queue_.size();
            ++dropped_;
        } else {
            ++count_;
        }
    }
    changed_.notify_all();
    return true;
}

void YuntaiPoseSender::discard_pending() {
    {
        const std::lock_guard lock(mutex_);
        count_ = 0;
    }
    changed_.notify_all();
}

std::uint64_t YuntaiPoseSender::dropped_frames() const {
    const std::lock_guard lock(mutex_);
    return dropped_;
}

bool YuntaiPoseSender::flush(int timeout_ms) {
    std::unique_lock lock(mutex_);
    const auto done = [this] { return failed_ || (count_ == 0 && !writing_); };
    if (timeout_ms < 0)
        changed_.wait(lock, done);
    else if (!changed_.wait_for(lock, std::chrono::milliseconds(timeout_ms), done))
        return false;
    return !failed_;
}

void YuntaiPoseSender::transmit(std::stop_token stop) {
    SerialPort::Handle session;
    Frame frame;
    std::span<const std::uint8_t> remaining;
    while (!stop.stop_requested()) {
        if (remaining.empty()) {
            std::unique_lock lock(mutex_);
            session.reset();
            if (!changed_.wait(lock, stop, [this] { return count_ > 0; })) return;
            session = queued_session_.lock();
        }

        auto fail = [&] {
            if (session) port_->disconnect(session);
            const std::lock_guard lock(mutex_);
            if (writing_) ++dropped_;
            writing_ = false;
            remaining = {};
            if (session == queued_session_.lock()) {
                dropped_ += count_;
                count_ = 0;
                failed_ = true;
            }
            changed_.notify_all();
        };
        if (!port_->current(session)) { fail(); continue; }
        pollfd port{session->fd, POLLOUT, 0};
        const int ready = ::poll(&port, 1, 20);
        if (ready == 0 || (ready < 0 && errno == EINTR)) continue;
        if (ready < 0 || (port.revents & (POLLERR | POLLHUP | POLLNVAL))) {
            fail();
            continue;
        }
        if (!(port.revents & POLLOUT)) continue;

        if (remaining.empty()) {
            const std::lock_guard lock(mutex_);
            if (!count_ || session != queued_session_.lock()) continue;  // poll 等待期间可能已取消跟随。
            // 可写时仅发送最新命令；已开始的短写仍保持完整。
            frame = queue_[(first_ + count_ - 1) % queue_.size()];
            dropped_ += count_ - 1;
            first_ = (first_ + count_) % queue_.size();
            count_ = 0;
            writing_ = true;
            remaining = frame;
        }

        // 已经取出的帧独立保存。短写时只续写剩余字节，不能切换到下一帧。
        const auto n = ::write(port.fd, remaining.data(), remaining.size());
        if (n < 0 && (errno == EINTR || errno == EAGAIN)) continue;
        if (n <= 0) { fail(); continue; }
        remaining = remaining.subspan(static_cast<std::size_t>(n));
        if (remaining.empty()) {
            {
                const std::lock_guard lock(mutex_);
                writing_ = false;
            }
            changed_.notify_all();
        }
    }
    {
        const std::lock_guard lock(mutex_);
        failed_ = true;
    }
    changed_.notify_all();
}

}  // namespace io
