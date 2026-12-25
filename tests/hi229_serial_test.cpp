#include "yuntai_pose_receive.hpp"

#include <array>
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <numbers>
#include <span>
#include <stdexcept>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <unistd.h>

namespace {
using namespace std::chrono_literals;
using io::Hi229Pose;
using io::Hi229Serial;
using Clock = Hi229Serial::Clock;

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

class PseudoTerminal {
public:
    PseudoTerminal() {
        check(fd_ >= 0 && grantpt(fd_) == 0 && unlockpt(fd_) == 0, "create pseudo-terminal");
    }
    ~PseudoTerminal() { disconnect(); }
    void disconnect() {
        if (fd_ >= 0) ::close(fd_);
        fd_ = -1;
    }
    std::string device() const { return ptsname(fd_); }

    void send(std::span<const std::uint8_t> bytes) const {
        while (!bytes.empty()) {
            const auto n = ::write(fd_, bytes.data(), bytes.size());
            check(n > 0, "write pseudo-terminal");
            bytes = bytes.subspan(static_cast<std::size_t>(n));
        }
    }

private:
    int fd_ = posix_openpt(O_RDWR | O_NOCTTY | O_CLOEXEC);
};

// 独立列出线上字节，防止测试沿用解码器的字段布局或字节序错误。
std::array<std::uint8_t, Hi229Pose::frame_size> packet(float timestamp) {
    const auto bits = std::bit_cast<std::uint32_t>(timestamp);
    std::array<std::uint8_t, Hi229Pose::frame_size> result{0, 0, 0x2a, 0x43,
            0, 0, 0x80, 0x3f, 0, 0, 0x20, 0xc0, 0, 0, 0x50, 0x40,
            0, 0, 0x80, 0x40, 0, 0, 0xa0, 0x40, 0, 0, 0xc0, 0x40,
            0, 0, 0xe0, 0x40, 0, 0, 0x00, 0x41, 0, 0, 0x10, 0x41,
            std::uint8_t(bits), std::uint8_t(bits >> 8),
            std::uint8_t(bits >> 16), std::uint8_t(bits >> 24)};
    const auto sum = std::bit_cast<std::uint32_t>(211.0f);
    for (int i = 0; i < 4; ++i) result[44+i] = std::uint8_t(sum >> (8*i));
    return result;
}

void captured_frame() {
    // 新协议测试载荷，逐个验证全部 47 个拆分点。
    const auto frame = packet(83724.0f);
    PseudoTerminal port;
    Hi229Serial serial({port.device()});
    Hi229Pose pose;
    for (std::size_t i = 1; i < frame.size(); ++i) {
        port.send(std::span(frame).first(i));
        check(!serial.read_pose(pose, 2), "incomplete STM32 frame");
        port.send(std::span(frame).subspan(i));
        check(serial.read_pose(pose, 500) && pose.olj_pitch == 1.0f && pose.olj_yaw == -2.5f &&
              pose.olj_roll == 3.25f && pose.timestamp == 83724.0f, "STM32 frame mismatch");
    }
}

void framing() {
    PseudoTerminal a, b;
    Hi229Serial first({a.device()}), second({b.device()});
    Hi229Pose pose;
    pose.timestamp = 99;
    const auto frame = packet(123.5f);
    a.send(std::vector<std::uint8_t>(2048, 0x5a));
    a.send(std::span(frame).first(19));
    check(!first.read_pose(pose, 10) && pose.timestamp == 99, "half frame leaked or modified output");
    b.send(packet(10));
    check(second.read_pose(pose, 500) && pose.timestamp == 10, "ports shared partial data");

    std::vector<std::uint8_t> tail(frame.begin() + 19, frame.end());
    const auto following = packet(11);
    tail.insert(tail.end(), following.begin(), following.end());
    a.send(tail);
    check(first.read_pose(pose, 500), "fragmented frame missing");
    check(pose.head == 0xaa && pose.olj_pitch == 1 && pose.olj_yaw == -2.5f && pose.olj_roll == 3.25f &&
          pose.jsd_pitch == 4 && pose.jsd_yaw == 5 && pose.jsd_roll == 6 &&
          pose.a_pitch == 7 && pose.a_yaw == 8 && pose.a_roll == 9 &&
          pose.timestamp == 123.5f, "wire layout");
    check(first.read_pose(pose, 500) && pose.timestamp == 11, "second frame required another write");
    check(!first.read_pose(pose, 0), "duplicate frame");

    auto bad = packet(12);
    bad[38] = 0xc0;
    bad[39] = 0x7f;  // a_roll = NaN
    bad[46] = 0xc0;
    bad[47] = 0x7f;  // NaN checksum
    a.send(bad);
    a.send(packet(std::numeric_limits<float>::infinity()));
    bad = packet(12);
    bad[0] = 0xab;  // 帧头错误
    a.send(bad);
    bad = packet(12);
    bad.back() ^= 1;  // 校验和错误
    a.send(bad);
    a.send(packet(13));
    check(first.read_pose(pose, 500) && pose.timestamp == 13, "invalid frame published or sync lost");

    // 截断帧尾后必须逐字节恢复，并且不等待额外的帧。
    const auto truncated = packet(14);
    std::vector<std::uint8_t> stream(truncated.begin(), truncated.end() - 1);
    for (const auto& next : {packet(15), packet(16)})
        stream.insert(stream.end(), next.begin(), next.end());
    a.send(stream);
    check(first.read_pose(pose, 500) && pose.timestamp == 15, "lost alignment after truncated tail");
    check(first.read_pose(pose, 500) && pose.timestamp == 16, "missing frame after resync");
    a.disconnect();
    check(!first.read_pose(pose, -1), "disconnect did not wake reader");
}

void history() {
    PseudoTerminal port;
    Hi229Serial serial({port.device(), 115200, 3});
    Hi229Pose pose;
    const auto before = Clock::now();
    port.send(packet(987654.5f));
    check(serial.read_pose(pose, 500), "missing first sample");
    const auto capture = Clock::now();
    const Clock::time_point received{std::chrono::nanoseconds(pose.received_ns)};
    check(received >= before && received <= capture, "receive timestamp is not steady-clock nanoseconds");
    const auto exact = serial.pose_at(received, 0ns);
    check(exact && exact->received_ns == pose.received_ns && exact->timestamp == 987654.5f,
          "FIFO and history timestamps differ");
    check(!serial.pose_at(received - 1ns, 1s), "matched a sample one nanosecond in the future");
    check(serial.pose_at(received + 1ns, 1ns).has_value(), "rejected a sample at the age limit");
    check(!serial.pose_at(received + 2ns, 1ns), "ignored one nanosecond of excess age");
    check(!serial.pose_at(received, -1ns), "negative age limit accepted");
    port.send(packet(0));
    check(serial.read_pose(pose, 500) && pose.timestamp == 0, "device timestamp rollover");
    check(!serial.pose_at(before, 1s), "matched a future sample");
    const auto prior = serial.pose_at(capture, 1s);
    const auto reset = serial.bracket_at(capture, 1s);
    check(reset && !reset->after, "interpolation across device reset");
    check(prior && prior->timestamp == 987654.5f, "later sample replaced capture-time pose");
    check(!serial.pose_at(Clock::now() + 1s, 50ms), "stale sample reused");

    std::vector<std::uint8_t> burst;
    for (std::uint32_t i = 1; i <= 100; ++i) {
        const auto frame = packet(i);
        burst.insert(burst.end(), frame.begin(), frame.end());
    }
    port.send(burst);
    const auto deadline = Clock::now() + 1s;
    for (;;) {
        const auto latest = serial.pose_at(Clock::now(), 1s);
        if (latest && latest->timestamp == 100) break;
        check(Clock::now() < deadline, "burst not drained");
        std::this_thread::sleep_for(1ms);
    }
    check(!serial.pose_at(capture, 1s), "overwritten history returned");
    for (std::uint32_t i = 98; i <= 100; ++i)
        check(serial.read_pose(pose, 0) && pose.timestamp == i, "ring overflow or FIFO order");
    check(!serial.read_pose(pose, 0), "unbounded history");
}

void synchronized_history() {
    PseudoTerminal port;
    Hi229Serial serial({.device = port.device()});
    const auto a = packet(1000.5f), b = packet(1005.5f);
    std::vector<std::uint8_t> bytes(a.begin(), a.end());
    bytes.insert(bytes.end(), b.begin(), b.end());
    port.send(bytes);
    Hi229Pose first, last;
    check(serial.read_pose(first, 500) && serial.read_pose(last, 500), "missing timestamp batch");
    check(last.synchronized_ns - first.synchronized_ns == 5000000, "millisecond spacing lost");
    const Clock::time_point between{std::chrono::nanoseconds(last.synchronized_ns-1)};
    const auto pair = serial.bracket_at(between, 5ms);
    check(pair && pair->after && pair->before.timestamp == first.timestamp &&
          pair->after->timestamp == last.timestamp, "missing interpolation bracket");
    check(!serial.bracket_at(between, 4ms), "future-only match");
    const auto gap = serial.bracket_at(between - 2ms, 4ms);
    check(gap && !gap->after, "interpolation across oversized gap");
    const auto matched = serial.pose_at(between, 5ms);
    check(matched && matched->timestamp == first.timestamp, "wrong synchronized frame");
    check(!serial.pose_at(between, 4ms), "synchronized age ignored");
    port.send(packet(0));
    check(serial.read_pose(last, 500) && last.synchronized_ns == last.received_ns, "clock reset");
    std::this_thread::sleep_for(20ms);
    port.send(packet(5));
    check(serial.read_pose(first, 500) && first.synchronized_ns < first.received_ns &&
          first.synchronized_ns-last.synchronized_ns == 5002500, "delayed packet not compensated");
}

void orientation() {
    constexpr double s = std::numbers::sqrt2 / 2;
    const auto verify = [](Hi229Pose pose, std::array<double, 4> expected) {
        const auto actual = pose.orientation_wxyz();
        for (std::size_t i = 0; i < actual.size(); ++i)
            check(std::abs(actual[i] - expected[i]) < 1e-12, "Euler angle conversion");
    };
    verify({}, {1, 0, 0, 0});
    verify({-90, 0, 0}, {s, 0, -s, 0});
    verify({90, 0, 0}, {s, 0, s, 0});
    verify({0, 90, 0}, {s, 0, 0, s});
    verify({0, 0, 90}, {s, s, 0, 0});
    verify({-90, 90, 90}, {0, s, 0, s});
}
}  // namespace

int main() {
    try {
        captured_frame();
        framing();
        history();
        synchronized_history();
        orientation();
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
