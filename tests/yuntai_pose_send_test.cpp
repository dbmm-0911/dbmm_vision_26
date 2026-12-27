#include "yuntai_pose_send.hpp"
#include "yuntai_pose_receive.hpp"

#include <array>
#include <bit>
#include <chrono>
#include <iostream>
#include <filesystem>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>

#include <poll.h>
#include <pty.h>
#include <termios.h>
#include <unistd.h>

namespace {
using namespace std::chrono_literals;
static_assert(io::send_pose::frame_size == 10);
using Frame = std::array<std::uint8_t, io::send_pose::frame_size>;

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

struct Terminal {
    int master, slave;

    Terminal() {
        check(::openpty(&master, &slave, nullptr, nullptr, nullptr) == 0, "openpty");
    }
    ~Terminal() {
        if (master >= 0) ::close(master);
        ::close(slave);
    }
    std::string device() const { return ::ttyname(slave); }

    Frame receive() const {
        Frame bytes;
        std::span<std::uint8_t> remaining(bytes);
        pollfd port{master, POLLIN, 0};
        while (!remaining.empty()) {
            check(::poll(&port, 1, 500) == 1, "timed out reading frame");
            const auto n = ::read(master, remaining.data(), remaining.size());
            check(n > 0, "read frame");
            remaining = remaining.subspan(static_cast<std::size_t>(n));
        }
        return bytes;
    }

    float receive_yaw() const {
        const auto frame = receive();
        const auto bits = std::uint32_t(frame[5]) | (std::uint32_t(frame[6]) << 8) |
                          (std::uint32_t(frame[7]) << 16) | (std::uint32_t(frame[8]) << 24);
        return std::bit_cast<float>(bits);
    }
};

void wire_format() {
    Terminal port;
    io::YuntaiPoseSender sender({port.device()});
    termios tty{};
    check(::tcgetattr(port.slave, &tty) == 0, "tcgetattr");
    check(cfgetospeed(&tty) == B115200 && cfgetispeed(&tty) == B115200, "baud rate");
    check((tty.c_cflag & (CSIZE | PARENB | CSTOPB | CRTSCTS)) == CS8 &&
          !(tty.c_iflag & (IXON | IXOFF | IXANY)) && !(tty.c_oflag & OPOST), "raw 8N1");

    io::send_pose pose{.olj_pitch = 1.0f, .olj_yaw = -2.5f};
    check(sender.send(pose), "enqueue");
    check(sender.flush(500), "first frame flush");
    // 第二帧紧跟第一帧，载荷包含流控字符和换行符。
    check(sender.send({.olj_yaw = std::bit_cast<float>(0x3f130a11u)}), "enqueue second frame");
    pose.olj_yaw = std::numeric_limits<float>::infinity();
    check(!sender.send(pose), "infinity accepted");
    pose.olj_pitch = std::numeric_limits<float>::quiet_NaN();
    pose.olj_yaw = 0;
    check(!sender.send(pose), "NaN accepted");
    check(sender.flush(500), "flush");
    const Frame expected{0xaa, 0, 0, 0x80, 0x3f, 0, 0, 0x20, 0xc0, 0x49};
    check(port.receive() == expected, "wrong wire format");
    const Frame second{0xaa, 0, 0, 0, 0, 0x11, 0x0a, 0x13, 0x3f, 0x17};
    check(port.receive() == second, "wrong 10-byte frame boundary");
    pollfd input{port.master, POLLIN, 0};
    check(::poll(&input, 1, 0) == 0, "unexpected trailing data");
}

void backlog() {
    Terminal port;
    io::YuntaiPoseSender sender({port.device(), 115200, 3});
    // 在从端暂停输出，确定性地模拟串口繁忙，无需猜测内核缓冲的大小。
    check(::tcflow(port.slave, TCOOFF) == 0, "pause output");
    for (int i = 1; i <= 100; ++i)
        check(sender.send({.olj_yaw = static_cast<float>(i)}), "enqueue under backpressure");
    check(!sender.flush(10), "flush succeeded on paused port");
    check(sender.dropped_frames() == 97, "unexpected overflow count");
    check(::tcflow(port.slave, TCOON) == 0, "resume output");
    check(sender.flush(500), "resume flush");
    check(port.receive_yaw() == 100.0f, "latest command not selected");
    check(sender.dropped_frames() == 99, "coalesced count");
    check(sender.send({.olj_yaw = 101}) && sender.flush(-1), "reuse empty queue");
    check(port.receive_yaw() == 101, "missing last frame");
}

void reconnect() {
    Terminal first, second;
    char directory[] = "/tmp/imca-serial-XXXXXX";
    check(::mkdtemp(directory) != nullptr, "mkdtemp");
    const auto path = std::filesystem::path(directory) / "port";
    auto port = std::make_shared<io::SerialPort>(path.string(), 115200);
    io::Hi229Serial receiver(port, 8);
    io::YuntaiPoseSender sender(port, 8);
    check(!sender.send({}), "offline enqueue");
    auto connect = [&](Terminal& terminal) {
        std::filesystem::create_symlink(terminal.device(), path);
        for (int i=0; i<100 && !port->acquire(); ++i) std::this_thread::sleep_for(10ms);
        check(bool(port->acquire()), "reopen failed");
        std::array<std::uint8_t, io::Hi229Pose::frame_size> frame{0, 0, 0x2a, 0x43};
        frame[46] = 0x2a;  // checksum = 170.0f
        frame[47] = 0x43;
        check(::write(terminal.master, frame.data(), frame.size()) == ssize_t(frame.size()), "feedback write");
        io::Hi229Pose pose;
        check(receiver.read_pose(pose, 500), "feedback after reconnect");
        check(pose.synchronized_ns == pose.received_ns, "stale time anchor");
        io::Hi229Serial::Diagnostics diagnostics;
        const auto match = receiver.bracket_at(io::Hi229Serial::Clock::now(), 1s, &diagnostics);
        if (&terminal == &second) {
            check(!match && diagnostics.clock_reset_count == 1 &&
                  diagnostics.timestamp_regression_count == 0, "reconnect reused clock");
            frame[42] = 0x80;
            frame[43] = 0x3f;  // 1 ms
            check(::write(terminal.master, frame.data(), frame.size()) == ssize_t(frame.size()), "recovery write");
            check(receiver.read_pose(pose, 500) && receiver.pose_at(io::Hi229Serial::Clock::now(), 1s),
                  "reconnect recovery");
        } else {
            check(match && diagnostics.clock_reset_count == 0, "initial connection invalid");
        }
        std::filesystem::remove(path);
    };
    connect(first);
    check(::tcflow(first.slave, TCOOFF) == 0 && sender.send({.olj_yaw=10}), "block output");
    ::close(first.master);
    first.master = -1;
    check(!sender.flush(500), "disconnect ignored");
    check(!receiver.pose_at(io::Hi229Serial::Clock::now(), 1s), "stale history");
    connect(second);
    check(sender.send({.olj_yaw=20}) && sender.flush(500), "send after reopen");
    check(second.receive_yaw() == 20, "old command replayed");
    std::filesystem::remove(directory);
}

void duplex() {
    Terminal port;
    auto serial = std::make_shared<io::SerialPort>(port.device(), 115200);
    io::Hi229Serial receiver(serial, 64);
    io::YuntaiPoseSender sender(serial, 8);
    serial.reset();
    std::array<std::uint8_t, io::Hi229Pose::frame_size> feedback{0, 0, 0x2a, 0x43};
    feedback[42] = 0x88;  // timestamp = 17.0f
    feedback[43] = 0x41;
    feedback[46] = 0x2a;  // checksum = 170.0f，时间戳不参与
    feedback[47] = 0x43;
    check(::write(port.master, feedback.data(), feedback.size()) == ssize_t(feedback.size()), "write feedback");
    check(sender.send({.olj_yaw = 23}), "enqueue with receiver active");
    io::Hi229Pose pose;
    check(receiver.read_pose(pose, 500) && pose.timestamp == 17, "feedback lost during send");
    check(port.receive_yaw() == 23, "command lost during receive");

    check(::tcflow(port.slave, TCOOFF) == 0, "pause before cancel");
    check(sender.send({.olj_yaw = 24}) && !sender.flush(10), "expected queued command");
    sender.discard_pending();
    check(sender.flush(0), "cancel did not clear pending commands");
    check(::tcflow(port.slave, TCOON) == 0, "resume after cancel");
    check(sender.send({.olj_yaw = 25}) && sender.flush(500), "resume after cancel");
    check(port.receive_yaw() == 25, "stale command resumed after stop");
}

void shutdown() {
    Terminal port;
    try {
        io::YuntaiPoseSender invalid({port.device(), 115200, 0});
        throw std::runtime_error("accepted empty buffer");
    } catch (const std::invalid_argument&) {}
    {
        io::YuntaiPoseSender sender({port.device()});
        check(sender.send({.olj_yaw = 42}), "enqueue before shutdown");
    }
    check(port.receive_yaw() == 42, "shutdown lost pending frame");

    const auto start = std::chrono::steady_clock::now();
    {
        io::YuntaiPoseSender sender({port.device()});
        check(::tcflow(port.slave, TCOOFF) == 0, "pause output");
        check(sender.send({}), "enqueue before blocked shutdown");
    }
    check(std::chrono::steady_clock::now() - start < 1s, "blocked shutdown");

    io::YuntaiPoseSender sender({port.device()});
    check(::tcflow(port.slave, TCOOFF) == 0, "pause before disconnect");
    check(sender.send({}), "enqueue before disconnect");
    ::close(port.master);
    port.master = -1;
    check(!sender.flush(-1) && !sender.send({}), "disconnect was ignored");
}

}  // namespace

int main() {
    try {
        wire_format();
        backlog();
        reconnect();
        duplex();
        shutdown();
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
