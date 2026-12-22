#include "serial_port.hpp"

#include <cerrno>
#include <cstdio>
#include <stdexcept>
#include <system_error>

#include <fcntl.h>
#include <termios.h>
#include <unistd.h>

namespace io {
namespace {

speed_t baud_constant(int baud) {
    switch (baud) {
        case 9600: return B9600;
        case 115200: return B115200;
        case 460800: return B460800;
        case 921600: return B921600;
        default: throw std::invalid_argument("Unsupported baud rate: " + std::to_string(baud));
    }
}

SerialPort::Handle open_port(const std::string& device, int baud, SerialPort::Mode mode) {
    using Mode = SerialPort::Mode;
    const auto speed = baud_constant(baud);
    const int access_mode = mode == Mode::Duplex ? O_RDWR : (mode == Mode::Receive ? O_RDONLY : O_WRONLY);
    const int fd_ = ::open(device.c_str(), access_mode | O_NOCTTY | O_NONBLOCK | O_CLOEXEC);
    if (fd_ < 0) throw std::system_error(errno, std::generic_category(), "open " + device);
    try {
        termios tty{};
        if (tcgetattr(fd_, &tty) != 0)
            throw std::system_error(errno, std::generic_category(), "tcgetattr");
        cfmakeraw(&tty);
        tty.c_cflag |= CLOCAL | CREAD;
        tty.c_cflag &= ~(CSTOPB | CRTSCTS);  // 8N1，无硬件流控
        tty.c_iflag &= ~(IXON | IXOFF | IXANY);
        tty.c_cc[VMIN] = 1;
        tty.c_cc[VTIME] = 0;
        if (cfsetispeed(&tty, speed) != 0 || cfsetospeed(&tty, speed) != 0 ||
            tcsetattr(fd_, TCSANOW, &tty) != 0)
            throw std::system_error(errno, std::generic_category(), "configure " + device);
        return std::make_shared<SerialPort::Session>(fd_);
    } catch (...) {
        ::close(fd_);
        throw;
    }
}

}  // namespace

SerialPort::Session::~Session() { ::close(fd); }

SerialPort::SerialPort(const std::string& device, int baud, Mode mode)
    : device_(device), baud_(baud), mode_(mode) {
    baud_constant(baud);
    acquire();
}

SerialPort::Handle SerialPort::acquire() {
    const std::lock_guard lock(mutex_);
    const auto now = std::chrono::steady_clock::now();
    if (active_ || now < retry_) return active_;
    try {
        active_ = open_port(device_, baud_, mode_);
        if (retry_ != decltype(retry_){})
            std::fprintf(stderr, "Serial connected: %s\n", device_.c_str());
    } catch (const std::system_error& error) {
        if (retry_ == decltype(retry_){})
            std::fprintf(stderr, "Serial unavailable, retrying: %s\n", error.what());
        retry_ = now + std::chrono::milliseconds(250);
    }
    return active_;
}

bool SerialPort::current(const Handle& session) const {
    const std::lock_guard lock(mutex_);
    return session && session == active_;
}

void SerialPort::disconnect(const Handle& session) {
    const std::lock_guard lock(mutex_);
    if (session != active_) return;
    active_.reset();
    retry_ = std::chrono::steady_clock::now() + std::chrono::milliseconds(250);
    std::fprintf(stderr, "Serial disconnected, retrying: %s\n", device_.c_str());
}

}  // namespace io
