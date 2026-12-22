#pragma once

#include <string>
#include <memory>
#include <mutex>
#include <chrono>

namespace io {

// 双向工作时收发线程共享同一端口，最后一个持有者释放描述符。
class SerialPort {
public:
    enum class Mode { Receive, Send, Duplex };
    SerialPort(const std::string& device, int baud, Mode mode = Mode::Duplex);
    struct Session {
        explicit Session(int descriptor) : fd(descriptor) {}
        ~Session();
        Session(const Session&) = delete;
        Session& operator=(const Session&) = delete;
        const int fd;
    };
    using Handle = std::shared_ptr<Session>;
    SerialPort(const SerialPort&) = delete;
    SerialPort& operator=(const SerialPort&) = delete;

    // poll/read/write 持有同一连接，避免重连时描述符被复用。
    Handle acquire();
    bool current(const Handle& session) const;
    void disconnect(const Handle& session);

private:
    const std::string device_;
    const int baud_;
    const Mode mode_;
    mutable std::mutex mutex_;
    Handle active_;
    std::chrono::steady_clock::time_point retry_{};
};

}  // namespace io
