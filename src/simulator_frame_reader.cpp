// 模块：仿真数据读取。映射 Talos 的共享内存，读取最新 RGB 帧并匹配同步位姿。
#include "simulator_frame_reader.hpp"
#include "detail/simulator_protocol.hpp"

#include <atomic>
#include <cerrno>
#include <cmath>
#include <numbers>
#include <limits>
#include <cstring>
#include <fcntl.h>
#include <optional>
#include <stdexcept>
#include <thread>

#include <opencv2/imgproc.hpp>

#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace ekf {
namespace {

using namespace detail::talos;

std::optional<RuntimeState> runtime_snapshot(MetadataLayout* metadata) {
    std::atomic_ref<std::uint64_t> timestamp(metadata->runtime.timestamp_ns);
    const auto before=timestamp.load(std::memory_order_acquire);
    if(!before)return std::nullopt;
    RuntimeState copy{};copy.timestamp_ns=before;
    std::memcpy(reinterpret_cast<char*>(&copy)+8,reinterpret_cast<const char*>(&metadata->runtime)+8,sizeof(copy)-8);
    if(timestamp.load(std::memory_order_acquire)!=before||copy.timestamp_ns!=before)return std::nullopt;
    return copy;
}

std::optional<std::uint8_t> consume_latest(std::uint8_t& state_byte,
                                           std::uint8_t& read_index) {
    // 状态字节包含新数据标志和就绪槽位。原子比较交换成功后，读取方取得就绪槽位，
    // 并把旧读槽位交回三缓冲区轮转。
    std::atomic_ref<std::uint8_t> state(state_byte);
    std::uint8_t expected = state.load(std::memory_order_acquire);

    for (int attempt = 0; attempt < 2; ++attempt) {
        if ((expected & kFlagNew) == 0) {
            return std::nullopt;
        }

        const std::uint8_t ready_index = expected & kIndexMask;
        if (ready_index >= 3 || read_index >= 3) {
            return std::nullopt;
        }

        if (state.compare_exchange_weak(expected, read_index,
                                        std::memory_order_acq_rel,
                                        std::memory_order_acquire)) {
            read_index = ready_index;
            return ready_index;
        }
    }
    return std::nullopt;
}

[[noreturn]] void throw_system_error(const std::string& operation, const std::string& path) {
    throw std::runtime_error(operation + " '" + path + "': " + std::strerror(errno));
}

void* map_file(int fd, std::size_t size, const std::string& path) {
    struct stat status {};
    if (::fstat(fd, &status) != 0) {
        throw_system_error("cannot inspect", path);
    }
    if (status.st_size < static_cast<off_t>(size)) {
        throw std::runtime_error("shared memory file is too small: " + path);
    }

    // 元数据消费会写回槽位状态，因此共享映射需要写权限。
    void* mapping = ::mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (mapping == MAP_FAILED) {
        throw_system_error("cannot map", path);
    }
    return mapping;
}

void unmap_file(void*& mapping, std::size_t size) noexcept {
    if (mapping != nullptr) {
        ::munmap(mapping, size);
        mapping = nullptr;
    }
}

}  // namespace

SimulatorFrameReader::SimulatorFrameReader(const SimulatorConfig& config)
    : config_(config),
      image_size_(static_cast<std::size_t>(config.width) * config.height * kRgbChannels) {
    const auto& metadata_path = config.metadata_path;
    const auto& image_pool_path = config.image_pool_path;
    metadata_fd_ = ::open(metadata_path.c_str(), O_RDWR | O_CLOEXEC);
    if (metadata_fd_ < 0) {
        throw_system_error("cannot open", metadata_path);
    }

    try {
        image_pool_fd_ = ::open(image_pool_path.c_str(), O_RDWR | O_CLOEXEC);
        if (image_pool_fd_ < 0) {
            throw_system_error("cannot open", image_pool_path);
        }
        metadata_mapping_ = map_file(metadata_fd_, kMetadataSize, metadata_path);
        image_pool_mapping_ = map_file(image_pool_fd_, image_size_ * kBufferCount, image_pool_path);

        const auto* metadata = static_cast<const MetadataLayout*>(metadata_mapping_);
        if (metadata->header.magic != kShmMagic || metadata->header.version != kShmVersion) {
            throw std::runtime_error("unsupported Talos IPC header (magic/version mismatch)");
        }
        if (metadata->header.image_width != static_cast<unsigned>(config.width) ||
            metadata->header.image_height != static_cast<unsigned>(config.height)) {
            throw std::runtime_error("unsupported simulator image dimensions");
        }
    } catch (...) {
        unmap_file(metadata_mapping_, kMetadataSize);
        unmap_file(image_pool_mapping_, image_size_ * kBufferCount);
        if (image_pool_fd_ >= 0) {
            ::close(image_pool_fd_);
            image_pool_fd_ = -1;
        }
        ::close(metadata_fd_);
        metadata_fd_ = -1;
        throw;
    }
}

SimulatorFrameReader::~SimulatorFrameReader() {
    unmap_file(metadata_mapping_, kMetadataSize);
    unmap_file(image_pool_mapping_, image_size_ * kBufferCount);
    if (metadata_fd_ >= 0) {
        ::close(metadata_fd_);
    }
    if (image_pool_fd_ >= 0) {
        ::close(image_pool_fd_);
    }
}

void SimulatorFrameReader::command_gimbal(std::uint64_t ns, cv::Vec2d angle, double distance,bool fire) {
    constexpr double degrees = 180/std::numbers::pi;
    if (!std::isfinite(angle[0]) || !std::isfinite(angle[1]) || !std::isfinite(distance) ||
        (distance < 0 && distance != -1) || std::abs(angle[1]) >= std::numbers::pi/2 ||
        distance > std::numeric_limits<float>::max())
        throw std::invalid_argument("Invalid Talos gimbal command");
    const auto snapshot=runtime_snapshot(static_cast<MetadataLayout*>(metadata_mapping_));
    const auto runtime=snapshot.value_or(RuntimeState{});
    if(fire&&(distance<0||runtime.telemetry_version!=1||(runtime.capabilities&3)!=3||!runtime.following||
        ns<runtime.timestamp_ns||ns-runtime.timestamp_ns>100'000'000ULL))
        throw std::invalid_argument("Simulated fire requires fresh authorized simulator telemetry");
    auto& buffer = static_cast<MetadataLayout*>(metadata_mapping_)->gimbal_cmd;
    std::atomic_ref<std::uint8_t> state(buffer.state);
    if (buffer.write_index >= 3 || (state.load(std::memory_order_acquire)&kIndexMask) >= 3)
        throw std::runtime_error("Invalid Talos gimbal triple buffer state");
    // 仿真器先取 -pitch_deg，再减 90 度形成枪口的 YXZ 旋转；水平视线对应 pitch_deg=0。
    const GimbalCommand command{ns,static_cast<float>(std::remainder(angle[0],2*std::numbers::pi)*degrees),
        static_cast<float>(-angle[1]*degrees),static_cast<float>(distance),std::uint8_t(fire),{}};
    buffer.slots[buffer.write_index] = command;
    buffer.write_index = state.exchange(buffer.write_index|kFlagNew,std::memory_order_acq_rel)&kIndexMask;
}

bool SimulatorFrameReader::try_get_frame(SimulatorFrame& frame) {
    auto* metadata = static_cast<MetadataLayout*>(metadata_mapping_);
    const auto read_runtime=[&]() -> std::optional<GimbalTelemetry> {
        const auto snapshot=runtime_snapshot(metadata);if(!snapshot)return std::nullopt;
        const auto r=*snapshot;
        if(r.telemetry_version!=1||(r.capabilities&2)==0||!r.timestamp_ns)return std::nullopt;
        return GimbalTelemetry{r.timestamp_ns,bool(r.following),true,bool(r.capabilities&1),{r.local_yaw,r.local_pitch},r.pitch_limit,
            cv::Vec4d(r.parent_wxyz[0],r.parent_wxyz[1],r.parent_wxyz[2],r.parent_wxyz[3]),
            cv::Vec4d(r.mount_wxyz[0],r.mount_wxyz[1],r.mount_wxyz[2],r.mount_wxyz[3]),r.shots,r.hits};
    };
    const auto previous_runtime=cached_actuator_;cached_actuator_=read_runtime();
    const auto started = std::chrono::steady_clock::now();
    const auto ready_index = consume_latest(metadata->image.state, read_index_);
    std::uint8_t* image_data = nullptr;
    if (ready_index) {
        const ImageMeta image = metadata->image.slots[*ready_index];
        // 元数据槽与像素槽分开编号。格式 0 是约定的 RGB24，尺寸也必须和映射时的配置一致。
        if (image.buffer_id < kBufferCount &&
            image.width == static_cast<unsigned>(config_.width) &&
            image.height == static_cast<unsigned>(config_.height) && image.format == 0) {
            auto* pool = static_cast<std::uint8_t*>(image_pool_mapping_);
            const auto offset = static_cast<std::size_t>(image.buffer_id) * image_size_;
            frame.processing_started = started;
            frame.sequence = image.sequence;
            frame.timestamp_ns = image.timestamp_ns;
            frame.width = image.width;
            frame.height = image.height;
            image_data = pool + offset;
        }
    }

    const auto matches_frame = [&](const std::optional<SimulatorPose>& pose) {
        return pose && pose->sequence == frame.sequence && pose->timestamp_ns == frame.timestamp_ns;
    };
    // 先保留上轮已缓存的位姿。即使本轮取到更新位姿，仍能给当前图像使用匹配的缓存。
    auto poses = cached_poses_;
    // Talos 先发布位姿，再提交图像。即使没有新图像也要消费四路位姿并缓存，
    // 最终只把序号和时间戳均匹配的位姿交给当前帧。
    for (std::size_t i = 0; i < cached_poses_.size(); ++i) {
        const auto slot = consume_latest(metadata->poses[i].state, pose_read_indices_[i]);
        if (!slot) {
            continue;
        }
        const auto& pose = metadata->poses[i].slots[*slot];
        cached_poses_[i] = SimulatorPose{
            pose.frame_sequence, pose.timestamp_ns,
            {pose.position[0], pose.position[1], pose.position[2]},
            {pose.quaternion[0], pose.quaternion[1], pose.quaternion[2], pose.quaternion[3]}};
        if (matches_frame(cached_poses_[i])) {
            poses[i] = cached_poses_[i];
        }
    }
    if (image_data) {
        const auto synced = [&](std::size_t index) -> std::optional<SimulatorPose> {
            return matches_frame(poses[index]) ? poses[index] : std::nullopt;
        };
        frame.axis_origin = synced(kAxisOriginPose);
        frame.gimbal_pose = synced(kGimbalPose);
        frame.camera_pose = synced(kCameraPose);
        frame.muzzle_pose = synced(2);
        const auto current=read_runtime();frame.actuator.reset();
        for(const auto& candidate:{previous_runtime,cached_actuator_,current})if(candidate&&candidate->timestamp_ns==frame.timestamp_ns)frame.actuator=candidate;
        // 下一次取图才归还当前读槽。直接将读槽转换为本地 BGR，省去整帧 RGB 拷贝。
        const cv::Mat rgb(frame.height, frame.width, CV_8UC3, image_data);
        frame.color_convert_started = std::chrono::steady_clock::now();
        cv::cvtColor(rgb, frame.bgr, cv::COLOR_RGB2BGR);
        frame.color_convert_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - frame.color_convert_started).count();
    }
    return image_data != nullptr;
}

bool SimulatorFrameReader::wait_for_frame(SimulatorFrame& frame, std::chrono::milliseconds timeout) {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    do {
        if (try_get_frame(frame)) {
            return true;
        }
        if (std::chrono::steady_clock::now() >= deadline) {
            break;
        }
        std::this_thread::sleep_for(config_.poll_interval);
    } while (true);
    return false;
}

}  // namespace ekf
