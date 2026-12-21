#pragma once

#include <cstddef>
#include <cstdint>

namespace ekf::detail::talos {

inline constexpr std::uint32_t kShmMagic = 0x54414C05;
inline constexpr std::uint32_t kShmVersion = 2;
inline constexpr std::uint8_t kFlagNew = 0x80;
inline constexpr std::uint8_t kIndexMask = 0x03;
inline constexpr std::size_t kBufferCount = 3;
inline constexpr std::size_t kRgbChannels = 3;
inline constexpr std::size_t kGimbalPose = 0;
inline constexpr std::size_t kAxisOriginPose = 1;
inline constexpr std::size_t kCameraPose = 3;
inline constexpr std::size_t kMetadataSize = 3712;

// 以下结构与仿真器写端的二进制布局一致，用编译期断言约束大小和偏移。
struct alignas(32) ImageMeta {
    std::uint64_t sequence;
    std::uint64_t timestamp_ns;
    std::uint32_t width;
    std::uint32_t height;
    std::uint8_t buffer_id;
    std::uint8_t format;
    std::uint8_t padding[6];
};
static_assert(sizeof(ImageMeta) == 32);

struct alignas(64) ImageTripleBuffer {
    std::uint8_t state;
    std::uint8_t write_index;
    std::uint8_t read_index;
    std::uint8_t padding[61];
    ImageMeta slots[3];
};
static_assert(sizeof(ImageTripleBuffer) == 192);

struct alignas(64) PoseMeta {
    std::uint64_t frame_sequence;
    float position[3];
    float quaternion[4];
    std::uint64_t timestamp_ns;
    std::uint8_t padding[16];
};
static_assert(sizeof(PoseMeta) == 64);

struct alignas(64) PoseTripleBuffer {
    std::uint8_t state;
    std::uint8_t write_index;
    std::uint8_t read_index;
    std::uint8_t padding[61];
    PoseMeta slots[3];
};
static_assert(sizeof(PoseTripleBuffer) == 256);

struct alignas(64) ShmHeader {
    std::uint32_t magic;
    std::uint32_t version;
    std::uint64_t created_ns;
    std::uint64_t heartbeat_ns;
    std::uint32_t image_width;
    std::uint32_t image_height;
    std::uint8_t padding[32];
};
static_assert(sizeof(ShmHeader) == 64);

// Talos v2：命令生产者仅写 gimbal_cmd，不改动任何图像或位姿槽位。
struct alignas(32) GimbalCommand {
    std::uint64_t timestamp_ns;
    float yaw_deg;
    float pitch_deg;
    float distance_m;
    std::uint8_t fire_advice;
    std::uint8_t padding[11];
};
static_assert(sizeof(GimbalCommand) == 32);
static_assert(offsetof(GimbalCommand, fire_advice) == 20);

struct alignas(64) GimbalTripleBuffer {
    std::uint8_t state;
    std::uint8_t write_index;
    std::uint8_t read_index;
    std::uint8_t padding[61];
    GimbalCommand slots[3];
};
static_assert(sizeof(GimbalTripleBuffer) == 192);

struct alignas(64) RuntimeState {
    std::uint64_t timestamp_ns;
    std::uint8_t following,telemetry_version,capabilities,reserved;
    float local_yaw,local_pitch,pitch_limit;
    float parent_wxyz[4],mount_wxyz[4];
    std::uint32_t shots,hits;
};
static_assert(sizeof(RuntimeState)==64);
static_assert(offsetof(RuntimeState,parent_wxyz)==24);
struct alignas(64) MetadataLayout {
    ShmHeader header;
    ImageTripleBuffer image;
    PoseTripleBuffer poses[5];
    GimbalTripleBuffer gimbal_cmd;
    std::uint8_t remaining[kMetadataSize - sizeof(ShmHeader) - sizeof(ImageTripleBuffer) -
                           sizeof(PoseTripleBuffer) * 5 - sizeof(GimbalTripleBuffer) - sizeof(RuntimeState)];
    RuntimeState runtime;
};
static_assert(sizeof(MetadataLayout) == kMetadataSize);
static_assert(offsetof(MetadataLayout,runtime)==3648);
static_assert(offsetof(MetadataLayout, image) == 64);
static_assert(offsetof(MetadataLayout, poses) == 256);

static_assert(offsetof(MetadataLayout, gimbal_cmd) == 1536);
static_assert(offsetof(GimbalTripleBuffer, slots) == 64);

}  // namespace ekf::detail::talos
