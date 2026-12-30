#pragma once

// 录像写入器和独立播放器共用的会话文件名。
namespace imca::recording {
inline constexpr char index_file[] = "frames.jsonl";
inline constexpr char video_file[] = "raw.mjpg";
}  // namespace imca::recording
