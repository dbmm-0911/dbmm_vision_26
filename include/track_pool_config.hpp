#pragma once

#include <cstddef>

namespace ekf {

enum class TrackLifecycle {
    Tentative,  // 新生待确认，防止单帧误检/误分类干扰抢锁
    Confirmed,  // 已确认，具备参与决策竞争资格
    Coasting    // 短时失配滑行，仅靠 EKF 预测外推
};

inline const char* track_lifecycle_name(TrackLifecycle lifecycle) {
    switch (lifecycle) {
        case TrackLifecycle::Tentative: return "tentative";
        case TrackLifecycle::Confirmed: return "confirmed";
        case TrackLifecycle::Coasting: return "coasting";
    }
    return "tentative";
}

struct TrackPoolConfig {
    std::size_t max_tracks = 4;               // 池容量上限（低算力 CPU 上最多 4 条 EKF 轨）
    std::size_t confirm_hits = 3;             // 转为 Confirmed 所需命中帧数
    double tentative_timeout_s = 0.12;        // 待确认轨无命中超时（秒）
    double coast_timeout_s = 0.20;            // 普通车辆已确认轨最大遮挡滑行时长（秒）
    double outpost_coast_timeout_s = 0.50;    // 前哨站轨池保活时长（秒，仅用于跨换板盲区保活，不放宽云台停控红线）
    double max_match_position_error_m = 0.45; // 跨轨归属单板 3D 距离硬门限（米）
    double spawn_cluster_distance_m = 0.70;   // 未认领同类观测聚类起轨间距上限（米）
    double same_plate_spawn_suppress_distance_m = 0.25; // 距在锁主轨可见预测板心小于此距离时抑制同位新建竞品轨（米）
    double duplicate_merge_distance_m = 0.22; // 同位重轨判重间距上限（米）
    std::size_t duplicate_merge_frames = 2;   // 连续重轨帧数达到后裁剪弱轨
    double confirmed_cost_bonus = 1.5;        // 观测归属时给予已确认轨的代价优先量
    double primary_cost_bonus = 0.5;          // 观测归属时给予当前主锁轨的代价优先量
    bool protect_default_primary = false;     // 是否将同位防重轨与主轨合并保护同时开放给普通四板车主轨
};

}  // namespace ekf
