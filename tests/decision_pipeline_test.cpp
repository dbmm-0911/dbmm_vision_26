#include "app_config.hpp"
#include "decision_engine.hpp"
#include "observation_frame.hpp"
#include "track_pool.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <numbers>
#include <source_location>
#include <stdexcept>
#include <vector>

#include <opencv2/calib3d.hpp>

using namespace ekf;

namespace {

void check(bool ok, const char* msg, std::source_location at = std::source_location::current()) {
    if (!ok) {
        throw std::runtime_error(std::string(msg) + " at line " + std::to_string(at.line()));
    }
}

RobotState make_outpost_state(const cv::Vec3d& center, double yaw0, double omega) {
    RobotState x = RobotState::Zero();
    x[0] = center[0];
    x[1] = center[1];
    x[2] = center[2];
    x[9] = yaw0;
    x[10] = omega;
    x[12] = 0.275;
    return x;
}

RobotState make_car_state(const cv::Vec3d& center, const cv::Vec3d& vel, double yaw0, double omega) {
    RobotState x = RobotState::Zero();
    x[0] = center[0];
    x[1] = center[1];
    x[2] = center[2];
    x[3] = vel[0];
    x[4] = vel[1];
    x[5] = vel[2];
    x[9] = yaw0;
    x[10] = omega;
    x[12] = 0.24;
    return x;
}

void append_visible_plates(const TrackerConfig& cfg, const RobotState& x,
                           ArmorClass cls, float class_conf,
                           const cv::Vec3d& camera_origin,
                           std::vector<PlateMeasurement>& out) {
    for (std::size_t s = 0; s < cfg.slots.size(); ++s) {
        const auto p = robot_plate_model(cfg, x, 0, s);
        const cv::Vec3d normal = p.outward_normal();
        const cv::Vec3d view = camera_origin - p.center;
        if (normal.dot(view) < 0.35 * cv::norm(view)) continue;
        PlateMeasurement m{};
        m.center = p.center;
        m.yaw = std::atan2(normal[1], normal[0]);
        m.quality = 0.9;
        m.rotation = p.rotation;
        m.armor_class = cls;
        m.class_confidence = class_conf;
        out.push_back(m);
    }
}

void advance_state(RobotState& x, double dt) {
    x[0] += x[3] * dt;
    x[1] += x[4] * dt;
    x[2] += x[5] * dt;
    x[9] = wrap_angle(x[9] + x[10] * dt);
}

}  // namespace

int main(int argc, char** argv) {
    check(argc == 2, "expected config yaml path");
    const auto app = load_config(argv[1]);
    check(app.outpost_tracker.has_value(), "outpost tracker config required");
    const auto& outpost_cfg = *app.outpost_tracker;

    // 校验已定稿的一期参数：前哨站绝对高优、最大遮挡时长 0.20 s。
    check(app.track_pool.max_tracks == 4 && app.track_pool.confirm_hits == 3,
          "unexpected track_pool defaults");
    check(std::abs(app.track_pool.coast_timeout_s - 0.20) < 1e-6,
          "track_pool.coast_timeout_s must be 0.20s");
    check(std::abs(app.decision.lock_coast_limit_s - 0.20) < 1e-6 &&
          std::abs(app.decision.occlusion_shield_s - 0.20) < 1e-6,
          "decision max occlusion coast/shield must be 0.20s");
    check(app.decision.outpost_class_weight > app.decision.default_class_weight + 50.0,
          "outpost priority weight should dominate non-outpost classes");

    const cv::Vec3d cam_origin{0.0, 0.0, 0.0};
    const DecisionCameraView cam_view{cam_origin, {1.0, 0.0, 0.0}};
    constexpr double dt = 0.02;  // 50 Hz
    std::uint64_t t_ns = 1'000'000'000ULL;

    // 合成相机时钟，非录像 FPS。首个漏帧打断待确认，随后两次换板分别漏两帧、一帧。
    for (double direction : {-1.0, 1.0}) {
        TrackPool pool(app.tracker, app.outpost_tracker, app.association, app.track_pool);
        DecisionEngine engine(app.decision);
        constexpr double period = 0.085;
        auto x = make_outpost_state({3.6, 0, 0.4}, std::numbers::pi, direction * 0.8 * std::numbers::pi);
        std::uint64_t id = 0;
        bool locked = false;
        for (int tick = 0; tick <= 34; ++tick) {
            const auto ns = 1'000'000'000ULL + tick * 85'000'000ULL;
            const bool missing = tick == 1 || tick == 4 || tick == 5 || tick == 15;
            std::vector<PlateMeasurement> obs;
            if (!missing) append_visible_plates(outpost_cfg, x, ArmorClass::Outpost, 0.95F, cam_origin, obs);
            const auto step = pool.step(obs, cam_origin, period, ns, ns, engine.active_track_id());
            const auto dec = engine.decide(pool, step, cam_view, period);
            check(step.tracks.size() == 1, "unexpected fragmentation");
            const auto& track = step.tracks.front();
            if (!tick) id = track.id;
            check(step.recovered == (tick == 2 ? 1U : 0U),
                  "unexpected timeout recovery count");
            check(track.id == id, "lost outpost history at recovery");
            if (tick == 5) {
                check(dec.state == DecisionState::Lost && dec.reset_controller && !dec.engage_gimbal &&
                      !dec.control_tracker, "acquire timeout must still stop control");
            }
            if (tick == 6 || tick == 16) {
                check(track.matched_this_frame && dec.last_update_ns == ns && dec.active_track_id == id,
                      "handover requires current observation");
            }
            locked |= dec.state == DecisionState::Locked;
            advance_state(x, period);
        }
        check(locked, "low-rate handovers never resolved the phase");
    }

    // 普通车、远处同类、长采集间断均不得继承超时轨。缺姿态即使传入观测也必须停控。
    enum class GapCase { NormalCar, DistantOutpost, LongDelay };
    for (const auto scenario : {GapCase::NormalCar, GapCase::DistantOutpost, GapCase::LongDelay}) {
        TrackPool pool(app.tracker, app.outpost_tracker, app.association, app.track_pool);
        DecisionEngine engine(app.decision);
        const bool car = scenario == GapCase::NormalCar;
        const auto cls = car ? ArmorClass::Infantry3 : ArmorClass::Outpost;
        auto x = car ? make_car_state({3, 0, 0.4}, {}, std::numbers::pi, 0)
                     : make_outpost_state({3, 0, 0.4}, std::numbers::pi, 0);
        std::vector<PlateMeasurement> obs;
        append_visible_plates(car ? app.tracker : outpost_cfg, x, cls, 0.95F, cam_origin, obs);
        const auto start = pool.step(obs, cam_origin, 0, t_ns, t_ns);
        check(start.tracks.size() == 1, "expected a single seed");
        const auto gap = pool.step(obs, std::nullopt, 0.085, t_ns + 85'000'000, t_ns + 85'000'000);
        const auto stopped = engine.decide(pool, gap, std::nullopt, 0.085);
        check(!stopped.engage_gimbal && !stopped.control_tracker && gap.total_associated == 0,
              "missing pose must stop and suppress updates");
        if (scenario == GapCase::DistantOutpost) obs.front().center[1] += 2.0;
        const auto delta_ns = scenario == GapCase::LongDelay ? 500'000'000ULL : 85'000'000ULL;
        const auto now = t_ns + 85'000'000 + delta_ns;
        const auto next = pool.step(obs, cam_origin, delta_ns * 1e-9, now, now);
        check(next.expired == 1 && next.recovered == 0 && next.tracks.size() == 1 &&
              next.tracks.front().id != start.tracks.front().id &&
              next.tracks.front().lifecycle == TrackLifecycle::Tentative,
              "expired history leaked into a new target");
    }

    // =========================================================================
    // 场景 1：静止干扰步兵板（更近）与旋转前哨站同屏 -> 前哨站绝对高优 + 相位锁定
    // =========================================================================
    {
        TrackPool pool(app.tracker, app.outpost_tracker, app.association, app.track_pool);
        DecisionEngine engine(app.decision);

        RobotState outpost_x = make_outpost_state({3.6, 0.0, 0.4}, std::numbers::pi, 0.8 * std::numbers::pi);
        RobotState distractor_x = make_car_state({2.2, 0.35, 0.2}, {0.0, 0.0, 0.0}, std::numbers::pi, 0.0);

        std::optional<std::uint64_t> outpost_id;
        bool saw_acquiring = false;
        bool saw_locked = false;

        for (int frame = 0; frame < 95; ++frame) {
            std::vector<PlateMeasurement> obs;
            // 故意把更近的干扰步兵放在数组最前面，验证不受顺序影响。
            append_visible_plates(app.tracker, distractor_x, ArmorClass::Infantry3, 0.96F, cam_origin, obs);
            append_visible_plates(outpost_cfg, outpost_x, ArmorClass::Outpost, 0.94F, cam_origin, obs);

            const auto pool_step = pool.step(obs, cam_origin, frame == 0 ? 0.0 : dt,
                                             t_ns, t_ns, engine.active_track_id());
            const auto dec = engine.decide(pool, pool_step, cam_view, frame == 0 ? 0.0 : dt);

            if (frame < 2) {
                // 前两帧均处于 Tentative，绝不仓促锁控。
                check(dec.state == DecisionState::Idle && !dec.engage_gimbal,
                      "Tentative tracks must not engage gimbal before confirm_hits");
            } else {
                check(dec.engage_gimbal && dec.target_class == ArmorClass::Outpost,
                      "Confirmed outpost must beat closer Infantry3 distractor");
                check(pool_step.tracks.size() == 2,
                      "TrackPool should maintain 2 isolated tracks (Outpost + Infantry3)");
                if (!outpost_id) outpost_id = dec.active_track_id;
                check(dec.active_track_id == outpost_id, "Outpost track id should stay stable");
                if (dec.state == DecisionState::Acquiring) {
                    saw_acquiring = true;
                    check(dec.aim_mode == AimMode::FollowVisiblePlate &&
                          dec.control_tracker && dec.control_tracker->restricted_slot().has_value(),
                          "Acquiring state must restrict control to single visible plate");
                }
                if (dec.state == DecisionState::Locked) {
                    saw_locked = true;
                    check(dec.phase_locked && dec.aim_mode == AimMode::ContinuousTrack &&
                          dec.control_tracker && !dec.control_tracker->restricted_slot().has_value(),
                          "Locked state must unlock full multi-plate prediction");
                }
            }
            advance_state(outpost_x, dt);
            advance_state(distractor_x, dt);
            t_ns += 20'000'000ULL;
        }
        check(saw_acquiring && saw_locked,
              "Outpost should transition ACQUIRING (pre-lock) -> LOCKED (phase-locked)");

        // =====================================================================
        // 场景 2：横穿步兵遮挡前哨站 0.16s (<= 0.20s) -> 保持 COASTING 不切干扰，露出后回 LOCKED
        // =====================================================================
        for (int k = 0; k < 8; ++k) {  // 8 * 0.02s = 0.16s <= 0.20s
            std::vector<PlateMeasurement> obs;
            append_visible_plates(app.tracker, distractor_x, ArmorClass::Infantry3, 0.97F, cam_origin, obs);
            const auto pool_step = pool.step(obs, cam_origin, dt, t_ns, t_ns, engine.active_track_id());
            const auto dec = engine.decide(pool, pool_step, cam_view, dt);
            check(dec.state == DecisionState::Coasting &&
                  dec.aim_mode == AimMode::CoastPredict &&
                  dec.engage_gimbal &&
                  dec.active_track_id == outpost_id &&
                  dec.target_class == ArmorClass::Outpost,
                  "Short occlusion (<= 0.20s) must coast on Outpost without switching to distractor");
            advance_state(outpost_x, dt);
            advance_state(distractor_x, dt);
            t_ns += 20'000'000ULL;
        }
        // 前哨站恢复可见 -> 立刻回到 LOCKED，不重置控制器。
        {
            std::vector<PlateMeasurement> obs;
            append_visible_plates(app.tracker, distractor_x, ArmorClass::Infantry3, 0.97F, cam_origin, obs);
            append_visible_plates(outpost_cfg, outpost_x, ArmorClass::Outpost, 0.95F, cam_origin, obs);
            const auto pool_step = pool.step(obs, cam_origin, dt, t_ns, t_ns, engine.active_track_id());
            const auto dec = engine.decide(pool, pool_step, cam_view, dt);
            check(dec.state == DecisionState::Locked &&
                  dec.active_track_id == outpost_id &&
                  !dec.reset_controller,
                  "Outpost reappearing within 0.20s must resume LOCKED without reset");
            advance_state(outpost_x, dt);
            advance_state(distractor_x, dt);
            t_ns += 20'000'000ULL;
        }

        // =====================================================================
        // 场景 3：单帧分类器误判（把前哨站误判成 Infantry3）-> 零抖动、不切轨、不重置
        // =====================================================================
        {
            std::vector<PlateMeasurement> obs;
            append_visible_plates(app.tracker, distractor_x, ArmorClass::Infantry3, 0.97F, cam_origin, obs);
            append_visible_plates(outpost_cfg, outpost_x, ArmorClass::Infantry3, 0.80F, cam_origin, obs);  // 误判!
            const auto pool_step = pool.step(obs, cam_origin, dt, t_ns, t_ns, engine.active_track_id());
            const auto dec = engine.decide(pool, pool_step, cam_view, dt);
            check(dec.state == DecisionState::Coasting &&
                  dec.active_track_id == outpost_id &&
                  !dec.reset_controller,
                  "Single-frame misclassification glitch must not steal Outpost lock");
            advance_state(outpost_x, dt);
            advance_state(distractor_x, dt);
            t_ns += 20'000'000ULL;
        }
        // 恢复正常分类，继续跟踪 8 帧（0.16s），误判新生 Tentative 轨应自动过期消亡。
        for (int k = 0; k < 8; ++k) {
            std::vector<PlateMeasurement> obs;
            append_visible_plates(app.tracker, distractor_x, ArmorClass::Infantry3, 0.97F, cam_origin, obs);
            append_visible_plates(outpost_cfg, outpost_x, ArmorClass::Outpost, 0.95F, cam_origin, obs);
            const auto pool_step = pool.step(obs, cam_origin, dt, t_ns, t_ns, engine.active_track_id());
            const auto dec = engine.decide(pool, pool_step, cam_view, dt);
            check(dec.state == DecisionState::Locked && dec.active_track_id == outpost_id,
                  "Outpost must stay LOCKED after misclassification glitch");
            if (k == 7) {
                check(pool_step.tracks.size() == 2,
                      "Glitch Tentative track should have expired after tentative_timeout_s");
            }
            advance_state(outpost_x, dt);
            advance_state(distractor_x, dt);
            t_ns += 20'000'000ULL;
        }

        // =====================================================================
        // 场景 4：遮挡超过 0.20s -> 在 0.20s 内保持 COASTING，超过 0.20s 严格进 LOST 停控并退化接管步兵，
        //         随后前哨站重新出现确认后按 switch_hold 平滑抢回主锁。
        // =====================================================================
        for (int k = 1; k <= 10; ++k) {  // 10 * 0.02s = 0.20s（恰好到达上限，仍允许 COASTING）
            std::vector<PlateMeasurement> obs;
            append_visible_plates(app.tracker, distractor_x, ArmorClass::Infantry3, 0.97F, cam_origin, obs);
            const auto pool_step = pool.step(obs, cam_origin, dt, t_ns, t_ns, engine.active_track_id());
            const auto dec = engine.decide(pool, pool_step, cam_view, dt);
            check(dec.state == DecisionState::Coasting && dec.active_track_id == outpost_id,
                  "At <= 0.20s occlusion Outpost should still be COASTING");
            advance_state(outpost_x, dt);
            advance_state(distractor_x, dt);
            t_ns += 20'000'000ULL;
        }
        // 第 11 帧（0.22s > 0.20s）：必须严格进入 LOST，停控并置位 reset_controller。
        {
            std::vector<PlateMeasurement> obs;
            append_visible_plates(app.tracker, distractor_x, ArmorClass::Infantry3, 0.97F, cam_origin, obs);
            const auto pool_step = pool.step(obs, cam_origin, dt, t_ns, t_ns, engine.active_track_id());
            const auto dec = engine.decide(pool, pool_step, cam_view, dt);
            check(dec.state == DecisionState::Lost && !dec.engage_gimbal && dec.reset_controller,
                  "Occlusion > 0.20s must transition to LOST with halt and controller reset");
            advance_state(outpost_x, dt);
            advance_state(distractor_x, dt);
            t_ns += 20'000'000ULL;
        }
        // 下一拍（LOST 之后）：退化接管已确认的 Infantry3。
        {
            std::vector<PlateMeasurement> obs;
            append_visible_plates(app.tracker, distractor_x, ArmorClass::Infantry3, 0.97F, cam_origin, obs);
            const auto pool_step = pool.step(obs, cam_origin, dt, t_ns, t_ns, engine.active_track_id());
            const auto dec = engine.decide(pool, pool_step, cam_view, dt);
            check(dec.state == DecisionState::Locked &&
                  dec.engage_gimbal &&
                  dec.target_class == ArmorClass::Infantry3,
                  "After Outpost LOST, OutpostPriority should fall back to Confirmed Infantry3");
            advance_state(outpost_x, dt);
            advance_state(distractor_x, dt);
            t_ns += 20'000'000ULL;
        }
        // 前哨站重新出现：3 帧确认 + 连续胜出 0.18s（9 帧）后平滑切回前哨站并置位 reset_controller。
        bool switched_back_to_outpost = false;
        for (int k = 0; k < 20; ++k) {
            std::vector<PlateMeasurement> obs;
            append_visible_plates(app.tracker, distractor_x, ArmorClass::Infantry3, 0.97F, cam_origin, obs);
            append_visible_plates(outpost_cfg, outpost_x, ArmorClass::Outpost, 0.95F, cam_origin, obs);
            const auto pool_step = pool.step(obs, cam_origin, dt, t_ns, t_ns, engine.active_track_id());
            const auto dec = engine.decide(pool, pool_step, cam_view, dt);
            if (dec.target_class == ArmorClass::Outpost) {
                check(dec.reset_controller, "Switching back to Outpost must signal reset_controller");
                switched_back_to_outpost = true;
                break;
            }
            advance_state(outpost_x, dt);
            advance_state(distractor_x, dt);
            t_ns += 20'000'000ULL;
        }
        check(switched_back_to_outpost, "Confirmed Outpost should reclaim primary lock from Infantry3");
    }

    // =========================================================================
    // 场景 5：双前哨站干扰（假前哨站稍微更近，但分差不足 sticky_bonus）-> 粘性防抖不抽搐
    // =========================================================================
    {
        TrackPool pool(app.tracker, app.outpost_tracker, app.association, app.track_pool);
        DecisionEngine engine(app.decision);
        RobotState real_outpost = make_outpost_state({3.6, 0.0, 0.4}, std::numbers::pi, 0.8 * std::numbers::pi);
        RobotState fake_outpost = make_outpost_state({3.1, 0.8, 0.4}, std::numbers::pi, 0.0);

        std::optional<std::uint64_t> locked_id;
        for (int frame = 0; frame < 40; ++frame) {
            std::vector<PlateMeasurement> obs;
            append_visible_plates(outpost_cfg, real_outpost, ArmorClass::Outpost, 0.95F, cam_origin, obs);
            if (frame >= 10) {
                append_visible_plates(outpost_cfg, fake_outpost, ArmorClass::Outpost, 0.95F, cam_origin, obs);
            }
            const auto pool_step = pool.step(obs, cam_origin, frame == 0 ? 0.0 : dt,
                                             t_ns, t_ns, engine.active_track_id());
            const auto dec = engine.decide(pool, pool_step, cam_view, frame == 0 ? 0.0 : dt);
            if (frame >= 3) {
                if (!locked_id) locked_id = dec.active_track_id;
                check(dec.active_track_id == locked_id,
                      "Sticky bonus must prevent chattering to a secondary Outpost distractor");
            }
            advance_state(real_outpost, dt);
            t_ns += 20'000'000ULL;
        }
    }

    // =========================================================================
    // 场景 6：池满 4 辆干扰车时前哨站出现 -> 必须淘汰弱非主锁轨为前哨站让位，且结果排列无关
    // =========================================================================
    {
        TrackPool pool_a(app.tracker, app.outpost_tracker, app.association, app.track_pool);
        DecisionEngine eng_a(app.decision);
        TrackPool pool_b(app.tracker, app.outpost_tracker, app.association, app.track_pool);
        DecisionEngine eng_b(app.decision);

        std::vector<RobotState> cars{
            make_car_state({2.5, -1.2, 0.2}, {0, 0, 0}, std::numbers::pi, 0.0),
            make_car_state({2.8, -0.4, 0.2}, {0, 0, 0}, std::numbers::pi, 0.0),
            make_car_state({3.1,  0.4, 0.2}, {0, 0, 0}, std::numbers::pi, 0.0),
            make_car_state({3.4,  1.2, 0.2}, {0, 0, 0}, std::numbers::pi, 0.0),
        };
        const std::array<ArmorClass, 4> car_classes{
            ArmorClass::Infantry3, ArmorClass::Infantry4, ArmorClass::Hero, ArmorClass::Guard};
        RobotState outpost = make_outpost_state({3.8, 0.0, 0.5}, std::numbers::pi, 0.8 * std::numbers::pi);

        for (int frame = 0; frame < 35; ++frame) {
            std::vector<PlateMeasurement> obs;
            for (std::size_t i = 0; i < cars.size(); ++i) {
                append_visible_plates(app.tracker, cars[i], car_classes[i], 0.92F, cam_origin, obs);
            }
            if (frame >= 5) {
                append_visible_plates(outpost_cfg, outpost, ArmorClass::Outpost, 0.95F, cam_origin, obs);
            }
            auto obs_rev = obs;
            std::reverse(obs_rev.begin(), obs_rev.end());

            const auto step_a = pool_a.step(obs, cam_origin, frame == 0 ? 0.0 : dt,
                                            t_ns, t_ns, eng_a.active_track_id());
            const auto dec_a = eng_a.decide(pool_a, step_a, cam_view, frame == 0 ? 0.0 : dt);

            const auto step_b = pool_b.step(obs_rev, cam_origin, frame == 0 ? 0.0 : dt,
                                            t_ns, t_ns, eng_b.active_track_id());
            const auto dec_b = eng_b.decide(pool_b, step_b, cam_view, frame == 0 ? 0.0 : dt);

            check(step_a.tracks.size() <= app.track_pool.max_tracks &&
                  step_b.tracks.size() == step_a.tracks.size(),
                  "TrackPool capacity or permutation invariance violated");
            check(dec_a.state == dec_b.state && dec_a.target_class == dec_b.target_class,
                  "DecisionEngine output depended on input observation permutation");
            advance_state(outpost, dt);
            t_ns += 20'000'000ULL;
        }
        check(eng_a.state() == DecisionState::Locked || eng_a.state() == DecisionState::Acquiring,
              "Outpost should evict a distractor track when pool is full");
        const auto final_tracker = eng_a.active_track_id()
            ? pool_a.find_tracker(*eng_a.active_track_id()) : nullptr;
        check(final_tracker && final_tracker->locked_class() == ArmorClass::Outpost,
              "Outpost must win lock even when 4 distractor cars occupied the pool first");
    }

    // =========================================================================
    // 场景 7：多目标 PosePriors 按类别隔离，防止前哨站与干扰车互相污染 IPPE 先验
    // =========================================================================
    {
        RobotTracker outpost_rt(outpost_cfg);
        RobotTracker car_rt(app.tracker);
        std::vector<PlateMeasurement> out_obs, car_obs;
        append_visible_plates(outpost_cfg, make_outpost_state({3.5, 0.0, 0.3}, std::numbers::pi, 0.0),
                              ArmorClass::Outpost, 0.95F, cam_origin, out_obs);
        append_visible_plates(app.tracker, make_car_state({2.2, 0.0, 0.2}, {0, 0, 0}, std::numbers::pi, 0.0),
                              ArmorClass::Infantry3, 0.95F, cam_origin, car_obs);
        check(bool(outpost_rt.initialize(out_obs)) && bool(car_rt.initialize(car_obs)),
              "failed to init prior test trackers");

        const CameraTransform cam{kOpticalToForwardLeftUp, cam_origin, std::nullopt};
        const std::array<PriorTrackerEntry, 2> entries{
            PriorTrackerEntry{&outpost_rt, ArmorClass::Outpost},
            PriorTrackerEntry{&car_rt, ArmorClass::Infantry3},
        };
        const PosePriors priors(app.pnp, cam, entries, &outpost_rt, 0.0, true,
                                app.tracker.slots.front().mount_pitch,
                                outpost_cfg.slots.front().mount_pitch);

        // 构造一个投影位置接近前哨站板心的 Infantry3 检测，验证它不会错拿前哨站的先验。
        const auto out_plate = outpost_rt.plates().front();
        const cv::Vec3d out_opt = cam.rotation.t() * (out_plate.center - cam.origin);
        const auto out_px = app.pnp.project_optical(out_opt);
        check(out_px.has_value(), "outpost plate projection failed");

        ArmorDetection det{};
        det.armor_class = ArmorClass::Outpost;
        det.box = cv::Rect(cvRound(out_px->x) - 20, cvRound(out_px->y) - 10, 40, 20);
        det.keypoints = {
            cv::Point2f(static_cast<float>(out_px->x - 18), static_cast<float>(out_px->y - 8)),
            cv::Point2f(static_cast<float>(out_px->x - 18), static_cast<float>(out_px->y + 8)),
            cv::Point2f(static_cast<float>(out_px->x + 18), static_cast<float>(out_px->y + 8)),
            cv::Point2f(static_cast<float>(out_px->x + 18), static_cast<float>(out_px->y - 8)),
        };
        const auto outpost_prior = priors.nearest(det);
        check(outpost_prior.has_value() && std::abs(outpost_prior->tvec[2] - out_opt[2]) < 0.15,
              "Outpost detection should match Outpost IPPE prior");

        det.armor_class = ArmorClass::Infantry4;  // 既非 Outpost 也非 Infantry3
        const auto wrong_class_prior = priors.nearest(det);
        check(!wrong_class_prior.has_value(),
              "PosePriors leaked Outpost/Infantry3 IPPE prior to unrelated Infantry4 detection");
    }

    // =========================================================================
    // 场景 8（P1-2）：前哨站 0.36 s 换板盲区“停控不发控 + 轨池保活 + 跨板剪枝锁相”
    //         且普通车辆仍严格 0.20 s 过期、前哨站超过 0.50 s 干净过期
    // =========================================================================
    {
        TrackPool pool(app.tracker, app.outpost_tracker, app.association, app.track_pool);
        DecisionEngine engine(app.decision);
        RobotState x = make_outpost_state({2.5, 0.0, 0.75}, std::numbers::pi, -0.8 * std::numbers::pi);
        std::uint64_t outpost_id = 0;
        bool saw_blind_halt = false;
        bool locked = false;

        // 阶段 1：单板连续命中 12 帧（0.24 s）确认起轨（未锁相 ACQUIRING）。
        for (int f = 0; f < 12; ++f) {
            std::vector<PlateMeasurement> obs;
            append_visible_plates(outpost_cfg, x, ArmorClass::Outpost, 0.95F, cam_origin, obs);
            const auto st = pool.step(obs, cam_origin, f == 0 ? 0.0 : dt, t_ns, t_ns, engine.active_track_id());
            const auto dec = engine.decide(pool, st, cam_view, f == 0 ? 0.0 : dt);
            if (f == 2) {
                check(dec.state == DecisionState::Acquiring && dec.active_track_id.has_value(),
                      "expected ACQUIRING after confirm_hits");
                outpost_id = *dec.active_track_id;
            }
            advance_state(x, dt);
            t_ns += 20'000'000ULL;
        }
        // 阶段 2：连续 0.36 s（18 帧）完全无观测盲区（> 0.15 s 停控红线，<= 0.50 s 前哨站保活窗口）。
        for (int f = 1; f <= 18; ++f) {
            std::vector<PlateMeasurement> obs;
            const auto st = pool.step(obs, cam_origin, dt, t_ns, t_ns, engine.active_track_id());
            const auto dec = engine.decide(pool, st, cam_view, dt);
            check(st.tracks.size() == 1 && st.tracks.front().id == outpost_id,
                  "outpost track must stay alive in pool across 0.36s blind gap");
            if (f * dt > app.decision.acquire_coast_limit_s + 1e-6) {
                check(!dec.engage_gimbal && !dec.control_tracker &&
                      (dec.state == DecisionState::Lost || dec.state == DecisionState::Idle),
                      "safety redline violated: gimbal engaged beyond acquire_coast_limit_s");
                saw_blind_halt = true;
            }
            advance_state(x, dt);
            t_ns += 20'000'000ULL;
        }
        check(saw_blind_halt, "expected gimbal halt during 0.36s blind gap");

        // 阶段 3：下一块错高板进入视野，连续跟踪完成跨板剪枝并最终锁相（保持同一轨 ID）。
        for (int f = 0; f < 95; ++f) {
            std::vector<PlateMeasurement> obs;
            append_visible_plates(outpost_cfg, x, ArmorClass::Outpost, 0.95F, cam_origin, obs);
            const auto st = pool.step(obs, cam_origin, dt, t_ns, t_ns, engine.active_track_id());
            const auto dec = engine.decide(pool, st, cam_view, dt);
            if (f == 0) {
                check(st.tracks.size() == 1 && st.tracks.front().id == outpost_id &&
                      st.tracks.front().matched_this_frame &&
                      dec.engage_gimbal && dec.active_track_id == outpost_id &&
                      dec.last_update_ns == t_ns,
                      "outpost failed to smoothly reacquire same track after 0.36s blind gap");
            }
            if (dec.state == DecisionState::Locked && dec.active_track_id == outpost_id) {
                locked = true;
            }
            advance_state(x, dt);
            t_ns += 20'000'000ULL;
        }
        check(locked, "outpost failed to phase-lock after bridging 0.36s blind gap");

        // 阶段 4：超过 outpost_coast_timeout_s (0.50 s) 仍无观测则必须干净删除。
        for (int f = 1; f <= 26; ++f) {  // 0.52 s > 0.50 s
            const auto st = pool.step({}, cam_origin, dt, t_ns, t_ns, engine.active_track_id());
            const auto dec = engine.decide(pool, st, cam_view, dt);
            if (f * dt > app.decision.lock_coast_limit_s + 1e-6) {
                check(!dec.engage_gimbal, "locked outpost engaged beyond lock_coast_limit_s");
            }
            if (f == 26) check(st.tracks.empty(), "outpost track survived past outpost_coast_timeout_s");
            t_ns += 20'000'000ULL;
        }

        // 阶段 5：普通车辆（Infantry3）仍严格遵守 0.20 s 轨池超时，不受 outpost_coast_timeout_s 影响。
        RobotState car = make_car_state({2.5, 0.0, 0.3}, {0, 0, 0}, std::numbers::pi, 0.0);
        for (int f = 0; f < 4; ++f) {
            std::vector<PlateMeasurement> obs;
            append_visible_plates(app.tracker, car, ArmorClass::Infantry3, 0.95F, cam_origin, obs);
            const auto st = pool.step(obs, cam_origin, dt, t_ns, t_ns, engine.active_track_id());
            engine.decide(pool, st, cam_view, dt);
            t_ns += 20'000'000ULL;
        }
        for (int f = 1; f <= 11; ++f) {  // 0.22 s > 0.20 s
            const auto st = pool.step({}, cam_origin, dt, t_ns, t_ns, engine.active_track_id());
            engine.decide(pool, st, cam_view, dt);
            if (f == 11) check(st.tracks.empty(), "normal car leaked into outpost_coast_timeout_s");
            t_ns += 20'000'000ULL;
        }
    }

    // =========================================================================
    // 场景 9（P1-3）：主轨单帧门控拒收时抑制同位新建竞品轨，且不阻塞独立远目标起轨
    // =========================================================================
    {
        TrackPool pool(app.tracker, app.outpost_tracker, app.association, app.track_pool);
        DecisionEngine engine(app.decision);
        RobotState x = make_outpost_state({2.5, 0.0, 0.75}, std::numbers::pi, -0.8 * std::numbers::pi);
        std::uint64_t primary_id = 0;

        for (int f = 0; f < 6; ++f) {
            std::vector<PlateMeasurement> obs;
            append_visible_plates(outpost_cfg, x, ArmorClass::Outpost, 0.95F, cam_origin, obs);
            const auto st = pool.step(obs, cam_origin, f == 0 ? 0.0 : dt, t_ns, t_ns, engine.active_track_id());
            const auto dec = engine.decide(pool, st, cam_view, f == 0 ? 0.0 : dt);
            if (f == 5) primary_id = *dec.active_track_id;
            advance_state(x, dt);
            t_ns += 20'000'000ULL;
        }
        // 连续 2 帧在同板附近注入翻转异常姿态（被主轨拒收）：必须抑制同位新建竞品轨。
        for (int f = 0; f < 2; ++f) {
            std::vector<PlateMeasurement> obs;
            append_visible_plates(outpost_cfg, x, ArmorClass::Outpost, 0.95F, cam_origin, obs);
            check(!obs.empty(), "expected visible plate");
            obs[0].center += cv::Vec3d(0.08, 0.0, -0.03);
            cv::Matx33d flip;
            cv::Rodrigues(cv::Vec3d(0.0, -0.70, 0.0), flip);
            obs[0].rotation = flip * (*obs[0].rotation);
            const auto st = pool.step(obs, cam_origin, dt, t_ns, t_ns, engine.active_track_id());
            const auto dec = engine.decide(pool, st, cam_view, dt);
            check(st.spawned == 0 && st.tracks.size() == 1 && st.tracks.front().id == primary_id,
                  "same-plate rejected glitch spawned a rival track");
            check(dec.active_track_id == primary_id && dec.state == DecisionState::Coasting,
                  "primary track lost during 2-frame glitch");
            advance_state(x, dt);
            t_ns += 20'000'000ULL;
        }
        // 第 3 帧恢复正常观测，且同时在远处（+0.95 m 和 -0.95 m）出现两处独立前哨站：
        // 触发 tracks_ push_back 扩容，验证零悬垂指针、主轨无损重连、两处远目标均正常起轨。
        {
            std::vector<PlateMeasurement> obs;
            append_visible_plates(outpost_cfg, x, ArmorClass::Outpost, 0.95F, cam_origin, obs);
            RobotState far_x = make_outpost_state({2.6, 0.95, 0.75}, std::numbers::pi, 0.0);
            append_visible_plates(outpost_cfg, far_x, ArmorClass::Outpost, 0.95F, cam_origin, obs);
            far_x[1] = -0.95;
            append_visible_plates(outpost_cfg, far_x, ArmorClass::Outpost, 0.95F, cam_origin, obs);
            const auto st = pool.step(obs, cam_origin, dt, t_ns, t_ns, engine.active_track_id());
            const auto dec = engine.decide(pool, st, cam_view, dt);
            check(dec.active_track_id == primary_id && dec.active_matched_this_frame &&
                  st.spawned == 2 && st.tracks.size() == 3,
                  "primary failed to resume or multi-target spawn broke under vector reallocation");
            advance_state(x, dt);
            t_ns += 20'000'000ULL;
        }
    }

    // =========================================================================
    // 场景 10（P1-3 边界）：① 同一 0.70 m 簇内含 <=0.25 m 近点与 >0.25 m 远点时，仅抑制近点、远点照常起轨；
    //         ② 池满触发 erase 淘汰 + push_back 扩容无 UAF；③ 普通车辆不套用前哨站同位抑制。
    // =========================================================================
    {
        auto small_pool_cfg = app.track_pool;
        small_pool_cfg.max_tracks = 2;
        TrackPool pool(app.tracker, app.outpost_tracker, app.association, small_pool_cfg);
        DecisionEngine engine(app.decision);
        RobotState x = make_outpost_state({2.5, 0.0, 0.75}, std::numbers::pi, -0.8 * std::numbers::pi);
        std::uint64_t primary_id = 0;

        for (int f = 0; f < 5; ++f) {
            std::vector<PlateMeasurement> obs;
            append_visible_plates(outpost_cfg, x, ArmorClass::Outpost, 0.95F, cam_origin, obs);
            const auto st = pool.step(obs, cam_origin, f == 0 ? 0.0 : dt, t_ns, t_ns, engine.active_track_id());
            const auto dec = engine.decide(pool, st, cam_view, f == 0 ? 0.0 : dt);
            if (f == 4) primary_id = *dec.active_track_id;
            advance_state(x, dt);
            t_ns += 20'000'000ULL;
        }
        // 在同一 0.70 m 聚类半径内放一个 <=0.25 m 翻转近点（应被抑制）与一个 0.50 m 远点（应独立起轨）。
        {
            std::vector<PlateMeasurement> obs;
            append_visible_plates(outpost_cfg, x, ArmorClass::Outpost, 0.95F, cam_origin, obs);
            check(!obs.empty(), "expected base plate");
            PlateMeasurement near_glitch = obs[0];
            near_glitch.center += cv::Vec3d(0.08, 0.04, -0.02);  // ~0.09 m <= 0.25 m
            cv::Matx33d flip;
            cv::Rodrigues(cv::Vec3d(0.0, -0.75, 0.0), flip);
            near_glitch.rotation = flip * (*near_glitch.rotation);
            near_glitch.quality = 0.99;  // 故意令近点排序权重更高，检验不会连带吞掉远点

            PlateMeasurement far_same_cluster = obs[0];
            far_same_cluster.center += cv::Vec3d(0.0, 0.50, 0.0);  // 0.50 m > 0.25 m，且距 near_glitch ~0.47 m <= 0.70 m
            far_same_cluster.quality = 0.80;

            const auto st = pool.step({near_glitch, far_same_cluster}, cam_origin, dt,
                                      t_ns, t_ns, engine.active_track_id());
            check(st.spawned == 1 && st.tracks.size() == 2,
                  "far candidate in same 0.70m cluster was wrongly suppressed by near glitch");
            const auto* spawned_track = st.tracks[0].id == primary_id ? &st.tracks[1] : &st.tracks[0];
            check(std::abs(spawned_track->center[1] - 0.50) < 0.15,
                  "spawned track used suppressed near glitch instead of far candidate");
            advance_state(x, dt);
            t_ns += 20'000'000ULL;
        }
        // 池已满（max_tracks=2：primary + 1 tentative），同时注入两处新远目标触发 erase 淘汰 + push_back 扩容。
        {
            std::vector<PlateMeasurement> obs;
            append_visible_plates(outpost_cfg, x, ArmorClass::Outpost, 0.95F, cam_origin, obs);
            RobotState f1 = make_outpost_state({2.6, -1.0, 0.75}, std::numbers::pi, 0.0);
            RobotState f2 = make_outpost_state({2.6,  1.2, 0.75}, std::numbers::pi, 0.0);
            append_visible_plates(outpost_cfg, f1, ArmorClass::Outpost, 0.95F, cam_origin, obs);
            append_visible_plates(outpost_cfg, f2, ArmorClass::Outpost, 0.95F, cam_origin, obs);
            const auto st = pool.step(obs, cam_origin, dt, t_ns, t_ns, engine.active_track_id());
            check(st.tracks.size() == 2, "pool exceeded max_tracks during erase+push_back");
            t_ns += 20'000'000ULL;
        }
        // 普通车辆（Infantry3）不套用前哨站同位起轨抑制，保持原有行为。
        {
            TrackPool car_pool(app.tracker, app.outpost_tracker, app.association, app.track_pool);
            DecisionEngine car_eng(app.decision);
            RobotState car = make_car_state({2.5, 0.0, 0.3}, {0, 0, 0}, std::numbers::pi, 0.0);
            for (int f = 0; f < 4; ++f) {
                std::vector<PlateMeasurement> obs;
                append_visible_plates(app.tracker, car, ArmorClass::Infantry3, 0.95F, cam_origin, obs);
                const auto st = car_pool.step(obs, cam_origin, f == 0 ? 0.0 : dt, t_ns, t_ns, car_eng.active_track_id());
                car_eng.decide(car_pool, st, cam_view, f == 0 ? 0.0 : dt);
                t_ns += 20'000'000ULL;
            }
            std::vector<PlateMeasurement> obs;
            append_visible_plates(app.tracker, car, ArmorClass::Infantry3, 0.95F, cam_origin, obs);
            obs[0].center += cv::Vec3d(0.08, 0.0, -0.02);
            cv::Matx33d flip;
            cv::Rodrigues(cv::Vec3d(0.0, -0.90, 0.0), flip);
            obs[0].rotation = flip * (*obs[0].rotation);
            const auto st = car_pool.step(obs, cam_origin, dt, t_ns, t_ns, car_eng.active_track_id());
            check(st.spawned == 1 && st.tracks.size() == 2,
                  "normal car should not be affected by outpost-only spawn suppression");
        }
        // 开启 protect_default_primary 后，在锁四板车主轨也会抑制同位异常观测起竞品轨。
        {
            auto car_pool_cfg = app.track_pool;
            car_pool_cfg.protect_default_primary = true;
            TrackPool car_pool(app.tracker, app.outpost_tracker, app.association,
                               car_pool_cfg, app.outpost_association);
            DecisionEngine car_eng(app.decision);
            RobotState car = make_car_state({2.5, 0.0, 0.3}, {0, 0, 0}, std::numbers::pi, 0.0);
            for (int f = 0; f < 4; ++f) {
                std::vector<PlateMeasurement> obs;
                append_visible_plates(app.tracker, car, ArmorClass::Infantry3, 0.95F, cam_origin, obs);
                const auto st = car_pool.step(obs, cam_origin, f == 0 ? 0.0 : dt, t_ns, t_ns, car_eng.active_track_id());
                car_eng.decide(car_pool, st, cam_view, f == 0 ? 0.0 : dt);
                t_ns += 20'000'000ULL;
            }
            std::vector<PlateMeasurement> obs;
            append_visible_plates(app.tracker, car, ArmorClass::Infantry3, 0.95F, cam_origin, obs);
            obs[0].center += cv::Vec3d(0.08, 0.0, -0.02);
            cv::Matx33d flip;
            cv::Rodrigues(cv::Vec3d(0.0, -0.90, 0.0), flip);
            obs[0].rotation = flip * (*obs[0].rotation);
            const auto st = car_pool.step(obs, cam_origin, dt, t_ns, t_ns, car_eng.active_track_id());
            check(st.spawned == 0 && st.tracks.size() == 1,
                  "protect_default_primary should suppress duplicate spawn on locked car");
        }
        // 验证四板车与前哨站解耦配置加载及按目标自动选用：
        // 1) association_outpost 与 gimbal.aim_outpost 已加载且与四板车独立；
        // 2) decision.outpost_lock_coast_limit_s 仅作用于前哨站，不影响四板车滑行上限。
        {
            check(app.outpost_association.has_value(), "association_outpost should load from YAML");
            check(app.gimbal.outpost_aim.has_value(), "gimbal.aim_outpost should load from YAML");
            check(std::abs(app.gimbal.aim_for(ArmorClass::Infantry3).min_view_cosine -
                           app.gimbal.aim.min_view_cosine) < 1e-9,
                  "car should select default aim config");
            check(std::abs(app.gimbal.aim_for(ArmorClass::Outpost).min_view_cosine -
                           app.gimbal.outpost_aim->min_view_cosine) < 1e-9,
                  "outpost should select outpost aim config");
            check(app.gimbal.aim.min_view_cosine > app.gimbal.outpost_aim->min_view_cosine,
                  "car aim min_view_cosine should be decoupled from outpost");

            auto dec_cfg = app.decision;
            dec_cfg.lock_coast_limit_s = 0.06;
            dec_cfg.outpost_lock_coast_limit_s = 0.20;
            TrackPool pool(app.tracker, app.outpost_tracker, app.association,
                           app.track_pool, app.outpost_association);
            DecisionEngine eng(dec_cfg);
            RobotState car = make_car_state({2.5, 0.0, 0.3}, {0, 0, 0}, std::numbers::pi, 0.0);
            for (int f = 0; f < 4; ++f) {
                std::vector<PlateMeasurement> obs;
                append_visible_plates(app.tracker, car, ArmorClass::Infantry3, 0.95F, cam_origin, obs);
                const auto st = pool.step(obs, cam_origin, f == 0 ? 0.0 : dt, t_ns, t_ns, eng.active_track_id());
                eng.decide(pool, st, cam_view, f == 0 ? 0.0 : dt);
                t_ns += 20'000'000ULL;
            }
            // 连续 4 帧无观测（0.08 s > 0.06 s，但 < 0.20 s）：四板车应按自身上限进入 LOST。
            DecisionOutput last_out;
            for (int f = 0; f < 4; ++f) {
                const auto st = pool.step({}, cam_origin, dt, t_ns, t_ns, eng.active_track_id());
                last_out = eng.decide(pool, st, cam_view, dt);
                t_ns += 20'000'000ULL;
            }
            check(last_out.state == DecisionState::Lost,
                  "car should respect its own lock_coast_limit_s independently of outpost_lock_coast_limit_s");
        }
    }

    std::cout << "decision_pipeline_test passed\n";
    return 0;
}
