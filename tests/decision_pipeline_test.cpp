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

    std::cout << "decision_pipeline_test passed\n";
    return 0;
}
