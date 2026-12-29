#include "aim_reference.hpp"
#include "app_config.hpp"
#include "observation_frame.hpp"
#include "target_tracker.hpp"

#include <Eigen/Geometry>
#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <numbers>
#include <source_location>
#include <stdexcept>

using namespace ekf;

namespace {

void check(bool ok, const char* msg, std::source_location at = std::source_location::current()) {
    if (!ok) {
        throw std::runtime_error(std::string(msg) + " at line " + std::to_string(at.line()));
    }
}

cv::Matx33d to_cv(const Eigen::Matrix3d& m) {
    cv::Matx33d out;
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) out(r, c) = m(r, c);
    return out;
}

// 独立正运动学真值：含错高槽位 height_offset 与负倾角 mount_pitch。
PredictedPlate oracle_plate(const TrackerConfig& c, const RobotState& x, int ref_group, std::size_t slot) {
    const auto& s = c.slots[slot];
    const Eigen::Matrix3d body = (Eigen::AngleAxisd(x[15], Eigen::Vector3d::UnitY()) *
                                  Eigen::AngleAxisd(x[16], Eigen::Vector3d::UnitX()) *
                                  Eigen::AngleAxisd(x[9], Eigen::Vector3d::UnitZ())).toRotationMatrix();
    const double r = x[12] + s.group * x[13];
    const double z_local = s.height_offset + (s.group - ref_group) * x[14];
    const Eigen::Vector3d p = Eigen::Vector3d(x.data()) +
        body * Eigen::Vector3d(r * std::cos(s.azimuth), r * std::sin(s.azimuth), z_local);
    const Eigen::Vector3d normal(std::cos(s.mount_pitch) * std::cos(s.azimuth),
                                 std::cos(s.mount_pitch) * std::sin(s.azimuth),
                                 std::sin(s.mount_pitch));
    const Eigen::Vector3d right(-std::sin(s.azimuth), std::cos(s.azimuth), 0.0);
    const Eigen::Vector3d down = right.cross(normal);
    Eigen::Matrix3d mount;
    mount.col(0) = right;
    mount.col(1) = down;
    mount.col(2) = -normal;
    return {{p[0], p[1], p[2]}, to_cv(body * mount), {}};
}

}  // namespace

int main(int argc, char** argv) {
    check(argc == 2, "expected config yaml path");
    const auto app = load_config(argv[1]);
    check(app.outpost_tracker.has_value(), "missing tracker_outpost");
    const auto& outpost_cfg = *app.outpost_tracker;
    check(TargetTracker::has_asymmetric_heights(outpost_cfg), "outpost should be asymmetric in height");
    check(!TargetTracker::has_asymmetric_heights(app.tracker), "default 4-plate tracker should be height-symmetric");

    // 1. 数值差分校验错高三板前哨站的观测模型与雅可比。
    RobotState x = RobotState::Zero();
    x.head<3>() << 3.5, 0.1, 0.6;
    x[10] = 0.8 * std::numbers::pi;
    x[12] = 0.275;
    double worst = 0.0;
    for (double yaw : {-2.5, -0.4, 1.3}) {
        for (double pitch : {-0.1, 0.08}) {
            for (double roll : {-0.07, 0.09}) {
                for (std::size_t slot = 0; slot < outpost_cfg.slots.size(); ++slot) {
                    x[9] = yaw;
                    x[15] = pitch;
                    x[16] = roll;
                    const auto actual = robot_plate_model(outpost_cfg, x, 0, slot);
                    const auto expected = oracle_plate(outpost_cfg, x, 0, slot);
                    check(cv::norm(actual.center - expected.center) < 1e-12 &&
                          cv::norm(cv::Mat(actual.rotation - expected.rotation)) < 1e-12,
                          "outpost plate kinematics mismatch");
                    constexpr double eps = 1e-6;
                    for (int col = 0; col < kStateSize; ++col) {
                        RobotState hi = x, lo = x;
                        hi[col] += eps;
                        lo[col] -= eps;
                        const auto plus = oracle_plate(outpost_cfg, hi, 0, slot);
                        const auto minus = oracle_plate(outpost_cfg, lo, 0, slot);
                        const auto dp = (plus.center - minus.center) / (2 * eps);
                        const auto dr = (plus.rotation - minus.rotation) * actual.rotation.t() * (1.0 / (2 * eps));
                        Eigen::Matrix<double, 6, 1> num;
                        for (int r = 0; r < 3; ++r) num[r] = dp[r];
                        num[3] = (dr(2, 1) - dr(1, 2)) * 0.5;
                        num[4] = (dr(0, 2) - dr(2, 0)) * 0.5;
                        num[5] = (dr(1, 0) - dr(0, 1)) * 0.5;
                        worst = std::max(worst, (num - actual.jacobian.col(col)).cwiseAbs().maxCoeff());
                    }
                }
            }
        }
    }
    check(worst < 1e-7, "outpost observation Jacobian mismatch");
    std::cout << "outpost_jacobian_max_abs_error=" << worst << '\n';

    // 2. 全 6 组组合测试（3 种首见板相位 × 顺/逆时针 0.8π rad/s 旋转）下的自动相位锁定与瞄准轨迹生成。
    PnPSolver pnp(app.pnp);
    ObservationFrame obs_frame(app.camera);
    const CameraTransform camera{{0, 0, 1, -1, 0, 0, 0, -1, 0}, {0.0, 0.0, 0.0}, std::nullopt};
    const float hw = static_cast<float>(app.pnp.width_m * 0.5);
    const float hh = static_cast<float>(app.pnp.height_m * 0.5);
    const std::vector<cv::Point3f> model{{-hw, -hh, 0}, {-hw, hh, 0}, {hw, hh, 0}, {hw, -hh, 0}};
    const cv::Vec3d true_center(3.2, 0.15, 0.55);  // 中板中心位于 0.55 m（低 0.448、高 0.652）

    for (double omega : {0.8 * std::numbers::pi, -0.8 * std::numbers::pi}) {
        for (std::size_t start_slot = 0; start_slot < 3; ++start_slot) {
            // 令 start_slot 在 t=0 时正对相机（方位角 = π）。
            const double yaw0 = wrap_angle(std::numbers::pi - outpost_cfg.slots[start_slot].azimuth);
            TargetTracker target_tracker(app.tracker, outpost_cfg, app.association);
            constexpr double dt = 1.0 / 60.0;
            bool saw_multi_hypothesis = false;
            int lock_tick = -1;
            int total_updates = 0;

            for (int tick = 0; tick < 270; ++tick) {
                const double t = tick * dt;
                RobotState truth = RobotState::Zero();
                truth[0] = true_center[0];
                truth[1] = true_center[1];
                truth[2] = true_center[2];
                truth[9] = wrap_angle(yaw0 + omega * t);
                truth[10] = omega;
                truth[12] = 0.275;

                const PosePriors priors(app.pnp, camera, target_tracker.active_tracker(), dt, true);
                std::vector<PlateMeasurement> observed;
                for (std::size_t slot = 0; slot < 3; ++slot) {
                    const auto plate = oracle_plate(outpost_cfg, truth, 0, slot);
                    const auto normal = plate.outward_normal();
                    const auto view = camera.origin - plate.center;
                    if (normal.dot(view) / cv::norm(view) < 0.42) continue;

                    cv::Vec3d rvec;
                    cv::Rodrigues(camera.rotation.t() * plate.rotation, rvec);
                    const cv::Vec3d tvec = camera.rotation.t() * (plate.center - camera.origin);
                    std::vector<cv::Point2f> projected;
                    cv::projectPoints(model, rvec, tvec, app.pnp.camera_matrix, app.pnp.distortion, projected);

                    ArmorDetection det;
                    det.confidence = 1.0F;
                    det.light_refined = true;
                    det.armor_class = ArmorClass::Outpost;
                    det.class_confidence = 0.96F;
                    for (int k = 0; k < 4; ++k) {
                        det.keypoints[k] = projected[k] + cv::Point2f(
                            0.12F * std::sin(static_cast<float>(tick * 0.7 + k)),
                            0.12F * std::cos(static_cast<float>(tick * 0.3 + k)));
                    }
                    det.box = cv::boundingRect(std::vector<cv::Point2f>(det.keypoints.begin(), det.keypoints.end()));
                    const auto solved = pnp.solve(det, priors.nearest(det), priors.yaw_constraint());
                    check(solved.has_value(), "outpost projected PnP rejected");
                    cv::Matx33d rot;
                    cv::Rodrigues(solved->pose.rvec, rot);
                    auto meas = obs_frame.measurement(*solved, camera, camera.rotation * rot);
                    meas.armor_class = ArmorClass::Outpost;
                    meas.class_confidence = 0.96F;
                    observed.push_back(std::move(meas));
                }

                // 同时注入一个其他类别（3 号步兵）的干扰观测，验证锁定前哨站时会被忽略。
                if (!observed.empty() && tick > 5) {
                    PlateMeasurement distractor = observed.front();
                    distractor.center += cv::Vec3d(0.0, 0.8, -0.3);
                    distractor.armor_class = ArmorClass::Infantry3;
                    observed.push_back(distractor);
                }

                const auto step = target_tracker.step(observed, camera.origin, dt);
                check(step.reset_reason == nullptr, "unexpected outpost tracker reset");
                if (tick == 0) {
                    saw_multi_hypothesis = (step.active_hypotheses == 3 && !step.phase_locked);
                    // 锁相前云台控制视图保留原始槽位编号，但仅允许瞄准当前可见单板。
                    const auto ctrl = target_tracker.control_tracker();
                    check(ctrl.slot_count() == 3 && ctrl.restricted_slot().has_value(),
                          "pre-lock control_tracker did not restrict to single original slot");
                    AimReferenceGenerator pre_aim(app.gimbal.aim);
                    const auto pre_refs = pre_aim.generate(ctrl, 1, 1, 20, 0.01, {camera.origin, {}}, 0.0, true);
                    for (const auto& s : pre_refs) {
                        check(static_cast<std::size_t>(s.slot) == *ctrl.restricted_slot(),
                              "pre-lock aim jumped to unconfirmed staggered slot");
                    }
                }
                if (step.associated > 0) ++total_updates;
                if (lock_tick < 0 && step.phase_locked) lock_tick = tick;
            }

            check(saw_multi_hypothesis, "outpost did not start with 3 phase hypotheses");
            check(target_tracker.phase_locked(), "outpost failed to lock onto unique phase");
            check(target_tracker.is_outpost() && target_tracker.active_tracker().slot_count() == 3,
                  "active tracker is not 3-slot outpost");
            check(target_tracker.control_tracker().slot_count() == 3 &&
                  !target_tracker.control_tracker().restricted_slot().has_value(),
                  "locked control_tracker did not unlock all 3 outpost slots");
            check(total_updates > 240, "too many missed frames during outpost tracking");

            const auto& locked = target_tracker.active_tracker();
            const double center_err = cv::norm(locked.center() - true_center);
            const double omega_err = std::abs(locked.snapshot()->state[10] - omega);
            std::cout << "omega=" << omega << " start_slot=" << start_slot
                      << " lock_tick=" << lock_tick << " center_err=" << center_err
                      << " omega_err=" << omega_err << '\n';
            // 错高相位若锁定错误，z 误差至少为 10.2 cm，因此 4 cm 门槛严格验证了正确相位。
            check(center_err < 0.04, "locked outpost center drifted (wrong height phase?)");
            check(omega_err < 0.25, "locked outpost angular velocity error too large");

            // 3. 验证 AimReferenceGenerator 在 3 板错高模型上正常生成 400 ms 预测参考轨迹。
            AimReferenceGenerator aim(app.gimbal.aim);
            const auto refs = aim.generate(locked, 1, 1, 40, 0.01, {camera.origin, {}}, 0.0, true);
            check(refs.size() == 40, "outpost aim reference horizon incomplete");
            for (const auto& sample : refs) {
                check(sample.slot >= 0 && sample.slot < 3, "outpost aim slot out of range");
                const auto expected = locked.predicted_plate(sample.slot,
                    (sample.launch_ns - 1) * 1e-9 + sample.flight_seconds);
                check(cv::norm(sample.target_position - expected.center) < 1e-9,
                      "outpost aim reference target position mismatch");
            }
        }
    }

    // 4. 验证四板步兵类别会自动选择 4 槽默认模型且无需多假设。
    {
        TargetTracker car_tracker(app.tracker, outpost_cfg, app.association);
        const double pitch = 15.0 * std::numbers::pi / 180.0;
        const cv::Matx33d front(0, -std::sin(pitch), std::cos(pitch),
                                -1, 0, 0,
                                0, -std::cos(pitch), -std::sin(pitch));
        PlateMeasurement car_obs{{3.0, 0.0, 0.0}, std::numbers::pi, 1.0, front};
        car_obs.armor_class = ArmorClass::Infantry3;
        car_obs.class_confidence = 0.95F;
        const auto step = car_tracker.step({car_obs}, camera.origin, 0.0);
        check(step.initialized_this_frame && step.phase_locked && step.active_hypotheses == 1,
              "4-plate car should lock immediately with 1 hypothesis");
        check(!car_tracker.is_outpost() && car_tracker.active_tracker().slot_count() == 4,
              "Infantry3 did not select 4-plate tracker");
    }

    // 5. 对抗回归：首帧 Unknown 或首帧误判为 Infantry3，后续持续收到 Outpost 时必须自动切换为三板前哨站并锁相。
    for (ArmorClass first_frame_class : {ArmorClass::Unknown, ArmorClass::Infantry3}) {
        const double omega = 0.8 * std::numbers::pi;
        const double yaw0 = wrap_angle(std::numbers::pi - outpost_cfg.slots[1].azimuth);
        TargetTracker recovering(app.tracker, outpost_cfg, app.association);
        constexpr double dt = 1.0 / 60.0;
        bool switched = false;

        for (int tick = 0; tick < 240; ++tick) {
            const double t = tick * dt;
            RobotState truth = RobotState::Zero();
            truth[0] = true_center[0];
            truth[1] = true_center[1];
            truth[2] = true_center[2];
            truth[9] = wrap_angle(yaw0 + omega * t);
            truth[10] = omega;
            truth[12] = 0.275;

            std::vector<PlateMeasurement> observed;
            for (std::size_t slot = 0; slot < 3; ++slot) {
                const auto plate = oracle_plate(outpost_cfg, truth, 0, slot);
                const auto normal = plate.outward_normal();
                const auto view = camera.origin - plate.center;
                if (normal.dot(view) / cv::norm(view) < 0.42) continue;
                PlateMeasurement m{plate.center, std::atan2(normal[1], normal[0]), 1.0, plate.rotation};
                m.armor_class = (tick == 0) ? first_frame_class : ArmorClass::Outpost;
                m.class_confidence = (tick == 0 && first_frame_class == ArmorClass::Unknown) ? 0.0F : 0.95F;
                observed.push_back(m);
            }
            const auto step = recovering.step(observed, camera.origin, dt);
            if (tick == 0) {
                check(!recovering.is_outpost() && recovering.active_tracker().slot_count() == 4,
                      "first frame should start in 4-plate fallback");
            }
            if (step.class_switched) switched = true;
        }
        check(switched, "TargetTracker never switched from initial wrong/unknown class to outpost");
        check(recovering.is_outpost() && recovering.phase_locked() &&
              recovering.active_tracker().slot_count() == 3,
              "TargetTracker did not lock 3-plate outpost after class recovery");
        check(cv::norm(recovering.active_tracker().center() - true_center) < 0.04,
              "recovered outpost center error too large");
    }

    // 6. 第二轮反例 A：4 米外干扰目标不得抢走正在稳定跟踪的 Unknown 目标。
    {
        TargetTracker tracker(app.tracker, outpost_cfg, app.association);
        const double pitch = 15.0 * std::numbers::pi / 180.0;
        const cv::Matx33d car_rot(0, -std::sin(pitch), std::cos(pitch),
                                  -1, 0, 0,
                                  0, -std::cos(pitch), -std::sin(pitch));
        PlateMeasurement primary{{3.0, 0.0, 0.0}, std::numbers::pi, 1.0, car_rot};
        primary.armor_class = ArmorClass::Unknown;
        PlateMeasurement distractor{{3.0, 4.0, 0.0}, std::numbers::pi, 1.0, car_rot};
        distractor.armor_class = ArmorClass::Outpost;
        distractor.class_confidence = 0.99F;

        for (int tick = 0; tick < 20; ++tick) {
            std::vector<PlateMeasurement> frame_obs{primary};
            if (tick >= 1) frame_obs.push_back(distractor);
            const auto step = tracker.step(frame_obs, camera.origin, 1.0 / 60.0);
            check(!step.class_switched && !tracker.is_outpost(),
                  "distant outpost distractor hijacked actively tracked unknown target");
            check(std::abs(tracker.active_tracker().center()[1]) < 0.1,
                  "tracker center jumped toward distant distractor");
        }
    }

    // 7. 第二轮反例 B：非连续间断帧（仅第 1,3,5,7,9,11 帧出现）不得触发连续确认切模型。
    {
        TargetTracker tracker(app.tracker, outpost_cfg, app.association);
        const double pitch = 15.0 * std::numbers::pi / 180.0;
        const cv::Matx33d car_rot(0, -std::sin(pitch), std::cos(pitch),
                                  -1, 0, 0,
                                  0, -std::cos(pitch), -std::sin(pitch));
        PlateMeasurement init_obs{{3.0, 0.0, 0.0}, std::numbers::pi, 1.0, car_rot};
        init_obs.armor_class = ArmorClass::Infantry3;
        init_obs.class_confidence = 0.95F;
        check(tracker.step({init_obs}, camera.origin, 0.0).initialized_this_frame, "init failed");

        PlateMeasurement alt_obs = init_obs;
        alt_obs.armor_class = ArmorClass::Outpost;
        alt_obs.class_confidence = 0.98F;
        for (int tick = 1; tick <= 12; ++tick) {
            std::vector<PlateMeasurement> obs;
            if (tick % 2 == 1) obs.push_back(alt_obs);  // 隔帧出现，从不连续
            const auto step = tracker.step(obs, camera.origin, 1.0 / 60.0);
            check(!step.class_switched && !tracker.is_outpost(),
                  "non-consecutive frames triggered class override");
        }
    }

    // 8. 第二轮反例 C：输入排列无关性（严格传递全序比较，3 目标全部 6 种排列结果完全一致）。
    {
        const double pitch = 15.0 * std::numbers::pi / 180.0;
        const cv::Matx33d car_rot(0, -std::sin(pitch), std::cos(pitch),
                                  -1, 0, 0,
                                  0, -std::cos(pitch), -std::sin(pitch));
        PlateMeasurement a{{3.0, 0.0, 0.0}, std::numbers::pi, 0.3, car_rot};
        a.armor_class = ArmorClass::Infantry3; a.class_confidence = 0.96F;
        PlateMeasurement b{{3.0, 1.0, 0.0}, std::numbers::pi, 0.6, car_rot};
        b.armor_class = ArmorClass::Hero; b.class_confidence = 0.92F;
        PlateMeasurement c{{3.0, 2.0, 0.0}, std::numbers::pi, 0.9, car_rot};
        c.armor_class = ArmorClass::Guard; c.class_confidence = 0.88F;

        std::array<int, 3> perm{0, 1, 2};
        const std::array<PlateMeasurement, 3> pool{a, b, c};
        std::optional<ArmorClass> expected_winner;
        do {
            TargetTracker tt(app.tracker, outpost_cfg, app.association);
            tt.step({pool[perm[0]], pool[perm[1]], pool[perm[2]]}, camera.origin, 0.0);
            if (!expected_winner) expected_winner = tt.locked_class();
            else check(tt.locked_class() == *expected_winner, "class selection depended on input permutation");
        } while (std::next_permutation(perm.begin(), perm.end()));
    }

    // 9. 第三轮反例 A：35 cm 近距离更高质同类干扰目标不得在升级切模型时抢走原目标。
    {
        TargetTracker tracker(app.tracker, outpost_cfg, app.association);
        const double pitch = -15.0 * std::numbers::pi / 180.0;
        const cv::Matx33d out_rot(0, -std::sin(pitch), std::cos(pitch),
                                  -1, 0, 0,
                                  0, -std::cos(pitch), -std::sin(pitch));
        PlateMeasurement primary{{3.0, 0.0, 0.55}, std::numbers::pi, 0.75, out_rot};
        primary.armor_class = ArmorClass::Unknown;
        check(tracker.step({primary}, camera.origin, 0.0).initialized_this_frame, "init failed");

        primary.armor_class = ArmorClass::Outpost;
        primary.class_confidence = 0.96F;
        PlateMeasurement close_distractor{{3.0, 0.35, 0.55}, std::numbers::pi, 0.99, out_rot};
        close_distractor.armor_class = ArmorClass::Outpost;
        close_distractor.class_confidence = 0.96F;

        bool switched = false;
        for (int tick = 1; tick <= 4; ++tick) {
            const auto step = tracker.step({primary, close_distractor}, camera.origin, 1.0 / 60.0);
            check(!step.matches.empty() && step.matches[0].observation == 0,
                  "matched or switched to rejected 35 cm distractor");
            check(std::abs(tracker.active_tracker().center()[1]) < 0.08,
                  "center jumped to 35 cm distractor during model switch");
            if (step.class_switched) switched = true;
        }
        check(switched && tracker.is_outpost(), "primary target did not upgrade to outpost");
    }

    // 10. 第三轮反例 B：相距 70 cm、每 10 ms 交替出现的两个候选不得联合骗过连续纠错。
    {
        TargetTracker tracker(app.tracker, outpost_cfg, app.association);
        const double pitch = 15.0 * std::numbers::pi / 180.0;
        const cv::Matx33d car_rot(0, -std::sin(pitch), std::cos(pitch),
                                  -1, 0, 0,
                                  0, -std::cos(pitch), -std::sin(pitch));
        PlateMeasurement init_obs{{3.0, 0.0, 0.0}, std::numbers::pi, 1.0, car_rot};
        init_obs.armor_class = ArmorClass::Infantry3;
        init_obs.class_confidence = 0.95F;
        check(tracker.step({init_obs}, camera.origin, 0.0).initialized_this_frame, "init failed");

        for (int tick = 1; tick <= 10; ++tick) {
            PlateMeasurement jump_obs = init_obs;
            jump_obs.center[1] = (tick % 2 == 1) ? 0.35 : -0.35;
            jump_obs.armor_class = ArmorClass::Outpost;
            jump_obs.class_confidence = 0.98F;
            const auto step = tracker.step({jump_obs}, camera.origin, 0.01);
            check(!step.class_switched && !tracker.is_outpost(),
                  "alternating 70 cm candidates fooled consecutive class override");
        }
    }

    // 11. 第三轮反例 C：切换帧的 matches 必须保留原始观测下标（下标 0 为远处干扰，下标 1 为真实目标）。
    for (ArmorClass first_class : {ArmorClass::Unknown, ArmorClass::Infantry3}) {
        TargetTracker tracker(app.tracker, outpost_cfg, app.association);
        const double pitch = -15.0 * std::numbers::pi / 180.0;
        const cv::Matx33d rot(0, -std::sin(pitch), std::cos(pitch),
                              -1, 0, 0,
                              0, -std::cos(pitch), -std::sin(pitch));
        PlateMeasurement far_distractor{{3.0, 4.0, 0.55}, std::numbers::pi, 0.99, rot};
        far_distractor.armor_class = ArmorClass::Outpost;
        far_distractor.class_confidence = 0.99F;

        PlateMeasurement real_target{{3.0, 0.0, 0.55}, std::numbers::pi, 0.85, rot};
        real_target.armor_class = first_class;
        real_target.class_confidence = first_class == ArmorClass::Unknown ? 0.0F : 0.95F;
        check(tracker.step({real_target}, camera.origin, 0.0).initialized_this_frame, "init failed");

        real_target.armor_class = ArmorClass::Outpost;
        real_target.class_confidence = 0.96F;
        bool switched = false;
        for (int tick = 1; tick <= 8; ++tick) {
            // 故意将远处干扰放下标 0，真实目标放下标 1。
            const auto step = tracker.step({far_distractor, real_target}, camera.origin, 1.0 / 60.0);
            if (step.class_switched) {
                switched = true;
                check(step.matches.size() == 1 && step.matches[0].observation == 1,
                      "class_switched match recorded wrong observation index");
                check(std::abs(tracker.active_tracker().center()[1]) < 0.08,
                      "switched tracker jumped to index-0 distractor");
                break;
            }
        }
        check(switched, "expected class switch with preserved original observation index");
    }

    // 12. 第四轮反例 A：统一初始化评分与同类别排列无关性（不再被低综合分同类别观测替换，且同分排列一致）。
    {
        const double pitch = 15.0 * std::numbers::pi / 180.0;
        const cv::Matx33d car_rot(0, -std::sin(pitch), std::cos(pitch),
                                  -1, 0, 0,
                                  0, -std::cos(pitch), -std::sin(pitch));
        PlateMeasurement a{{3.0, 0.0, 0.0}, std::numbers::pi, 0.80, car_rot};
        a.armor_class = ArmorClass::Infantry3; a.class_confidence = 0.99F;  // score = 1.192 (highest)
        PlateMeasurement b{{3.0, 2.0, 0.0}, std::numbers::pi, 0.85, car_rot};
        b.armor_class = ArmorClass::Infantry3; b.class_confidence = 0.71F;  // score = 1.0285 (lowest)
        PlateMeasurement c{{3.0, 4.0, 0.0}, std::numbers::pi, 0.78, car_rot};
        c.armor_class = ArmorClass::Hero; c.class_confidence = 0.96F;       // score = 1.1388

        const std::array<PlateMeasurement, 3> pool{a, b, c};
        std::array<int, 3> perm{0, 1, 2};
        do {
            TargetTracker tt(app.tracker, outpost_cfg, app.association);
            const auto step = tt.step({pool[perm[0]], pool[perm[1]], pool[perm[2]]}, camera.origin, 0.0);
            check(step.initialized_this_frame && tt.locked_class() == ArmorClass::Infantry3,
                  "unified init picked wrong class");
            check(std::abs(tt.active_tracker().center()[1]) < 0.05,
                  "RobotTracker::initialize overrode unified best seed with lower-scoring same-class candidate");
        } while (std::next_permutation(perm.begin(), perm.end()));

        // 同类别、同质量、同置信度的两个候选，交换输入顺序必须锁定到完全相同的目标中心。
        PlateMeasurement eq1{{3.0, 0.0, 0.0}, std::numbers::pi, 0.85, car_rot};
        eq1.armor_class = ArmorClass::Infantry3; eq1.class_confidence = 0.90F;
        PlateMeasurement eq2{{3.0, 2.0, 0.0}, std::numbers::pi, 0.85, car_rot};
        eq2.armor_class = ArmorClass::Infantry3; eq2.class_confidence = 0.90F;
        TargetTracker t1(app.tracker, outpost_cfg, app.association);
        TargetTracker t2(app.tracker, outpost_cfg, app.association);
        t1.step({eq1, eq2}, camera.origin, 0.0);
        t2.step({eq2, eq1}, camera.origin, 0.0);
        check(cv::norm(t1.active_tracker().center() - t2.active_tracker().center()) < 1e-9,
              "same-class equal-score target selection depended on input order");
    }

    // 13. 第四轮反例 B：高频小幅往返跳变（±7cm@100FPS 与 ±4cm@200FPS）在刚初始化和稳定跟踪后均不得触发切换。
    for (int warmup_frames : {0, 100}) {
        for (const auto& [amp, dt_osc] : std::vector<std::pair<double, double>>{{0.07, 0.01}, {0.04, 0.005}}) {
            TargetTracker tracker(app.tracker, outpost_cfg, app.association);
            const double pitch = 15.0 * std::numbers::pi / 180.0;
            const cv::Matx33d car_rot(0, -std::sin(pitch), std::cos(pitch),
                                      -1, 0, 0,
                                      0, -std::cos(pitch), -std::sin(pitch));
            PlateMeasurement init_obs{{3.0, 0.0, 0.0}, std::numbers::pi, 1.0, car_rot};
            init_obs.armor_class = ArmorClass::Infantry3;
            init_obs.class_confidence = 0.95F;
            check(tracker.step({init_obs}, camera.origin, 0.0).initialized_this_frame, "init failed");
            for (int w = 0; w < warmup_frames; ++w) {
                tracker.step({init_obs}, camera.origin, dt_osc);
            }
            for (int tick = 1; tick <= 12; ++tick) {
                PlateMeasurement osc = init_obs;
                osc.center[1] = (tick % 2 == 1) ? amp : -amp;
                osc.armor_class = ArmorClass::Outpost;
                osc.class_confidence = 0.98F;
                const auto step = tracker.step({osc}, camera.origin, dt_osc);
                check(!step.class_switched && !tracker.is_outpost(),
                      "high-frequency alternating oscillation fooled pending continuity check");
            }
        }
    }

    // 14. 第四轮反例 C：长遮挡（600ms/800ms）导致协方差扩张后，远处新目标不得误触发原目标类别纠错。
    for (const auto& [occlude_s, offset_y] : std::vector<std::pair<double, double>>{{0.6, 0.35}, {0.8, 1.0}, {0.8, 1.5}}) {
        TargetTracker tracker(app.tracker, outpost_cfg, app.association);
        const double pitch = 15.0 * std::numbers::pi / 180.0;
        const cv::Matx33d car_rot(0, -std::sin(pitch), std::cos(pitch),
                                  -1, 0, 0,
                                  0, -std::cos(pitch), -std::sin(pitch));
        PlateMeasurement car_obs{{3.0, 0.0, 0.0}, std::numbers::pi, 1.0, car_rot};
        car_obs.armor_class = ArmorClass::Infantry3;
        car_obs.class_confidence = 0.95F;
        check(tracker.step({car_obs}, camera.origin, 0.0).initialized_this_frame, "init failed");
        for (int w = 0; w < 100; ++w) {
            tracker.step({car_obs}, camera.origin, 0.01);
        }
        // 模拟无观测遮挡
        const int occlude_ticks = static_cast<int>(std::round(occlude_s / 0.01));
        for (int k = 0; k < occlude_ticks; ++k) {
            tracker.step({}, camera.origin, 0.01);
        }
        PlateMeasurement other{{3.0, offset_y, 0.0}, std::numbers::pi, 1.0, car_rot};
        other.armor_class = ArmorClass::Outpost;
        other.class_confidence = 0.98F;
        for (int k = 0; k < 10; ++k) {
            const auto step = tracker.step({other}, camera.origin, 0.01);
            check(!step.class_switched && !tracker.is_outpost(),
                  "occluded tracker falsely overrode class onto distant target");
        }
    }

    // P1-3 回归：未锁相单板连续跟踪期间，3 个错高假设平分时最优假设不得因微弱 NIS 抖动反复翻牌导致中心 Z 跳变。
    {
        TargetTracker hyst_tracker(app.tracker, outpost_cfg, app.association);
        constexpr double hdt = 0.035;
        RobotState truth = RobotState::Zero();
        truth.head<3>() << 2.3, -0.05, 0.78;
        truth[9] = std::numbers::pi + 0.35;
        truth[10] = -0.8 * std::numbers::pi;
        truth[12] = 0.275;
        std::optional<std::size_t> initial_best_slot;
        std::optional<double> prev_center_z;
        int slot_flips = 0;
        int z_jumps = 0;
        for (int k = 0; k < 10; ++k) {
            const auto plate = oracle_plate(outpost_cfg, truth, 0, 0);
            PlateMeasurement m{};
            m.center = plate.center + cv::Vec3d(0.008 * std::sin(k * 1.7), 0.004 * std::cos(k * 2.1),
                                                0.006 * std::sin(k * 1.3));
            cv::Matx33d jitter;
            cv::Rodrigues(cv::Vec3d(0.015 * std::sin(k), 0.02 * std::cos(k * 1.5), 0.01 * std::sin(k * 2.3)), jitter);
            m.rotation = jitter * plate.rotation;
            const cv::Vec3d n = (*m.rotation) * cv::Vec3d(0, 0, -1);
            m.yaw = std::atan2(n[1], n[0]);
            m.quality = 0.9;
            m.armor_class = ArmorClass::Outpost;
            m.class_confidence = 0.99F;
            const auto step = hyst_tracker.step({m}, camera.origin, k == 0 ? 0.0 : hdt);
            check(step.associated == 1 && step.active_hypotheses == 3 && !step.phase_locked,
                  "expected 3-hypothesis single-plate tracking in hysteresis test");
            const std::size_t cur_slot = step.matches.front().slot;
            const double cur_z = hyst_tracker.active_tracker().center()[2];
            if (initial_best_slot && cur_slot != *initial_best_slot) ++slot_flips;
            if (prev_center_z && std::abs(cur_z - *prev_center_z) > 0.08) ++z_jumps;
            initial_best_slot = cur_slot;
            prev_center_z = cur_z;
            truth[9] = wrap_angle(truth[9] + truth[10] * hdt);
        }
        check(slot_flips == 0 && z_jumps == 0,
              "pre-lock hypothesis hysteresis failed: spurious slot flip or center Z jump on single plate");
    }

    std::cout << "outpost_tracker_test passed\n";
    return 0;
}
