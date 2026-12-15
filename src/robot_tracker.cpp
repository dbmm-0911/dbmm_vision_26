// 模块：机器人运动状态的扩展卡尔曼滤波（EKF）。用统一的状态描述底盘运动和四个装甲板槽位。
#include "robot_tracker.hpp"

#include <Eigen/Cholesky>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <opencv2/calib3d.hpp>

namespace ekf {
namespace {

// 状态分量：0–2 为 XYZ 位置，3–5 为速度，6–8 为加速度。
// 9–11 为偏航角、角速度和角加速度。12–14 为基准半径、两组半径差和高度差。
// 15–16 为底盘俯仰和横滚。长度使用米，角度使用弧度，时间使用秒。
constexpr int kYaw = 9;
constexpr int kRadius = 12;
constexpr int kPitch = 15;
constexpr int kRoll = 16;

cv::Matx33d rotation_y(double angle) {
    const double c = std::cos(angle), s = std::sin(angle);
    return {c, 0, s, 0, 1, 0, -s, 0, c};
}

cv::Matx33d rotation_x(double angle) {
    const double c = std::cos(angle), s = std::sin(angle);
    return {1, 0, 0, 0, c, -s, 0, s, c};
}

cv::Matx33d rotation_z(double angle) {
    const double c = std::cos(angle), s = std::sin(angle);
    return {c, -s, 0, s, c, 0, 0, 0, 1};
}

// 将 PnP 板面坐标变换到底盘坐标。先应用安装俯仰，再将板绕底盘 Z 轴转到指定槽位。
cv::Matx33d slot_rotation(const PlateSlot& slot) {
    const double c = std::cos(slot.mount_pitch), s = std::sin(slot.mount_pitch);
    const cv::Matx33d mount(0, s, -c, 1, 0, 0, 0, -c, -s);
    return rotation_z(slot.azimuth) * mount;
}

// 三列依次是 yaw、pitch、roll 增量在跟踪坐标系中的瞬时旋转轴。
cv::Matx33d attitude_axes(double pitch, const cv::Matx33d& tilt) {
    return {tilt(0, 2), 0, std::cos(pitch),
            tilt(1, 2), 1, 0,
            tilt(2, 2), 0, -std::sin(pitch)};
}

constexpr std::array<int, 3> kAttitudeIndices{kYaw, kPitch, kRoll};

template<int N>
void set_diagonal(RobotCovariance& matrix, int start, const cv::Vec<double, N>& stddev) {
    for (int i = 0; i < N; ++i) {
        matrix(start + i, start + i) = stddev[i] * stddev[i];
    }
}

}  // namespace

double wrap_angle(double angle) {
    const double wrapped = std::remainder(angle, 2.0 * std::numbers::pi);
    return wrapped == std::numbers::pi ? -wrapped : wrapped;
}

double mahalanobis_squared(const Eigen::VectorXd& innovation, const Eigen::MatrixXd& covariance) {
    // 通过 Cholesky 分解求解线性方程，计算马氏距离时无需显式求逆。
    const Eigen::LLT<Eigen::MatrixXd> factor(covariance);
    if (factor.info() != Eigen::Success) {
        return std::numeric_limits<double>::infinity();
    }
    const double result = innovation.dot(factor.solve(innovation));
    return std::isfinite(result) && result >= 0.0
        ? result : std::numeric_limits<double>::infinity();
}

RobotTracker::RobotTracker(TrackerConfig config) : config_(config),
    stationary_detector_(config.stationary,{config.measurement_stddev[0],config.measurement_stddev[1],config.measurement_stddev[2]}) {}

std::optional<PlateMatch> RobotTracker::initialize(
    const std::vector<PlateMeasurement>& observations) {
    // 优先使用有完整旋转的观测，按预设槽位反推初始底盘姿态。
    std::optional<std::size_t> seed;
    for (std::size_t i = 0; i < observations.size(); ++i) {
        const auto& candidate = observations[i];
        const bool full_pose = candidate.rotation.has_value();
        if ((full_pose || candidate.yaw) &&
            (!seed || full_pose > observations[*seed].rotation.has_value() ||
             (full_pose == observations[*seed].rotation.has_value() &&
              candidate.quality > observations[*seed].quality))) {
            seed = i;
        }
    }
    if (!seed) {
        return std::nullopt;
    }
    const auto& first = observations[*seed];
    stationary_detector_.reset();
    elapsed_seconds_ = 0;
    last_constraint_seconds_.reset();
    zero_motion_updates_ = 0;

    const auto& slot = config_.slots[config_.initial_slot];
    state_.setZero();
    bool full_pose = false;
    if (first.rotation) {
        // 去掉已知的安装旋转后，按底盘的 Ry(pitch)·Rx(roll)·Rz(yaw) 顺序分解。
        // cos(roll) 接近零时分解退化，此时可退回法向方位角初始化。
        const auto body = *first.rotation * slot_rotation(slot).t();
        const double cos_roll = std::hypot(body(1, 0), body(1, 1));
        if (cos_roll > 1e-3) {
            state_[kYaw] = wrap_angle(std::atan2(body(1, 0), body(1, 1)));
            state_[kPitch] = std::atan2(body(0, 2), body(2, 2));
            state_[kRoll] = std::atan2(-body(1, 2), cos_roll);
            full_pose = true;
        }
    }
    if (!full_pose) {
        if (!first.yaw) {
            return std::nullopt;
        }
        state_[kYaw] = wrap_angle(*first.yaw - slot.azimuth);
    }
    const auto tilt = rotation_y(state_[kPitch]) * rotation_x(state_[kRoll]);
    const auto axes = attitude_axes(state_[kPitch], tilt);
    const double alpha = state_[kYaw] + slot.azimuth;
    const cv::Vec3d radial = tilt * cv::Vec3d(std::cos(alpha), std::sin(alpha), 0);
    const double radius = config_.geometry_mean[0] + slot.group * config_.geometry_mean[1];
    const cv::Vec3d offset = radius * radial;
    // 从实测板中心扣除槽位径向偏移。初始化板所在组定义几何高度的参照。
    const cv::Vec3d center = first.center - offset;
    for (int i = 0; i < 3; ++i) {
        state_[i] = center[i];
        state_[kRadius + i] = config_.geometry_mean[i];
    }
    RobotCovariance independent = RobotCovariance::Zero();
    set_diagonal(independent, 0, cv::Vec3d(config_.measurement_stddev[0],
                                         config_.measurement_stddev[1],
                                         config_.measurement_stddev[2]));
    set_diagonal(independent, 3, config_.velocity_stddev);
    set_diagonal(independent, 6, config_.acceleration_stddev);
    set_diagonal(independent, kYaw + 1, config_.yaw_rate_stddev);
    set_diagonal(independent, kRadius, config_.geometry_stddev);
    // 完整姿态的输入误差是跟踪坐标系里的旋转向量。仅方位角时直接使用欧拉角先验。
    const cv::Vec3d angle_stddev = full_pose ? config_.orientation_stddev
        : cv::Vec3d(config_.measurement_stddev[3], config_.initial_tilt_stddev[0],
                    config_.initial_tilt_stddev[1]);
    const auto from_rotation = full_pose ? axes.inv() : cv::Matx33d::eye();
    const auto input_axes = full_pose ? cv::Matx33d::eye() : axes;
    RobotCovariance from_measurement = RobotCovariance::Identity();
    for (int axis = 0; axis < 3; ++axis) {
        from_measurement(axis, kRadius) = -radial[axis];
        from_measurement(axis, kRadius + 1) = -slot.group * radial[axis];
        const int index = kAttitudeIndices[axis];
        independent(index, index) = angle_stddev[axis] * angle_stddev[axis];
        const cv::Vec3d rotation_axis(input_axes(0, axis), input_axes(1, axis), input_axes(2, axis));
        const cv::Vec3d center_derivative = offset.cross(rotation_axis);
        for (int row = 0; row < 3; ++row) {
            from_measurement(row, index) = center_derivative[row];
            from_measurement(kAttitudeIndices[row], index) = from_rotation(row, axis);
        }
    }
    // 用初始化雅可比传播输入协方差，得到中心位置与姿态、板半径之间的相关性。
    covariance_ = from_measurement * independent * from_measurement.transpose();
    height_group_ = slot.group;
    record_tilt_sample(full_pose);
    return PlateMatch{*seed, config_.initial_slot};
}

RobotCovariance RobotTracker::transition(double seconds) const {
    // 平移和偏航都按恒加速度模型预测，装甲板几何量在预测时保持常量。
    RobotCovariance transition = RobotCovariance::Identity();
    for (int i = 0; i < 3; ++i) {
        transition(i, i + 3) = seconds;
        transition(i, i + 6) = 0.5 * seconds * seconds;
        transition(i + 3, i + 6) = seconds;
    }
    transition(kYaw, kYaw + 1) = seconds;
    transition(kYaw, kYaw + 2) = 0.5 * seconds * seconds;
    transition(kYaw + 1, kYaw + 2) = seconds;
    return transition;
}

RobotCovariance RobotTracker::process_noise(double t) const {
    // 将加速度变化率上的连续白噪声在帧间隔内积分，得到离散过程噪声。
    const double t2 = t * t;
    const double t3 = t2 * t;
    const cv::Matx33d white_jerk(t3 * t2 / 20, t3 * t / 8, t3 / 6,
                                 t3 * t / 8, t3 / 3, t2 / 2,
                                 t3 / 6, t2 / 2, t);
    RobotCovariance noise = RobotCovariance::Zero();
    for (int row = 0; row < 3; ++row) {
        for (int col = 0; col < 3; ++col) {
            for (int axis = 0; axis < 3; ++axis) {
                noise(row * 3 + axis, col * 3 + axis) =
                    white_jerk(row, col) * config_.translation_jerk_density[axis];
            }
            noise(kYaw + row, kYaw + col) = white_jerk(row, col) * config_.yaw_jerk_density;
        }
    }
    // 俯仰和横滚的过程噪声按随机游走建模，角度方差随时间线性增长。
    noise(kPitch, kPitch) = t * config_.tilt_noise_density[0];
    noise(kRoll, kRoll) = t * config_.tilt_noise_density[1];
    return noise;
}

RobotState RobotTracker::predicted_state(double seconds) const {
    RobotState state = transition(seconds) * state_;
    const double tau = config_.tilt_rate_decay_seconds;
    // 俯仰和横滚速率在 EKF 状态外估计。积分指数衰减速率，短步长时用 expm1 避免精度损失。
    const double tilt_step = -tau * std::expm1(-seconds / tau);
    state[kYaw] = wrap_angle(state[kYaw]);
    state[kPitch] = wrap_angle(state[kPitch] + tilt_step * tilt_rate_[0]);
    state[kRoll] = wrap_angle(state[kRoll] + tilt_step * tilt_rate_[1]);
    return state;
}

void RobotTracker::predict(double seconds) {
    if (!std::isfinite(seconds) || seconds < 0) throw std::invalid_argument("Invalid EKF prediction interval");
    elapsed_seconds_ += seconds;
    if (config_.stationary.enabled) stationary_detector_.advance(elapsed_seconds_);
    const auto f = transition(seconds);
    state_ = predicted_state(seconds);
    tilt_rate_ *= std::exp(-seconds / config_.tilt_rate_decay_seconds);
    // 样本年龄累计自上一次有效姿态，用于下一次观测更新倾角速率。
    tilt_sample_age_ += seconds;
    covariance_ = f * covariance_ * f.transpose() + process_noise(seconds);
    covariance_ = ((covariance_ + covariance_.transpose()) * 0.5).eval();
}

void RobotTracker::record_tilt_sample(bool has_orientation) {
    if (!has_orientation) {
        return;
    }
    const cv::Vec2d tilt(state_[kPitch], state_[kRoll]);
    if (last_tilt_sample_ && tilt_sample_age_ > 0.0) {
        const double tau = config_.tilt_rate_decay_seconds;
        // 长时间没有姿态观测时，从新样本重新开始估计变化率。
        if (tilt_sample_age_ <= 2.0 * tau) {
            const double step = -std::expm1(-tilt_sample_age_ / tau);
            for (int i = 0; i < 2; ++i) {
                const double delta = wrap_angle(tilt[i] - (*last_tilt_sample_)[i]);
                tilt_rate_[i] += step * delta / tilt_sample_age_;
            }
        } else {
            tilt_rate_ = {};
        }
    }
    last_tilt_sample_ = tilt;
    tilt_sample_age_ = 0.0;
}

PredictedPlate RobotTracker::plate(const RobotState& state, std::size_t slot_index) const {
    // 先在底盘坐标系构造装甲板，再绕倾斜后的底盘 Z 轴偏航。
    const auto& slot = config_.slots[slot_index];
    const auto tilt = rotation_y(state[kPitch]) * rotation_x(state[kRoll]);
    const auto body = tilt * rotation_z(state[kYaw]);
    const auto axes = attitude_axes(state[kPitch], tilt);
    const cv::Vec3d radial = body * cv::Vec3d(std::cos(slot.azimuth), std::sin(slot.azimuth), 0);
    const cv::Vec3d up = body * cv::Vec3d(0, 0, 1);
    const double radius = state[kRadius] + slot.group * state[kRadius + 1];
    // 高度沿倾斜后的底盘上方向计算。初始化所在组的高度偏移为零。
    const int relative_group = slot.group - *height_group_;
    const cv::Vec3d offset = radius * radial + relative_group * state[kRadius + 2] * up;
    const cv::Vec3d center = cv::Vec3d(state[0], state[1], state[2]) + offset;

    // 姿态雅可比使用跟踪坐标系下的微小旋转，与联合创新的旋转向量一致。
    ObservationJacobian h = ObservationJacobian::Zero();
    for (int axis = 0; axis < 3; ++axis) {
        h(axis, axis) = 1.0;
        h(axis, kRadius) = radial[axis];
        h(axis, kRadius + 1) = slot.group * radial[axis];
        h(axis, kRadius + 2) = relative_group * up[axis];
    }
    for (int i = 0; i < 3; ++i) {
        const cv::Vec3d axis(axes(0, i), axes(1, i), axes(2, i));
        // 微小旋转使板中心产生“旋转轴 × 偏移”的位移，角度创新则直接沿该旋转轴。
        const cv::Vec3d position_derivative = axis.cross(offset);
        for (int row = 0; row < 3; ++row) {
            h(row, kAttitudeIndices[i]) = position_derivative[row];
            h(row + 3, kAttitudeIndices[i]) = axis[row];
        }
    }
    return {center, body * slot_rotation(slot), h};
}

std::array<PredictedPlate, 4> RobotTracker::plates(double seconds) const {
    const RobotState state = seconds == 0.0 ? state_ : predicted_state(seconds);
    return {plate(state, 0), plate(state, 1), plate(state, 2), plate(state, 3)};
}

cv::Vec3d RobotTracker::center(double seconds) const {
    const RobotState state = seconds == 0.0 ? state_ : predicted_state(seconds);
    return {state[0], state[1], state[2]};
}

cv::Vec3d RobotTracker::velocity(double seconds) const {
    return {state_[3]+seconds*state_[6], state_[4]+seconds*state_[7],
            state_[5]+seconds*state_[8]};
}

Eigen::MatrixXd RobotTracker::covariance_for(const Eigen::MatrixXd& jacobian, const Eigen::MatrixXd& noise) const {
    return jacobian * covariance_ * jacobian.transpose() + noise;
}

Eigen::MatrixXd RobotTracker::measurement_noise(int dimensions) const {
    Eigen::MatrixXd result = Eigen::MatrixXd::Zero(dimensions, dimensions);
    for (int i = 0; i < dimensions; ++i) {
        const double sigma = i < kPositionSize ? config_.measurement_stddev[i]
                                              : config_.orientation_stddev[i - kPositionSize];
        result(i, i) = sigma * sigma;
    }
    return result;
}

JointObservation RobotTracker::joint_observation(
    const std::vector<PlateMeasurement>& observations,
    const std::array<PredictedPlate, 4>& prediction, const std::vector<PlateMatch>& matches) const {
    // 每块板贡献三维位置和可选的三维旋转。独立测量噪声按块填入，状态共享引起的
    // 观测间相关性由联合创新协方差中的 H·P·Hᵀ 保留。
    JointObservation result;
    int rows = 0;
    for (const auto& match : matches) {
        rows += observations[match.observation].rotation ? kPlatePoseSize : kPositionSize;
    }
    result.innovation.resize(rows);
    result.jacobian.resize(rows, kStateSize);
    result.noise = Eigen::MatrixXd::Zero(rows, rows);
    int start = 0;
    for (const auto& match : matches) {
        const auto& measurement = observations[match.observation];
        result.stationary_measurements.push_back({match.slot,measurement.center,measurement.rotation});
        const auto& predicted = prediction[match.slot];
        const cv::Vec3d difference = measurement.center - predicted.center;
        for (int axis = 0; axis < kPositionSize; ++axis) {
            result.innovation(start + axis) = difference[axis];
        }
        const int dimensions = measurement.rotation ? kPlatePoseSize : kPositionSize;
        if (measurement.rotation) {
            cv::Vec3d rotation_error;
            // R观测·R预测ᵀ 是在跟踪坐标系下从预测旋转到观测的相对旋转。转换成三维旋转向量。
            cv::Rodrigues(*measurement.rotation * predicted.rotation.t(), rotation_error);
            for (int axis = 0; axis < 3; ++axis) {
                result.innovation(start + kPositionSize + axis) = rotation_error[axis];
            }
            result.has_orientation = true;
        }
        result.jacobian.middleRows(start, dimensions) = predicted.jacobian.topRows(dimensions);
        result.noise.block(start, start, dimensions, dimensions) = measurement_noise(dimensions);
        start += dimensions;
    }
    result.covariance = covariance_for(result.jacobian, result.noise);
    return result;
}

bool RobotTracker::valid_radii(const RobotState& state) const {
    const double r1 = state[kRadius];
    const double r2 = r1 + state[kRadius + 1];
    return config_.min_radius <= r1 && r1 <= config_.max_radius &&
           config_.min_radius <= r2 && r2 <= config_.max_radius;
}

bool RobotTracker::update(const JointObservation& joint) {
    if (!correct(joint)) return false;
    if (config_.stationary.enabled) {
        if (stationary_detector_.observe(elapsed_seconds_,joint.stationary_measurements)) {
            if (!last_constraint_seconds_ || elapsed_seconds_-*last_constraint_seconds_+1e-9 >= config_.stationary.constraint_interval) {
                if (constrain_zero_motion()) ++zero_motion_updates_;
                last_constraint_seconds_ = elapsed_seconds_;
            }
        } else last_constraint_seconds_.reset();
    }
    record_tilt_sample(joint.has_orientation);
    return true;
}

bool RobotTracker::constrain_zero_motion() {
    JointObservation zero;
    zero.innovation = -state_.segment<6>(3);
    zero.jacobian = Eigen::MatrixXd::Zero(6,kStateSize);
    zero.jacobian.block<6,6>(0,3).setIdentity();
    zero.noise = Eigen::MatrixXd::Zero(6,6);
    for (int axis = 0; axis < 6; ++axis) {
        const double sigma = axis < 3 ? config_.stationary.velocity_stddev : config_.stationary.acceleration_stddev;
        zero.noise(axis,axis) = sigma*sigma;
    }
    zero.covariance = covariance_for(zero.jacobian,zero.noise);
    return correct(zero);
}

bool RobotTracker::correct(const JointObservation& joint) {
    // 通过线性求解计算卡尔曼增益。先验证修正量和几何半径，再提交状态与协方差。
    const Eigen::LLT<Eigen::MatrixXd> factor(joint.covariance);
    if (factor.info() != Eigen::Success) {
        return false;
    }
    // 解的是 S·X = H·P，转置 X 得到 K = P·Hᵀ·S⁻¹。
    const Eigen::MatrixXd gain = factor.solve(joint.jacobian * covariance_).transpose();
    RobotState posterior = state_ + gain * joint.innovation;
    if (!posterior.allFinite() || !valid_radii(posterior)) {
        return false;
    }
    posterior[kYaw] = wrap_angle(posterior[kYaw]);
    posterior[kPitch] = wrap_angle(posterior[kPitch]);
    posterior[kRoll] = wrap_angle(posterior[kRoll]);
    // 用 Joseph 形式更新协方差，并消除浮点运算造成的轻微不对称。
    const RobotCovariance residual = RobotCovariance::Identity() - gain * joint.jacobian;
    const RobotCovariance updated = residual * covariance_ * residual.transpose()
                                  + gain * joint.noise * gain.transpose();
    const RobotCovariance symmetric = (updated + updated.transpose()) * 0.5;
    if (!symmetric.allFinite()) {
        return false;
    }
    covariance_ = symmetric;
    state_ = posterior;
    return true;
}

}  // namespace ekf
