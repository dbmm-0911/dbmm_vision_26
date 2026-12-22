#include "gimbal_mpc.hpp"
#include "motion_mpc_impl.hpp"

#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>

namespace ekf {
namespace {
bool finite(cv::Vec3d p) {
    return std::isfinite(p[0]) && std::isfinite(p[1]) && std::isfinite(p[2]);
}

MotionLimits<2> angular_limits(const GimbalConfig& c) {
    return {c.max_rate,c.max_acceleration,
            {c.min_yaw,c.min_pitch},
            {c.max_yaw,c.max_pitch}};
}
}  // namespace

double unwrap_near(double angle, double previous) {
    return previous+std::remainder(angle-previous,2*std::numbers::pi);
}

cv::Vec3d sight_direction(cv::Vec2d angle) {
    const double cp = std::cos(angle[1]);
    return {cp*std::cos(angle[0]),cp*std::sin(angle[0]),std::sin(angle[1])};
}

GimbalState line_of_sight(const XYZState& target, const XYZState& observer,
                         double yaw_near, double min_distance) {
    const auto p = target.position-observer.position;
    const auto v = target.velocity-observer.velocity;
    const double horizontal = std::hypot(p[0],p[1]);
    const double distance = cv::norm(p);
    if (!finite(p) || !finite(v) || !std::isfinite(yaw_near) ||
        !std::isfinite(min_distance) || min_distance <= 0 ||
        distance < min_distance || horizontal < 1e-6)
        throw std::invalid_argument("Invalid or singular gimbal line of sight");
    const double horizontal_rate = (p[0]*v[0]+p[1]*v[1])/horizontal;
    return {{unwrap_near(std::atan2(p[1],p[0]),yaw_near),std::atan2(p[2],horizontal)},
            {(p[0]*v[1]-p[1]*v[0])/(horizontal*horizontal),
             (horizontal*v[2]-p[2]*horizontal_rate)/(distance*distance)}};
}

GimbalMpc::GimbalMpc(GimbalConfig config)
    : config_(config), solver_(config.mpc,angular_limits(config)) {
    for (double band : config.position_deadband.val)
        if (!std::isfinite(band) || band < 0) throw std::invalid_argument("Invalid position deadband");
    if (!(config.control_period_seconds >= 0 && config.control_period_seconds <= config.mpc.dt))
        throw std::invalid_argument("Invalid control period");
    if (!std::isfinite(config.min_pitch) || !std::isfinite(config.max_pitch) ||
        config.min_pitch <= -std::numbers::pi/2 || config.max_pitch >= std::numbers::pi/2 ||
        !std::isfinite(config.min_target_distance) || config.min_target_distance <= 0 ||
        !std::isfinite(config.feedback_filter_seconds) || config.feedback_filter_seconds <= 0 ||
        !std::isfinite(config.command_delay_seconds) || config.command_delay_seconds < 0 ||
        !std::isfinite(config.timeout_seconds) || config.timeout_seconds <= 0)
        throw std::invalid_argument("Invalid gimbal configuration");
}

GimbalPlan GimbalMpc::solve(const GimbalState& current, std::span<const XYZState> target,
                           const XYZState& observer) const {
    if (target.size() != static_cast<std::size_t>(config_.mpc.horizon))
        throw std::invalid_argument("Invalid gimbal target horizon");
    std::vector<GimbalState> angles;
    angles.reserve(target.size());
    double yaw = current.angle[0];
    for (std::size_t i = 0; i < target.size(); ++i) {
        auto future_observer = observer;
        future_observer.position += observer.velocity*((i+1)*config_.mpc.dt);
        auto r = line_of_sight(target[i],future_observer,yaw,config_.min_target_distance);
        yaw = r.angle[0];
        angles.push_back(r);
    }
    return solve_angles(current, angles);
}

GimbalPlan GimbalMpc::solve_angles(const GimbalState& current,
                                   std::span<const GimbalState> target) const {
    if (target.size() != static_cast<std::size_t>(config_.mpc.horizon))
        throw std::invalid_argument("Invalid angular reference horizon");
    for (int axis = 0; axis < 2; ++axis)
        if (!std::isfinite(current.angle[axis]) || !std::isfinite(current.rate[axis]))
            throw std::invalid_argument("Non-finite gimbal feedback");
    if (std::abs(current.angle[1]) >= std::numbers::pi/2)
        throw std::invalid_argument("Singular gimbal feedback pitch");
    std::vector<MotionState<2>> reference;
    reference.reserve(target.size());
    GimbalPlan result;
    // A limited joint cannot take a shortcut across the rear hemisphere.
    double yaw = std::isfinite(config_.min_yaw) ? 0.0 : current.angle[0];
    for (auto r : target) {
        r.angle[0] = yaw = unwrap_near(r.angle[0],yaw);
        r.angle[0] = std::clamp(yaw,config_.min_yaw,config_.max_yaw);
        if (yaw != r.angle[0]) r.rate[0] = 0;
        const double pitch = std::clamp(r.angle[1],config_.min_pitch,config_.max_pitch);
        if (pitch != r.angle[1]) {
            r.angle[1] = pitch;
            r.rate[1] = 0;
            result.pitch_limited = true;
        }
        result.reference.push_back(r);
        reference.push_back({r.angle,r.rate});
    }
    auto initial = current;
    initial.angle[0] = std::clamp(current.angle[0],config_.min_yaw,config_.max_yaw);
    if (initial.angle[0] != current.angle[0]) {
        initial.rate[0] = 0;
        result.recovering = true;
    }
    const double bounded_pitch = std::clamp(current.angle[1],config_.min_pitch,config_.max_pitch);
    if (bounded_pitch != current.angle[1]) {
        initial.angle[1] = bounded_pitch;
        initial.rate[1] = 0;
        result.recovering = true;
    }
    const auto plan = solver_.solve({initial.angle,initial.rate},reference);
    result.acceleration = plan.acceleration;
    result.converged = plan.converged;
    result.iterations = plan.iterations;
    result.primal_residual = plan.primal_residual;
    result.dual_residual = plan.dual_residual;
    result.solve_ms = plan.solve_ms;
    for (const auto& s : plan.predicted) result.predicted.push_back({s.position,s.velocity});
    const auto& next = result.predicted.front();
    result.command_angle = next.angle;
    result.command_angle[0] = std::clamp(next.angle[0],config_.min_yaw,config_.max_yaw);
    result.command_angle[1] = std::clamp(result.command_angle[1],config_.min_pitch,config_.max_pitch);
    return result;
}

void GimbalFollower::reset() {
    started_ = false;
    previous_ns_ = 0;
}

std::optional<GimbalPlan> GimbalFollower::update(std::uint64_t ns, const GimbalState& feedback,
        std::span<const XYZState> target, const XYZState& observer, bool enforce_period) {
    for (int axis = 0; axis < 2; ++axis)
        if (!std::isfinite(feedback.angle[axis]) || !std::isfinite(feedback.rate[axis]))
            throw std::invalid_argument("Non-finite gimbal feedback");
    if (started_) {
        if (ns <= previous_ns_) return std::nullopt;
        if (enforce_period && (ns-previous_ns_) < static_cast<std::uint64_t>(std::llround(config_.control_period()*1e9))) return std::nullopt;
    }
    const double h = config_.control_period();
    const bool continuous = started_ && (ns-previous_ns_)*1e-9 <= config_.timeout_seconds;
    // Plan the setpoint trajectory. The firmware closes the angle loop. Re-seed
    // from measured pose on acquisition, keeping sub-deadband motion across ticks.
    auto start = continuous && h < config_.mpc.dt ? command_ : feedback;
    for (int i=0; i<2; ++i) {
        if (start.angle[i] < config_.lower(i) || start.angle[i] > config_.upper(i)) {
            start.angle[i] = std::clamp(feedback.angle[i],config_.lower(i),config_.upper(i));
            start.rate[i] = 0;
        }
    }
    auto plan = solver_.solve(start,target,observer);
    for (int i=0; i<2; ++i) {
        const double band = config_.position_deadband[i];
        const auto& ref = plan.reference.front();
        // Only hold a settled axis. Never discard small increments in motion.
        const bool hold = std::abs(ref.angle[i]-feedback.angle[i]) < band &&
            std::abs(start.angle[i]-feedback.angle[i]) < band &&
            std::abs(feedback.rate[i])*config_.mpc.dt < band &&
            std::abs(start.rate[i]) <= config_.max_acceleration[i]*h &&
            std::abs(ref.rate[i]) < 1e-6;
        const double v = hold ? 0 : start.rate[i]+plan.acceleration[i]*h;
        const double p = hold ? start.angle[i] : start.angle[i]+0.5*h*(start.rate[i]+v);
        command_.angle[i] = std::clamp(p,config_.lower(i),config_.upper(i));
        command_.rate[i] = p == command_.angle[i] ? v : 0;
        plan.command_angle[i] = command_.angle[i];
    }
    started_ = true;
    previous_ns_ = ns;
    return plan;
}

void GimbalFeedback::reset() {
    ready_ = false;
    state_ = {};
    acceleration_ = {};
    observer_ = {};
    previous_pivot_.reset();
}

bool GimbalFeedback::record(std::uint64_t ns, const cv::Matx33d& rotation, cv::Vec3d origin,
                            std::optional<cv::Vec3d> pivot, const std::optional<GimbalMotion>& motion) {
    const auto forward = rotation*cv::Vec3d(0,0,1);
    if (!finite(origin) || (pivot && !finite(*pivot)) || !cv::checkRange(cv::Mat(rotation,false)) ||
        std::hypot(forward[0],forward[1]) < 1e-6) {
        reset();
        return false;
    }
    const bool unwrap = ready_ && !std::isfinite(config_.min_yaw);
    const auto angles = line_of_sight({forward,{}},{},unwrap ? state_.angle[0] : 0,1e-6).angle;
    if (ready_ && ns <= previous_ns_) return false;
    const double elapsed = ready_ ? (ns-previous_ns_)*1e-9 : 0;
    if (!ready_ || elapsed > config_.timeout_seconds) {
        state_ = {angles,{}};
        observer_ = {origin,{}};
    } else {
        const double alpha = -std::expm1(-elapsed/config_.feedback_filter_seconds);
        if (!motion) for (int axis = 0; axis < 2; ++axis) {
            const double rate = (angles[axis]-state_.angle[axis])/elapsed;
            state_.rate[axis] += alpha*(rate-state_.rate[axis]);
            state_.rate[axis] = std::clamp(state_.rate[axis],-config_.max_rate[axis],config_.max_rate[axis]);
        }
        // 相机随云台绕轴旋转的位移属于安装杆臂，不是底座平移，不能沿切线外推一秒。
        if (pivot && previous_pivot_)
            observer_.velocity += alpha*((*pivot-*previous_pivot_)/elapsed-observer_.velocity);
        else observer_.velocity = {};
        observer_.position = origin;
        state_.angle = angles;
    }
    previous_ns_ = ns;
    acceleration_ = {};
    if (motion) {
        // 下位机 pitch 抬头为负，控制坐标抬头为正。
        const auto radians = [](GimbalMotion::Axes v) {
            return cv::Vec2d(v.yaw,-v.pitch)*(std::numbers::pi/180.0);
        };
        state_.rate = radians(motion->angular_velocity);
        acceleration_ = radians(motion->angular_acceleration);
        for (int i = 0; i < 2; ++i) {
            if (!std::isfinite(state_.rate[i]) || !std::isfinite(acceleration_[i])) {
                reset();
                return false;
            }
            state_.rate[i] = std::clamp(state_.rate[i],-config_.max_rate[i],config_.max_rate[i]);
            const double limit = config_.max_acceleration[i];
            acceleration_[i] = std::clamp(acceleration_[i],-limit,limit);
        }
    }
    previous_pivot_ = pivot;
    ready_ = true;
    return true;
}

GimbalState GimbalFeedback::state(double latency) const {
    if (!ready_ || !std::isfinite(latency) || latency < 0 || latency > config_.timeout_seconds)
        throw std::invalid_argument("Stale gimbal feedback");
    auto s = state_;
    // 匀加速外推至控制时刻，达到速度上限后匀速。
    for (int i = 0; i < 2; ++i) {
        const double v = s.rate[i], a = acceleration_[i], limit = config_.max_rate[i];
        const double t = a == 0 ? latency :
            std::clamp((std::copysign(limit,a)-v)/a,0.0,latency);
        s.rate[i] = std::clamp(v+a*t,-limit,limit);
        s.angle[i] += (v+s.rate[i])*0.5*t+s.rate[i]*(latency-t);
    }
    if (std::abs(s.angle[1]) >= std::numbers::pi/2)
        throw std::invalid_argument("Singular gimbal feedback pitch");
    // 限制噪声导致的近限位速度估计，使规划初值具有可制动距离。
    for (int i=0; i<2; ++i) {
        const double a = config_.max_acceleration[i];
        s.rate[i] = std::clamp(s.rate[i],-std::sqrt(2*a*std::max(0.0,s.angle[i]-config_.lower(i))),
                                        std::sqrt(2*a*std::max(0.0,config_.upper(i)-s.angle[i])));
    }
    return s;
}

XYZState GimbalFeedback::observer(double latency) const {
    (void)state(latency);
    return {observer_.position+observer_.velocity*latency,observer_.velocity};
}

}  // namespace ekf
