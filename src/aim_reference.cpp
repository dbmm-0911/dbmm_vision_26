#include "aim_reference.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace ekf {
namespace {
bool finite(cv::Vec3d v){return std::isfinite(v[0])&&std::isfinite(v[1])&&std::isfinite(v[2]);}
void validate(const AimConfig& c) {
    if(!std::isfinite(c.projectile_speed)||c.projectile_speed<=0||!std::isfinite(c.gravity)||c.gravity<0||
       !std::isfinite(c.max_flight_seconds)||c.max_flight_seconds<=0||!std::isfinite(c.intercept_tolerance_m)||c.intercept_tolerance_m<=0||
       !std::isfinite(c.min_view_cosine)||c.min_view_cosine<0||c.min_view_cosine>=1||
       !std::isfinite(c.switch_penalty_m)||c.switch_penalty_m<0)throw std::invalid_argument("Invalid aim/ballistic configuration");
}
}
std::optional<Intercept> ballistic_intercept(const std::function<cv::Vec3d(double)>& target,
    cv::Vec3d muzzle,cv::Vec3d inherited,const AimConfig& c,double near) {
    validate(c);
    if(!finite(muzzle)||!finite(inherited)||!std::isfinite(near))return std::nullopt;
    cv::Vec3d point, direction;
    const auto residual=[&](double t) {
        point=target(t);
        direction=point-muzzle-inherited*t+cv::Vec3d(0,0,.5*c.gravity*t*t);
        return finite(direction) ? cv::norm(direction)-c.projectile_speed*t :
            std::numeric_limits<double>::infinity();
    };
    // Preserve the first sign-changing interval, including for rotating targets.
    double lo=0, hi=0, left=residual(0), right=left;
    if(!std::isfinite(left) || left<.05) return std::nullopt;
    for(int i=1;i<=256;++i) {
        hi=c.max_flight_seconds*i/256.;
        right=residual(hi);
        if(!std::isfinite(right)) return std::nullopt;
        if(right<=0) break;
        lo=hi;
        left=right;
    }
    if(right>0) return std::nullopt;

    // Try bracketed linear interpolation on smooth segments. Switch to
    // bisection for flat, highly curved or poorly conditioned residuals.
    double time=hi, error=std::abs(right);
    const double tolerance=std::min(1e-13,c.intercept_tolerance_m);
    for(int i=0;i<66 && error>tolerance;++i) {
        time=(lo+hi)*.5;
        if(i<6 && hi-lo>1e-14) {
            const double trial=lo+(hi-lo)*(left/(left-right));
            if(trial>lo && trial<hi) time=trial;
        }
        const double value=residual(time);
        if(!std::isfinite(value)) return std::nullopt;
        error=std::abs(value);
        if(hi-lo<=1e-14) break;
        if(value>0) { lo=time; left=value; }
        else { hi=time; right=value; }
    }
    if(error>c.intercept_tolerance_m||std::hypot(direction[0],direction[1])<1e-6)return std::nullopt;
    Intercept result;result.flight_seconds=time;result.residual_m=error;result.target_position=point;
    result.sight=line_of_sight({direction,{}},{},near,.001);
    return result;
}
AimReferenceGenerator::AimReferenceGenerator(AimConfig config):config_(config){validate(config_);}
std::optional<AimSample> AimReferenceGenerator::select(const RobotTracker& target,
    std::uint64_t launch, double age, const XYZState& muzzle, double near, int previous) const {
    const auto origin = muzzle.position;
    double best=std::numeric_limits<double>::infinity();std::optional<AimSample> chosen;
    const int count=config_.plate_tracking?static_cast<int>(target.slot_count()):1;
    const auto restricted = config_.plate_tracking ? target.restricted_slot() : std::nullopt;
    for(int slot=0;slot<count;++slot) {
        if(restricted && static_cast<std::size_t>(slot)!=*restricted)continue;
        auto position=[&](double flight){return config_.plate_tracking?target.predicted_plate_center(slot,age+flight):target.center(age+flight);};
        std::optional<Intercept> hit;
        if(config_.ballistic)hit=ballistic_intercept(position,origin,muzzle.velocity,config_,near);
        else {Intercept direct;direct.target_position=position(0);direct.sight=line_of_sight({direct.target_position,{}},{origin,{}},near);hit=direct;}
        if(!hit)continue;
        const auto view=origin-hit->target_position;const double distance=cv::norm(view);
        double cosine=1;
        if(config_.plate_tracking)cosine=target.predicted_plate_normal(slot,age+hit->flight_seconds).dot(view)/distance;
        if(cosine<config_.min_view_cosine)continue;
        const double cost=distance+.4*(1-cosine)+(previous>=0&&slot!=previous?config_.switch_penalty_m:0);
        if(cost<best) {
            best=cost;AimSample sample;sample.reference=hit->sight;sample.launch_ns=launch;
            sample.hit_ns=launch+std::uint64_t(std::llround(hit->flight_seconds*1e9));
            sample.slot=config_.plate_tracking?slot:-1;sample.flight_seconds=hit->flight_seconds;
            sample.residual_m=hit->residual_m;sample.target_position=hit->target_position;
            sample.muzzle_position=origin;sample.inherited_velocity=muzzle.velocity;
            sample.projectile_speed=config_.projectile_speed;sample.gravity=config_.gravity;chosen=sample;
        }
    }
    return chosen;
}

void AimReferenceGenerator::observe_center(const RobotTracker& target, std::uint64_t ns) {
    if (!target.initialized()) { reset(); return; }
    // An anchor that does not follow the measurements also detects cumulative slow motion.
    // Allow a larger excursion after confirmation to ride through the first plate handover.
    constexpr double enter_m = .045, leave_m = .12;
    constexpr std::uint64_t dwell = 400'000'000, gap = 200'000'000;
    const auto center = target.center();
    if (!last_ns_ || ns <= last_ns_ || ns-last_ns_ > gap ||
        cv::norm(center-anchor_) > (settled_ ? leave_m : enter_m)) {
        anchor_ = center;
        anchor_ns_ = ns;
        settled_ = false;
    } else if (ns-anchor_ns_ >= dwell) {
        settled_ = true;
    }
    last_ns_ = ns;
}

void AimPreview::fit_mpc(const GimbalMpc& solver, const GimbalState& current) {
    fit.reset();
    feedback = current;
    if (!points.front()) return;
    std::array<GimbalState, intervals> reference{};
    for (int i=1; i<=intervals; ++i) {
        if (!points[i]) return; // Do not invent targets across ballistic gaps.
        auto& state = reference[i-1];
        state.angle = points[i]->reference.angle;
        // A plate change is a setpoint jump, not a physical angular velocity.
        if (points[i]->slot == points[i-1]->slot)
            state.rate = (state.angle-points[i-1]->reference.angle)/(step_ns*1e-9);
    }
    fit = solver.solve_angles(current, reference);
}

bool AimReferenceGenerator::stationary_spin(const RobotTracker& target, std::uint64_t frame_ns) const {
    return settled_ && target.initialized() && frame_ns >= last_ns_ && frame_ns-last_ns_ <= 200'000'000
        && std::abs(target.snapshot()->state[10]) >= .35;
}

AimPreview AimReferenceGenerator::preview(const RobotTracker& target, std::uint64_t frame_ns,
                                           const XYZState& muzzle, double near) {
    AimPreview result;
    if (!target.initialized()) {
        reset();
        return result;
    }
    // Keep the unconstrained posterior for association and for detecting departure.
    result.stationary_spin = stationary_spin(target, frame_ns);
    const auto forecast = result.stationary_spin ? target.stationary_center_forecast() : target;
    result.center_displacement_m = cv::norm(forecast.center(AimPreview::duration)-forecast.center());
    int previous = slot_;
    for (int i = 0; i <= AimPreview::intervals; ++i) {
        const auto offset = i * AimPreview::step_ns;
        const double t = offset * 1e-9;
        auto& point = result.points[i];
        point = select(forecast, frame_ns + offset, t,
                       {muzzle.position + muzzle.velocity*t, muzzle.velocity}, near, previous);
        previous = point ? point->slot : -1;
        if (point) near = point->reference.angle[0];
    }
    // Only the frame-time selection carries over into the next image.
    slot_ = result.points.front() ? result.points.front()->slot : -1;
    return result;
}

std::vector<AimSample> AimReferenceGenerator::generate(const RobotTracker& target,std::uint64_t state_ns,
    std::uint64_t now,int horizon,double dt,const XYZState& muzzle,double near,bool allow_prefix) {
    if(!target.initialized()||now<state_ns||horizon<1||!std::isfinite(dt)||dt<=0)throw std::invalid_argument("Invalid aim time interface");
    std::vector<AimSample> result;
    result.reserve(horizon+1);
    const int initial_slot=slot_;int previous=initial_slot;
    for(int i=0;i<=horizon;++i) {
        const double launch_offset=i*dt;
        const auto launch=now+std::uint64_t(std::llround(launch_offset*1e9));
        const double age=(launch-state_ns)*1e-9;
        const auto origin=muzzle.position+muzzle.velocity*launch_offset;
        auto chosen=select(target,launch,age,{origin,muzzle.velocity},near,previous);
        if(!chosen && allow_prefix) break;
        if(!chosen)throw std::invalid_argument("No front-facing reachable plate / ballistic solution");
        near=chosen->reference.angle[0];previous=chosen->slot;result.push_back(*chosen);
    }
    // Do not differentiate across a plate switch: that jump is a position transition for MPC.
    if (result.size()<2) { reset(); return {}; }
    for(std::size_t i=1;i<result.size();++i) {
        if(result[i].slot==result[i-1].slot)result[i].reference.rate=(result[i].reference.angle-result[i-1].reference.angle)/dt;
        else result[i].reference.rate={};
    }
    // Only commit the immediately upcoming selection, not the far end of the horizon.
    slot_=result[1].slot;result.erase(result.begin());return result;
}
} // namespace ekf
