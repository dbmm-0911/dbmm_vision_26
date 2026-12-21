#include "control_scheduler.hpp"
#include "actuator_mpc.hpp"
#include "gimbal_kinematics.hpp"
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <limits>

namespace ekf {
namespace {
using Clock=std::chrono::steady_clock;
std::uint64_t steady_now() {return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count();}
std::uint64_t unix_now() {return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::system_clock::now().time_since_epoch()).count();}
}
std::optional<std::uint64_t> capture_steady_ns(std::uint64_t capture, std::uint64_t wall,
                                              std::uint64_t steady, double timeout) {
    if (!capture || capture > wall) return std::nullopt;
    const auto age = wall-capture;
    if (age >= steady || age*1e-9 > timeout) return std::nullopt;
    return steady-age;
}

bool ClockBridge::observe(std::uint64_t steady,std::uint64_t unix_time) {
    const bool continuous=!ready_ || (steady>=steady_ &&
        std::abs(static_cast<long double>(unix_time)-static_cast<long double>(unixAt(steady)))<=20'000'000.L);
    if(!ready_ || !continuous) {steady_=steady;unix_=unix_time;ready_=true;}
    return continuous;
}
std::uint64_t ClockBridge::unixAt(std::uint64_t steady) const {
    if(!ready_ || steady<steady_ || steady-steady_>std::numeric_limits<std::uint64_t>::max()-unix_)
        throw std::invalid_argument("Invalid steady/Unix clock mapping");
    return unix_+(steady-steady_);
}
ControlScheduler::ControlScheduler(GimbalConfig config,Send send)
    :ControlScheduler([&]{config.fire.enabled=false;return config;}(),FireSend([send=std::move(send)](auto ns,auto angle,auto distance,bool){send(ns,angle,distance);})) {}
ControlScheduler::ControlScheduler(GimbalConfig config,FireSend send)
    :config_(config),send_(std::move(send)) {
    if(!send_) throw std::invalid_argument("Missing control transport");
    GimbalMpc validate(config_);
    FireControl validate_fire(config_.fire);
    AimReferenceGenerator validate_aim(config_.aim);
    if(config_.actuator.enabled){ActuatorMpc validate_actuator(config_,config_.actuator);}
    worker_=std::jthread([this](std::stop_token token){run(token);});
}
ControlScheduler::~ControlScheduler(){stop();}
void ControlScheduler::stop(){if(worker_.joinable()){worker_.request_stop();wake_.notify_all();worker_.join();}}
void ControlScheduler::publish(ControlInput input) {
    std::lock_guard lock(mutex_);
    if(input_ && (input.order_time()<=input_->order_time() || input.sequence<=input_->sequence)) return;
    input_=std::move(input);
}
void ControlScheduler::clear(const std::string& reason) {
    std::lock_guard lock(mutex_);input_.reset();++generation_;report_.status=reason;
    wake_.notify_all();
}
ControlReport ControlScheduler::report()const {std::lock_guard lock(mutex_);return report_;}
void ControlScheduler::run(std::stop_token token) {
    GimbalFollower follower(config_);GimbalFeedback feedback(config_);ClockBridge bridge;
    AimReferenceGenerator aiming(config_.aim),fire_aiming(config_.aim);
    FireControl fire_control(config_.fire);
    std::optional<GimbalState> joints;std::uint64_t joint_ns=0;
    double model_limit=config_.max_pitch,previous_solve_ms=0;
    std::optional<cv::Vec2d> last_reference;
    std::optional<ActuatorMpc> actuator;
    if(config_.actuator.enabled)actuator.emplace(config_,config_.actuator);
    const auto period=std::chrono::ceil<Clock::duration>(std::chrono::duration<double>(config_.control_period()));
    auto deadline=Clock::now();std::uint64_t feedback_ns=0,previous_tick=0,last_generation=0,skipped=0;
    bool active=false;
    std::optional<Clock::time_point> direct_ready;
    std::ofstream csv;
    auto reset=[&] {follower.reset();feedback.reset();feedback_ns=0;aiming.reset();if(actuator)actuator->reset();fire_control.reset();fire_aiming.reset();joints.reset();joint_ns=0;last_reference.reset();};
    auto halt=[&] {if(active){send_(unix_now(),{},-1,false);active=false;}reset();};
    try {
    if(const char* path=std::getenv("EKF_CONTROL_CSV");path&&*path){csv.open(path);if(!csv)throw std::runtime_error("Cannot open EKF_CONTROL_CSV");}
    if(csv)csv<<"tick_ns,frame_ns,observation_ns,command_ns,sent_ns,frame_age_s,observation_age_s,interval_s,lateness_s,skipped_ticks,solve_ms,reference_ms,control_unix_ns,reference_start_ns,primal_residual,dual_residual,slot,hit_ns,flight_seconds,ballistic_residual_m,muzzle_assumed_camera,actuator_model,command_yaw_rad,command_pitch_rad,feedback_yaw_rad,feedback_pitch_rad,reference_yaw_rad,reference_pitch_rad,iterations,converged,mechanical_reachable,fire,fire_reason,miss_right_m,miss_down_m,std_right_m,std_down_m,fire_slot,spin_hold,status\n"<<std::setprecision(12);
        send_(unix_now(),{},-1,false);
        while(!token.stop_requested()) {
            std::optional<ControlInput> input;std::uint64_t generation;
            {
                std::unique_lock lock(mutex_);
                wake_.wait_until(lock,token,deadline,[&]{return generation_!=last_generation;});
                if(token.stop_requested())break;
                generation=generation_;input=input_;
            }
            if(generation!=last_generation){direct_ready.reset();halt();last_generation=generation;}
            const auto tick=Clock::now();const auto tick_ns=steady_now();
            ControlReport result;result.fire.reason="no_control_solution";
            result.tick_interval=previous_tick?(tick_ns-previous_tick)*1e-9:0;previous_tick=tick_ns;
            result.lateness=std::max(0.,std::chrono::duration<double>(tick-deadline).count());
            const auto wall = unix_now();
            const bool monotonic = input && input->steady_frame_ns && !config_.fire.enabled;
            if (input) {
                result.frame_ns=input->frame_ns;
                result.observation_ns=input->observation_ns;
                if (monotonic) {
                    input->frame_ns=input->steady_frame_ns;
                    input->observation_ns=input->steady_observation_ns;
                }
            }
            const bool clock_ok=monotonic || bridge.observe(tick_ns,wall);
            const auto now=monotonic ? tick_ns : bridge.unixAt(tick_ns);
            result.control_ns=monotonic ? wall : now;
            result.reference_start_ns=now+std::uint64_t(std::llround((config_.command_delay_seconds+config_.mpc.dt)*1e9));
            bool valid=clock_ok && input && input->target.initialized() && input->observation_ns>0 &&
                input->observation_ns<=input->frame_ns && input->frame_ns<=now;
            if(input) {
                if(now>=input->frame_ns)result.frame_age=(now-input->frame_ns)*1e-9;
                if(now>=input->observation_ns)result.observation_age=(now-input->observation_ns)*1e-9;
                valid &= result.frame_age<=config_.timeout_seconds && result.observation_age<=config_.timeout_seconds;
            }
            if(!valid) {
                halt();result.status=clock_ok?"Stopped: stale or unavailable observation / pose":"Stopped: clock discontinuity";
                if(!clock_ok){std::lock_guard lock(mutex_);input_.reset();++generation_;}
            } else {
                try {
                    if(feedback_ns!=input->frame_ns) {
                        if(!feedback.record(input->frame_ns,input->camera.rotation,input->camera.origin,input->camera.pivot_origin))
                            throw std::invalid_argument("invalid synchronized feedback");
                        feedback_ns=input->frame_ns;
                    }
                    std::optional<GimbalKinematics> mechanics;
                    if(input->camera.actuator){
                        const auto& t=*input->camera.actuator;
                        if(!t.following)throw std::invalid_argument("Talos subscription disabled");
                        mechanics.emplace(t);
                        if(joint_ns!=input->frame_ns){
                            auto q=t.local_angle;
                            cv::Vec2d velocity{};
                            if(joints&&joint_ns&&input->frame_ns>joint_ns){
                                q[0]=unwrap_near(q[0],joints->angle[0]);const double dt=(input->frame_ns-joint_ns)*1e-9;
                                if(dt<=config_.timeout_seconds){const double alpha=dt/(config_.feedback_filter_seconds+dt);velocity=joints->rate*(1-alpha)+(q-joints->angle)*(alpha/dt);}
                            }
                            joints=GimbalState{q,velocity};joint_ns=input->frame_ns;
                        }
                        if(config_.actuator.enabled&&std::abs(model_limit-t.pitch_limit)>1e-7){auto c=config_;c.min_pitch=-t.pitch_limit;c.max_pitch=t.pitch_limit;actuator.emplace(c,c.actuator);model_limit=t.pitch_limit;}
                    } else if(config_.actuator.enabled&&config_.actuator.require_kinematics)throw std::invalid_argument("Missing synchronized actuator telemetry");
                    result.feedback=feedback.state(result.frame_age);
                    if(joints){result.joint_feedback=*joints;result.joint_feedback.angle+=joints->rate*result.frame_age;}

                    auto observer=feedback.observer(result.frame_age);
                    result.muzzle_assumed_camera=!input->camera.muzzle_origin.has_value();
                    observer.position=input->camera.muzzle_origin.value_or(input->camera.origin)+observer.velocity*result.frame_age;
                    const double lead=config_.actuator.enabled?0:config_.command_delay_seconds;
                    observer.position+=observer.velocity*lead;
                    const auto reference_time=now+std::uint64_t(std::llround(lead*1e9));
                    const auto reference_started=Clock::now();
                    const bool direct_spin=config_.fire.enabled && !config_.fire.fixed_spin_reference &&
                        input->fast_spin && mechanics && input->camera.actuator->simulator &&
                        input->camera.actuator->fire_authorized && input->camera.actuator->following;
                    result.aim=aiming.generate(input->target,input->frame_ns,reference_time,
                        config_.mpc.horizon,config_.mpc.dt,observer,result.feedback.angle[0], !config_.fire.enabled,direct_spin);
                    result.reference_ms=std::chrono::duration<double,std::milli>(Clock::now()-reference_started).count();
                    const bool center_only = result.aim.empty();
                    const bool partial = result.aim.size() < std::size_t(config_.mpc.horizon);
                    const double first_age = (reference_time-input->frame_ns)*1e-9 + config_.mpc.dt;
                    const auto first_position = center_only ? input->target.center(first_age)
                                                           : result.aim.front().target_position;
                    if(cv::norm(first_position-observer.position)<config_.min_target_distance)
                        throw std::invalid_argument("Aim target too close");
                    if (!center_only) result.reference_start_ns=result.aim.front().launch_ns;
                    // No invented ballistic samples. Extend only the planner's reference,
                    // and only for non-firing follow mode on fresh EKF input.
                    std::vector<GimbalState> angular_reference;
                    for (const auto& sample:result.aim) angular_reference.push_back(sample.reference);
                    if (partial) {
                        const auto hold = center_only
                            ? line_of_sight({first_position,{}}, {observer.position+observer.velocity*config_.mpc.dt,{}},
                                            result.feedback.angle[0],config_.min_target_distance).angle
                            : angular_reference.back().angle;
                        angular_reference.resize(config_.mpc.horizon,GimbalState{hold,{}});
                    }
                    // Keep the simulated gimbal on the near side of the rotating ring.
                    // The launch decision still uses the individual plate at impact.
                    result.spin_hold=config_.fire.fixed_spin_reference && config_.fire.enabled &&
                        input->fast_spin && !partial &&
                        mechanics && input->camera.actuator->simulator && input->camera.actuator->fire_authorized
                        && input->camera.actuator->following && config_.aim.ballistic && config_.aim.plate_tracking;
                    if(result.spin_hold) {
                        const auto plates=input->target.plates();
                        const auto a=plates[0].center-plates[2].center;
                        const auto b=plates[1].center-plates[3].center;
                        const auto axis=a.cross(b);
                        const auto center=(plates[0].center+plates[1].center+plates[2].center+plates[3].center)*.25;
                        if(axis.dot(axis)<1e-10)throw std::invalid_argument("Invalid spin geometry");
                        auto radial=observer.position-center;
                        radial-=axis*(axis.dot(radial)/axis.dot(axis));
                        if(cv::norm(radial)<.001)throw std::invalid_argument("Undefined spin direction");
                        // Move the crossing into the part of the turn already visible
                        // at capture. Limit the phase to stay well inside one quadrant.
                        const auto up=axis*((axis[2]<0?-1.:1.)/cv::norm(axis));
                        const double flight=cv::norm(center-observer.position)/config_.aim.projectile_speed;
                        const double phase=std::clamp(input->target.snapshot()->state[10]*
                            (flight+config_.fire.application_delay_seconds)*.7,-.42,.42);
                        radial=radial*std::cos(phase)+up.cross(radial)*std::sin(phase);
                        const auto point=center+radial*((cv::norm(a)+cv::norm(b))*.25/cv::norm(radial));
                        auto hold=ballistic_intercept([point](double){return point;},observer.position,
                            observer.velocity,config_.aim,result.feedback.angle[0]);
                        if(!hold)throw std::invalid_argument("Invalid spin reference");
                        angular_reference.assign(angular_reference.size(),hold->sight);
                    }
                    std::vector<XYZState> legacy_reference;
                    for(const auto& reference:angular_reference) {
                        // Legacy planner adapter: a ray with unit length and its derivative.
                        const auto direction=sight_direction(reference.angle);
                        const double yaw=reference.angle[0],pitch=reference.angle[1];
                        const auto rate=reference.rate;
                        const cv::Vec3d derivative(-std::cos(pitch)*std::sin(yaw)*rate[0]-std::sin(pitch)*std::cos(yaw)*rate[1],
                            std::cos(pitch)*std::cos(yaw)*rate[0]-std::sin(pitch)*std::sin(yaw)*rate[1],std::cos(pitch)*rate[1]);
                        legacy_reference.push_back({direction,derivative});
                    }
                    std::optional<GimbalPlan> plan;cv::Vec2d model_command;
                    if(config_.actuator.enabled){
                        auto model_reference=angular_reference;
                        if(mechanics)for(auto& r:model_reference){auto converted=mechanics->to_joints(r,result.joint_feedback.angle[0]);result.mechanical_reachable &=converted.reachable;r=converted.state;}
                        const double submission=(steady_now()-tick_ns)*1e-9+previous_solve_ms*.001;
                        plan=actuator->solve(now,mechanics?result.joint_feedback:result.feedback,model_reference,submission);
                        previous_solve_ms=plan->solve_ms;model_command=plan->command_angle;
                        if(mechanics){
                            plan->command_angle=mechanics->to_world({model_command,{}},result.feedback.angle[0]).angle;
                            double near=result.feedback.angle[0];for(auto& p:plan->predicted){p=mechanics->to_world(p,near);near=p.angle[0];}
                            plan->reference=angular_reference;plan->pitch_limited |=!result.mechanical_reachable;
                        }
                    } else plan=follower.update(tick_ns,result.feedback,legacy_reference,{},false);
                    const auto sent_clock=steady_now();
                    const auto sent_time=monotonic ? sent_clock : unix_now();
                    // Reject a result that expired or was invalidated while the solver was running.
                    std::lock_guard lock(mutex_);
                    const bool clock_stable=monotonic || bridge.observe(sent_clock,sent_time);
                    if(!clock_stable){input_.reset();++generation_;}
                    const bool still_valid=generation==generation_ && input_ &&
                        clock_stable && sent_time>=input->observation_ns &&
                        (sent_time-input->observation_ns)*1e-9<=config_.timeout_seconds &&
                        sent_time>=input->frame_ns && (sent_time-input->frame_ns)*1e-9<=config_.timeout_seconds;
                    if(plan && still_valid && !token.stop_requested()) {
                        const auto target=input->target.predictAt(input->frame_ns,sent_time);
                        const cv::Vec3d center(target.state[0],target.state[1],target.state[2]);
                        FireInput gate;gate.now_ns=sent_time;gate.mechanics=bool(mechanics)&&!result.muzzle_assumed_camera;
                        gate.simulator_authorized=input->camera.actuator&&input->camera.actuator->simulator&&input->camera.actuator->fire_authorized&&input->camera.actuator->following;
                        gate.observation_eligible=input->fire_observation_eligible;gate.reachable=result.mechanical_reachable;gate.converged=plan->converged;
                        gate.ballistic=config_.aim.ballistic&&config_.aim.plate_tracking;gate.frame_age=(sent_time-input->frame_ns)*1e-9;gate.observation_age=(sent_time-input->observation_ns)*1e-9;
                        gate.reference_transition=last_reference&&cv::norm(angular_reference.front().angle-*last_reference)>config_.fire.max_reference_step;
                        if(config_.fire.enabled&&gate.simulator_authorized&&gate.mechanics&&gate.observation_eligible&&gate.ballistic&&gate.reachable){
                            try {
                            auto muzzle=feedback.observer(gate.frame_age);muzzle.position=input->camera.muzzle_origin.value_or(input->camera.origin)+muzzle.velocity*gate.frame_age;
                            const auto firing=fire_aiming.generate(input->target,input->frame_ns,sent_time,1,config_.fire.application_delay_seconds,muzzle,result.feedback.angle[0],false,direct_spin).front();
                            result.fire_slot=gate.slot=firing.slot;
                            gate.spin_hold=result.spin_hold;
                            gate.slot_observed=unsigned(gate.slot)<4 && (input->qualified_slots & (1u<<gate.slot));
                            if(input->fast_spin && unsigned(gate.slot)<4 && !gate.slot_observed){
                                const auto stamp=input->qualified_ns[gate.slot];
                                gate.slot_observed=stamp && stamp<=input->frame_ns && sent_time>=stamp &&
                                    (sent_time-stamp)*1e-9<=config_.fire.max_observation_age;
                            }
                            gate.direct_spin=direct_spin;
                            if(direct_spin && gate.slot_observed){
                                const auto first=input->qualified_since[gate.slot];
                                const auto last=input->qualified_ns[gate.slot];
                                if(first && last>first)gate.observed_span=(last-first)*1e-9;
                            }
                            if(!gate.spin_hold && !direct_spin)gate.observation_eligible=gate.slot_observed;
                            gate.reference_transition |= !direct_spin && !gate.spin_hold && firing.slot!=result.aim.front().slot;
                            auto actual=feedback.state(gate.frame_age+config_.fire.application_delay_seconds);
                            gate.hold_error=cv::norm(actual.angle-angular_reference.front().angle);
                            gate.angle_error=cv::norm(actual.angle-firing.reference.angle);gate.rate=cv::norm(actual.rate);
                            const double launch_age=(firing.launch_ns-input->frame_ns)*1e-9;
                            const auto velocity=sight_direction(actual.angle)*firing.projectile_speed+firing.inherited_velocity;
                            double time=firing.flight_seconds;
                            for(int iteration=0;iteration<3;++iteration){
                                const auto p=input->target.plates(launch_age+time)[firing.slot];
                                const auto target_velocity=(input->target.plates(launch_age+time+.001)[firing.slot].center-p.center)*1000;
                                const auto relative=velocity-cv::Vec3d(0,0,firing.gravity*time)-target_velocity;
                                const auto error=firing.muzzle_position+velocity*time-cv::Vec3d(0,0,.5*firing.gravity*time*time)-p.center;
                                const double derivative=p.outward_normal().dot(relative);
                                if(std::abs(derivative)<1e-3)throw std::invalid_argument("Grazing predicted impact");
                                time-=p.outward_normal().dot(error)/derivative;
                                if(!std::isfinite(time)||time<=0||time>config_.aim.max_flight_seconds)throw std::invalid_argument("Invalid impact time");
                            }
                            const double age=launch_age+time;const auto plate=input->target.plates(age)[firing.slot];
                            const auto future=input->target.predictAt(input->frame_ns,firing.launch_ns+std::uint64_t(std::llround(time*1e9)));
                            const Eigen::Matrix<double,3,kStateSize> j=plate.jacobian.topRows<3>();const Eigen::Matrix3d covariance=j*future.covariance*j.transpose();
                            const auto target_velocity=(input->target.plates(age+.001)[firing.slot].center-plate.center)*1000;
                            const auto relative=velocity-cv::Vec3d(0,0,firing.gravity*time)-target_velocity;
                            const auto projection=impact_error_projection(plate.outward_normal(),relative);
                            Eigen::Matrix3d m;for(int r=0;r<3;++r)for(int c=0;c<3;++c)m(r,c)=projection(r,c);
                            const Eigen::Matrix3d miss_covariance=m*covariance*m.transpose();
                            if(!miss_covariance.allFinite())throw std::invalid_argument("Invalid impact covariance");
                            const auto error=firing.muzzle_position+velocity*time-cv::Vec3d(0,0,.5*firing.gravity*time*time)-plate.center;
                            for(int axis=0;axis<2;++axis){const cv::Vec3d v(plate.rotation(0,axis),plate.rotation(1,axis),plate.rotation(2,axis));Eigen::Vector3d e(v[0],v[1],v[2]);gate.miss[axis]=v.dot(error);const double variance=(e.transpose()*miss_covariance*e).value();if(!std::isfinite(variance)||variance< -1e-10)throw std::invalid_argument("Invalid impact variance");gate.stddev[axis]=std::sqrt(std::max(0.,variance));}
                            const auto view=firing.muzzle_position-plate.center;gate.view_cosine=plate.outward_normal().dot(view)/cv::norm(view);
                            gate.distance=cv::norm(view);
                            gate.reachable &=mechanics->to_joints(firing.reference,result.joint_feedback.angle[0]).reachable;
                            } catch(const std::invalid_argument&) { gate.ballistic=false; }
                        }
                        result.fire=fire_control.evaluate(gate);
                        const auto dispatch_clock=steady_now();
                        const auto wire_time=unix_now();
                        const auto dispatch=monotonic ? dispatch_clock : wire_time;
                        const bool dispatch_clock_ok=monotonic || bridge.observe(dispatch_clock,dispatch);
                        if(!dispatch_clock_ok){input_.reset();++generation_;}
                        if(!dispatch_clock_ok||token.stop_requested()||dispatch<input->frame_ns||dispatch<input->observation_ns||
                           (dispatch-input->frame_ns)*1e-9>config_.timeout_seconds||(dispatch-input->observation_ns)*1e-9>config_.timeout_seconds)
                            throw std::invalid_argument("Control result expired before dispatch");
                        if(result.fire.fire&&((dispatch-input->frame_ns)*1e-9>config_.fire.max_frame_age||
                           (dispatch-input->observation_ns)*1e-9>config_.fire.max_observation_age||dispatch-sent_time>2'000'000ULL)){
                            result.fire.fire=false;result.fire.reason="decision_expired_before_dispatch";
                        }
                        send_(wire_time,plan->command_angle,cv::norm(center-feedback.observer((dispatch-input->frame_ns)*1e-9).position),result.fire.fire);
                        result.command_ns=wire_time;result.sent_ns=unix_now();
                        if(result.fire.fire)fire_control.sent(dispatch);
                        if(result.fire.fire && direct_spin){
                            direct_ready=Clock::time_point(std::chrono::ceil<Clock::duration>(
                                std::chrono::nanoseconds(dispatch_clock)))+
                                std::chrono::ceil<Clock::duration>(std::chrono::duration<double>(config_.fire.interval_seconds));
                        }
                        last_reference=angular_reference.front().angle;
                        if(config_.actuator.enabled)actuator->sent(monotonic ? steady_now() : result.sent_ns,model_command);
                        result.plan=std::move(plan);active=true;
                        if (center_only) result.status="Tracking center / no ballistic reference";
                        else if (partial) result.status="Tracking solved prefix / tail held";
                        else result.status=config_.actuator.enabled?"Tracking aim reference / actuator MPC":"Tracking aim reference / kinematic MPC";
                    } else {halt();result.status="Stopped: solve result expired or invalidated";}
                }catch(const std::invalid_argument& e){if(!result.sent_ns&&result.fire.fire){result.fire.fire=false;result.fire.reason="cancelled_before_dispatch";}halt();result.status=std::string("Stopped: ")+e.what();}
            }
            if (monotonic) {
                // Convert output only. Never feed these wall timestamps back into the loop.
                const auto offset=wall-tick_ns;
                result.reference_start_ns+=offset;
                for (auto& sample:result.aim) {
                    sample.launch_ns+=offset;
                    sample.hit_ns+=offset;
                }
            }
            deadline+=period;
            // Adjust before acquiring the next image. Never queue or reuse a fire decision.
            if(direct_ready){
                if(!active || !input || !input->fast_spin || deadline>=*direct_ready){
                    direct_ready.reset();
                }else{
                    deadline+=cooldown_tick_shift(*direct_ready-deadline,period);
                }
            }
            const auto finished=Clock::now();
            if(deadline<=finished) {const auto missed=(finished-deadline)/period+1;skipped+=missed;deadline+=period*missed;}
            result.skipped_ticks=skipped;
            if(csv)csv<<tick_ns<<','<<result.frame_ns<<','<<result.observation_ns<<','<<result.command_ns<<','<<result.sent_ns<<','
                <<result.frame_age<<','<<result.observation_age<<','<<result.tick_interval<<','<<result.lateness<<','<<skipped<<','
                <<(result.plan?result.plan->solve_ms:0)<<','<<result.reference_ms<<','<<result.control_ns<<','<<result.reference_start_ns<<','
                <<(result.plan?result.plan->primal_residual:0)<<','<<(result.plan?result.plan->dual_residual:0)<<','
                <<(result.aim.empty()?-1:result.aim.front().slot)<<','<<(result.aim.empty()?0:result.aim.front().hit_ns)<<','
                <<(result.aim.empty()?0:result.aim.front().flight_seconds)<<','<<(result.aim.empty()?0:result.aim.front().residual_m)<<','
                <<result.muzzle_assumed_camera<<','<<config_.actuator.enabled<<','
                <<(result.plan?result.plan->command_angle[0]:0)<<','<<(result.plan?result.plan->command_angle[1]:0)<<','
                <<result.feedback.angle[0]<<','<<result.feedback.angle[1]<<','
                <<(result.aim.empty()?0:result.aim.front().reference.angle[0])<<','<<(result.aim.empty()?0:result.aim.front().reference.angle[1])<<','
                <<(result.plan?result.plan->iterations:0)<<','<<(result.plan?result.plan->converged:false)<<','<<result.mechanical_reachable<<','<<result.fire.fire<<','<<result.fire.reason<<','
                <<result.fire.miss[0]<<','<<result.fire.miss[1]<<','<<result.fire.stddev[0]<<','<<result.fire.stddev[1]<<','<<result.fire_slot<<','<<result.spin_hold<<','<<result.status<<'\n';
            {std::lock_guard lock(mutex_);report_=std::move(result);}
        }
        halt();
    }catch(const std::exception& e) {
        try{send_(unix_now(),{},-1,false);}catch(...){}
        std::lock_guard lock(mutex_);report_.plan.reset();report_.status=std::string("Control worker failed: ")+e.what();
    }
}
} // namespace ekf
