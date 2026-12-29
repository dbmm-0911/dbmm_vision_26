#include "thread_runtime.hpp"
#include "control_scheduler.hpp"
#include "actuator_mpc.hpp"
#include <cmath>
#include <opencv2/core/quaternion.hpp>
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
ControlScheduler::ControlScheduler(GimbalConfig config,Send send,ReadFeedback read_feedback,Observe observe)
    :config_(config),send_(std::move(send)),read_feedback_(std::move(read_feedback)),observe_(std::move(observe)) {
    if(!send_) throw std::invalid_argument("Missing control transport");
    GimbalMpc validate(config_);
    AimReferenceGenerator validate_aim(config_.aim);
    if(config_.outpost_aim){AimReferenceGenerator validate_outpost_aim(*config_.outpost_aim);}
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
    std::lock_guard lock(mutex_);input_.reset();++generation_;
    report_=ControlReport{};
    report_.status=reason;
    wake_.notify_all();
}
ControlReport ControlScheduler::report()const {std::lock_guard lock(mutex_);return report_;}
void ControlScheduler::run(std::stop_token token) {
    imca::configure_thread("CONTROL");
    GimbalFollower follower(config_);GimbalFeedback feedback(config_);ClockBridge bridge;
    AimReferenceGenerator aiming_default(config_.aim);
    AimReferenceGenerator aiming_outpost(config_.outpost_aim.value_or(config_.aim));
    double previous_solve_ms=0;
    std::optional<ActuatorMpc> actuator;
    if(config_.actuator.enabled)actuator.emplace(config_,config_.actuator);
    const auto period=std::chrono::ceil<Clock::duration>(std::chrono::duration<double>(config_.control_period()));
    auto deadline=Clock::now();std::uint64_t feedback_ns=0,previous_tick=0,last_generation=0,skipped=0;
    bool active=false;
    std::ofstream csv;
    auto reset=[&] {follower.reset();feedback.reset();feedback_ns=0;aiming_default.reset();aiming_outpost.reset();if(actuator)actuator->reset();};
    auto halt=[&] {if(active){send_(unix_now(),{},-1);active=false;}reset();};
    try {
    if(const char* path=std::getenv("EKF_CONTROL_CSV");path&&*path){csv.open(path);if(!csv)throw std::runtime_error("Cannot open EKF_CONTROL_CSV");}
    if(csv)csv<<"tick_ns,frame_ns,observation_ns,command_ns,sent_ns,frame_age_s,observation_age_s,interval_s,lateness_s,skipped_ticks,solve_ms,reference_ms,control_unix_ns,reference_start_ns,primal_residual,dual_residual,slot,hit_ns,flight_seconds,ballistic_residual_m,muzzle_assumed_camera,actuator_model,command_yaw_rad,command_pitch_rad,feedback_yaw_rad,feedback_pitch_rad,reference_yaw_rad,reference_pitch_rad,iterations,converged,feedback_age_ms,control_total_ms,status\n"<<std::setprecision(12);
        send_(unix_now(),{},-1);
        while(!token.stop_requested()) {
            std::optional<ControlInput> input;std::uint64_t generation;
            {
                std::unique_lock lock(mutex_);
                wake_.wait_until(lock,token,deadline,[&]{return generation_!=last_generation;});
                if(token.stop_requested())break;
                generation=generation_;input=input_;
            }
            // Called with mutex_ held. A concurrent clear owns the newer report.
            auto invalidate_locked = [&] {
                if (generation != generation_) return;
                input_.reset();
                generation = ++generation_;
            };
            if(generation!=last_generation){halt();last_generation=generation;}
            const auto latest_feedback = read_feedback_ ? read_feedback_() : std::optional<CameraFrame>{};
            const auto tick=Clock::now();const auto tick_ns=steady_now();
            ControlReport result;
            result.tick_steady_ns=tick_ns;
            if (input) result.source_sequence=input->sequence;
            result.tick_interval=previous_tick?(tick_ns-previous_tick)*1e-9:0;previous_tick=tick_ns;
            result.lateness=std::max(0.,std::chrono::duration<double>(tick-deadline).count());
            const auto wall = unix_now();
            const bool monotonic = input && input->steady_frame_ns;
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
                if(!clock_ok){std::lock_guard lock(mutex_);invalidate_locked();}
            } else {
                try {
                    auto feedback_time = input->frame_ns;
                    auto camera = input->camera;
                    if (read_feedback_) {
                        const auto& latest = latest_feedback;
                        if (!latest || !latest->gimbal_pose || !latest->motion)
                            throw std::invalid_argument("latest IMU unavailable");
                        const auto& q = latest->gimbal_pose->orientation_wxyz;
                        camera.gimbal_rotation = cv::Quatd(q[0],q[1],q[2],q[3]).normalize().toRotMat3x3(cv::QUAT_ASSUME_UNIT) * kOpticalToForwardLeftUp;
                        camera.motion = latest->motion;
                        const auto stamp = camera.motion->synchronized_ns ? camera.motion->synchronized_ns : camera.motion->received_ns;
                        if (stamp > tick_ns) throw std::invalid_argument("future IMU");
                        feedback_time = now - (tick_ns - stamp);
                    }
                    if(feedback_ns!=feedback_time) {
                        if(!feedback.record(feedback_time,camera.feedback_rotation(),camera.origin,camera.pivot_origin,camera.motion))
                            throw std::invalid_argument("invalid synchronized feedback");
                        feedback_ns=feedback_time;
                    }
                    result.motion = camera.motion;
                    double feedback_age = (now-feedback_time)*1e-9;
                    if (result.motion && result.motion->received_ns) {
                        const auto sample_ns = result.motion->synchronized_ns ? result.motion->synchronized_ns : result.motion->received_ns;
                        if (sample_ns > tick_ns)
                            throw std::invalid_argument("future serial feedback");
                        // 图像姿态可能已经插值或外推，避免再次补偿同一段时间。
                        const auto orientation_ns = result.motion->orientation_ns;
                        if (orientation_ns > tick_ns || (tick_ns-sample_ns)*1e-9 > config_.timeout_seconds)
                            throw std::invalid_argument("invalid feedback age");
                        feedback_age = (tick_ns-(orientation_ns ? orientation_ns : sample_ns))*1e-9;
                    }
                    result.feedback=feedback.state(feedback_age);
                    result.feedback_valid=true;

                    auto observer=feedback.observer(feedback_age);
                    result.muzzle_assumed_camera=!input->camera.muzzle_origin.has_value();
                    observer.position=input->camera.muzzle_origin.value_or(input->camera.origin)+observer.velocity*result.frame_age;
                    const double lead=config_.actuator.enabled?0:config_.command_delay_seconds;
                    observer.position+=observer.velocity*lead;
                    const auto reference_time=now+std::uint64_t(std::llround(lead*1e9));
                    const auto reference_started=Clock::now();
                    auto& aiming = (input->target_class == ArmorClass::Outpost) ? aiming_outpost : aiming_default;
                    result.aim=aiming.generate(input->target,input->frame_ns,reference_time,
                        config_.mpc.horizon,config_.mpc.dt,observer,result.feedback.angle[0], true);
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
                    // using fresh tracking data.
                    std::vector<GimbalState> angular_reference;
                    for (const auto& sample:result.aim) angular_reference.push_back(sample.reference);
                    if (partial) {
                        const auto hold = center_only
                            ? line_of_sight({first_position,{}}, {observer.position+observer.velocity*config_.mpc.dt,{}},
                                            result.feedback.angle[0],config_.min_target_distance).angle
                            : angular_reference.back().angle;
                        angular_reference.resize(config_.mpc.horizon,GimbalState{hold,{}});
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
                        const double submission=(steady_now()-tick_ns)*1e-9+previous_solve_ms*.001;
                        plan=actuator->solve(now,result.feedback,angular_reference,submission);
                        previous_solve_ms=plan->solve_ms;model_command=plan->command_angle;
                    } else plan=follower.update(tick_ns,result.feedback,legacy_reference,{},false);
                    const auto sent_clock=steady_now();
                    const auto sent_time=monotonic ? sent_clock : unix_now();
                    // Reject a result that expired or was invalidated while the solver was running.
                    std::lock_guard lock(mutex_);
                    const bool clock_stable=monotonic || bridge.observe(sent_clock,sent_time);
                    if(!clock_stable) invalidate_locked();
                    const bool still_valid=generation==generation_ && input_ &&
                        clock_stable && sent_time>=input->observation_ns &&
                        (sent_time-input->observation_ns)*1e-9<=config_.timeout_seconds &&
                        sent_time>=input->frame_ns && (sent_time-input->frame_ns)*1e-9<=config_.timeout_seconds;
                    if(plan && still_valid && !token.stop_requested()) {
                        const auto target=input->target.predictAt(input->frame_ns,sent_time);
                        const cv::Vec3d center(target.state[0],target.state[1],target.state[2]);
                        const auto dispatch_clock=steady_now();
                        const auto wire_time=unix_now();
                        const auto dispatch=monotonic ? dispatch_clock : wire_time;
                        const bool dispatch_clock_ok=monotonic || bridge.observe(dispatch_clock,dispatch);
                        if(!dispatch_clock_ok) invalidate_locked();
                        if(!dispatch_clock_ok||token.stop_requested()||dispatch<input->frame_ns||dispatch<input->observation_ns||
                           (dispatch-input->frame_ns)*1e-9>config_.timeout_seconds||(dispatch-input->observation_ns)*1e-9>config_.timeout_seconds)
                            throw std::invalid_argument("Control result expired before dispatch");
                        send_(wire_time,plan->command_angle,cv::norm(center-feedback.observer((dispatch-input->frame_ns)*1e-9).position));
                        result.command_ns=wire_time;result.sent_ns=unix_now();
                        if(config_.actuator.enabled)actuator->sent(monotonic ? steady_now() : result.sent_ns,model_command);
                        result.plan=std::move(plan);active=true;
                        if (center_only) result.status="Tracking center / no ballistic reference";
                        else if (partial) result.status="Tracking solved prefix / tail held";
                        else result.status=config_.actuator.enabled?"Tracking aim reference / actuator MPC":"Tracking aim reference / kinematic MPC";
                    } else {halt();result.status="Stopped: solve result expired or invalidated";}
                }catch(const std::invalid_argument& e){halt();result.status=std::string("Stopped: ")+e.what();}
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
            const auto finished=Clock::now();
            if(deadline<=finished) {const auto missed=(finished-deadline)/period+1;skipped+=missed;deadline+=period*missed;}
            result.skipped_ticks=skipped;
            if (observe_) observe_(result);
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
                <<(result.plan?result.plan->iterations:0)<<','<<(result.plan?result.plan->converged:false)<<','
                <<(result.motion ? (tick_ns-(result.motion->synchronized_ns ? result.motion->synchronized_ns : result.motion->received_ns))*1e-6 : 0)<<','
                <<std::chrono::duration<double,std::milli>(finished-tick).count()<<','<<result.status<<'\n';
            {
                std::lock_guard lock(mutex_);
                // Ignore in-flight work after clear and retain the reason while idle.
                if (generation == generation_ && (input || !clock_ok))
                    report_=std::move(result);
            }
        }
        halt();
    }catch(const std::exception& e) {
        try{send_(unix_now(),{},-1);}catch(...){}
        std::lock_guard lock(mutex_);report_.plan.reset();report_.status=std::string("Control worker failed: ")+e.what();
    }
}
} // namespace ekf
