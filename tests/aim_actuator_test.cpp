#include "aim_reference.hpp"
#include "actuator_mpc.hpp"
#include "app_config.hpp"
#include <cmath>
#include <algorithm>
#include <deque>
#include <iostream>
#include <fstream>
#include <iomanip>
#include <numbers>
#include <source_location>
using namespace ekf;
void check(bool ok,std::source_location at=std::source_location::current()) {
    if(!ok)throw std::runtime_error("Aim/actuator check line "+std::to_string(at.line()));
}
int main(int argc,char**argv) {
    check(argc==2||argc==3);
    std::ofstream csv;if(argc==3)csv.open(argv[2]);
    check(argc!=3||bool(csv));
    if(csv)csv<<"scenario,time_s,reference_yaw_rad,reference_pitch_rad,actual_yaw_rad,actual_pitch_rad,command_yaw_rad,command_pitch_rad,iterations,solve_ms\n"<<std::setprecision(12);
    auto record=[&](const char* scenario,double time,const GimbalState& desired,const GimbalState& actual,const GimbalPlan& plan) {
        if(csv)csv<<scenario<<','<<time<<','<<desired.angle[0]<<','<<desired.angle[1]<<','<<actual.angle[0]<<','<<actual.angle[1]<<','<<plan.command_angle[0]<<','<<plan.command_angle[1]<<','<<plan.iterations<<','<<plan.solve_ms<<'\n';
    };
    auto app=load_config(argv[1]);AimConfig aim;
    const auto hit=ballistic_intercept([](double){return cv::Vec3d(10,0,0);},{},{},aim,0);
    check(bool(hit));
    const double analytic=.5*std::asin(aim.gravity*10/(aim.projectile_speed*aim.projectile_speed));
    check(std::abs(hit->sight.angle[1]-analytic)<1e-9);
    auto verify=[&](const Intercept& h,cv::Vec3d muzzle,cv::Vec3d inherited) {
        auto landed=muzzle+(sight_direction(h.sight.angle)*aim.projectile_speed+inherited)*h.flight_seconds
            -cv::Vec3d(0,0,.5*aim.gravity*h.flight_seconds*h.flight_seconds);
        check(cv::norm(landed-h.target_position)<1e-7);
    };
    verify(*hit,{},{});
    auto crossing=ballistic_intercept([](double t){return cv::Vec3d(8,3*t,.5);},{0,0,.1},{1,0,0},aim,0);
    check(bool(crossing));verify(*crossing,{0,0,.1},{1,0,0});
    check(!ballistic_intercept([](double){return cv::Vec3d(1000,0,0);},{},{},aim,0));
    aim.gravity=0;
    auto straight=ballistic_intercept([](double){return cv::Vec3d(5,0,0);},{},{},aim,2*std::numbers::pi);
    check(bool(straight)&&std::abs(straight->flight_seconds-.2)<1e-9);
    check(std::abs(straight->sight.angle[0]-2*std::numbers::pi)<1e-9);
    RobotTracker target(app.tracker);check(bool(target.initialize({{{4,0,0},std::numbers::pi,1,std::nullopt}})));
    for(int slot=0;slot<4;++slot)for(double t:{0.,.002,.032,.5,2.})
        check(cv::norm(target.predicted_plate_center(slot,t)-target.predicted_plate(slot,t).center)<1e-10);
    const auto before=*target.snapshot();AimReferenceGenerator generator(app.gimbal.aim);
    const auto samples=generator.generate(target,1'000'000'000,1'020'000'000,20,.05,{},0);
    check(samples.size()==20&&samples[0].launch_ns==1'070'000'000);
    for(const auto& sample:samples){check(sample.slot>=0&&sample.slot<4);check(sample.hit_ns>sample.launch_ns);check(sample.residual_m<1e-6);}
    check((before.state-target.snapshot()->state).norm()==0);
    check((before.covariance-target.snapshot()->covariance).norm()==0);
    // Train a translating, rotating posterior from synthetic observations, then intercept its plate.
    const auto initial_center=target.center();const auto arm=target.plates()[0].center-initial_center;
    for(int i=1;i<=60;++i) {
        const double t=i*.02,a=.6*t;target.predict(.02);
        const cv::Vec3d p=initial_center+cv::Vec3d(0,.3*t,0)+cv::Vec3d(
            std::cos(a)*arm[0]-std::sin(a)*arm[1],std::sin(a)*arm[0]+std::cos(a)*arm[1],arm[2]);
        const std::vector<PlateMeasurement> obs{{p,std::numbers::pi+a,1,std::nullopt}};
        check(target.update(target.joint_observation(obs,target.plates(),{{0,0}})));
    }
    const auto moving=generator.generate(target,2'000'000'000,2'020'000'000,20,.05,{},0);
    for(const auto& s:moving) {
        const double age=(s.launch_ns-2'000'000'000)*1e-9;
        check(cv::norm(s.target_position-target.plates(age+s.flight_seconds)[s.slot].center)<1e-9);
        check(cv::norm(s.target_position-target.plates(age)[s.slot].center)>.005);
        check(target.plates(age+s.flight_seconds)[s.slot].outward_normal().dot(-s.target_position)/cv::norm(s.target_position)>=app.gimbal.aim.min_view_cosine);
    }
    const auto d=actuator_dynamics(50,.02,.05),half=actuator_dynamics(50,.02,.025);
    check(cv::norm(cv::Mat(d.a-half.a*half.a))<1e-12);
    check(cv::norm(d.b-(half.a*half.b+half.b))<1e-12);
    check(cv::norm(d.a*cv::Vec2d(.3,0)+d.b*.3-cv::Vec2d(.3,0))<1e-12);
    auto config=app.gimbal;ActuatorMpc mpc(config,config.actuator);
    {
        auto fast=config;
        fast.actuator.enabled=true;
        fast.control_period_seconds=.002;
        fast.mpc.dt=.02;
        fast.mpc.horizon=12;
        fast.mpc.velocity_weight=.04;
        ActuatorMpc controller(fast,fast.actuator);
        std::vector<GimbalState> refs(12,GimbalState{{.20,0},{-.8,0}});
        auto first=controller.solve(1000000000,{},refs);
        check(first.converged && first.command_angle[0]>0);
        check(first.command_angle[0]<=fast.max_rate[0]*fast.control_period()+1e-6);
    }
    GimbalState measured{};std::deque<TimedAngleCommand> pending;cv::Vec2d command{};
    double error2=0,max_error=0,max_solve=0;int count=0,converged=0;
    constexpr double h=.001;const double dt=config.mpc.dt;
    std::uint64_t now=1'000'000'000;
    for(int step=0;step<160;++step) {
        const double t=step*dt;
        const auto desired=[](double s){return GimbalState{{.12*std::sin(.8*s),.06*std::sin(.6*s)},
            {.096*std::cos(.8*s),.036*std::cos(.6*s)}};};
        std::vector<GimbalState> reference;
        for(int i=1;i<=config.mpc.horizon;++i)reference.push_back(desired(t+i*dt));
        auto plan=mpc.solve(now,measured,reference);max_solve=std::max(max_solve,plan.solve_ms);converged+=plan.converged;
        check(plan.primal_residual<1e-4);
        check(plan.command_angle[1]>=config.min_pitch-1e-4&&plan.command_angle[1]<=config.max_pitch+1e-4);
        for(const auto& p:plan.predicted)for(int axis=0;axis<2;++axis)check(std::abs(p.rate[axis])<=config.max_rate[axis]+1e-3);
        mpc.sent(now,plan.command_angle);
        pending.push_back({now+std::uint64_t(std::llround(config.actuator.input_delay_seconds*1e9)),plan.command_angle});
        const auto predicted=plan.predicted.front();
        for(int j=0;j<std::lround(dt/h);++j) {
            const auto at=now+std::uint64_t(std::llround(j*h*1e9));
            while(!pending.empty()&&pending.front().apply_ns<=at){command=pending.front().angle;pending.pop_front();}
            // Independent forward Euler integration, not the MPC matrix propagator.
            for(int axis=0;axis<2;++axis) {
                const double acceleration=(50*(command[axis]-measured.angle[axis])-measured.rate[axis])/.02;
                check(std::abs(acceleration)<=config.max_acceleration[axis]+.12);
                measured.angle[axis]+=measured.rate[axis]*h;measured.rate[axis]+=acceleration*h;
            }
        }
        record("matched_sine",t+dt,desired(t+dt),measured,plan);
        check(cv::norm(measured.angle-predicted.angle)<.001);
        now+=std::uint64_t(std::llround(dt*1e9));
        if(step>20){const double error=cv::norm(measured.angle-desired(t+dt).angle);error2+=error*error;max_error=std::max(max_error,error);++count;}
    }
    std::cout<<"closed_loop_rmse_rad="<<std::sqrt(error2/count)<<" max_error_rad="<<max_error<<" max_solve_ms="<<max_solve<<" converged_ticks="<<converged<<"/160\n";
    check(std::sqrt(error2/count)<.015);
    // Constrained step, including acceleration bounds between the MPC sample times.
    ActuatorMpc step_mpc(config,config.actuator);GimbalState state{};
    std::deque<TimedAngleCommand> fifo;cv::Vec2d held{};
    for(int tick=0;tick<100;++tick) {
        std::vector<GimbalState> step_ref(config.mpc.horizon,GimbalState{{.6,.3},{}});
        const auto plan=step_mpc.solve(now,state,step_ref);check(plan.converged);
        step_mpc.sent(now,plan.command_angle);fifo.push_back({now+std::uint64_t(std::llround(config.actuator.input_delay_seconds*1e9)),plan.command_angle});
        for(int j=0;j<50;++j) {
            auto at=now+std::uint64_t(j)*1'000'000;
            while(!fifo.empty()&&fifo.front().apply_ns<=at){held=fifo.front().angle;fifo.pop_front();}
            for(int axis=0;axis<2;++axis) {
                const double a=(50*(held[axis]-state.angle[axis])-state.rate[axis])/.02;
                check(std::abs(a)<=config.max_acceleration[axis]+.15);
                state.angle[axis]+=state.rate[axis]*h;state.rate[axis]+=a*h;
                check(std::abs(state.rate[axis])<=config.max_rate[axis]+.01);
            }
            check(state.angle[1]>=config.min_pitch-.001&&state.angle[1]<=config.max_pitch+.001);
        }
        record("constrained_step",(tick+1)*dt,step_ref.front(),state,plan);
        now+=50'000'000;
    }
    check(cv::norm(state.angle-cv::Vec2d(.6,.3))<.01);
    std::cout<<"constrained_step_final_error_rad="<<cv::norm(state.angle-cv::Vec2d(.6,.3))<<"\n";
    // Deliberately mismatch both model axes: K -20%, tau +25%.
    ActuatorMpc uncertain(config,config.actuator);state={};fifo.clear();held={};error2=0;count=0;
    for(int tick=0;tick<160;++tick) {
        const double t=tick*dt;std::vector<GimbalState> ref;
        for(int i=1;i<=config.mpc.horizon;++i) {
            const double s=t+i*dt;ref.push_back({{.12*std::sin(.8*s),.06*std::sin(.6*s)},{.096*std::cos(.8*s),.036*std::cos(.6*s)}});
        }
        const auto plan=uncertain.solve(now,state,ref);check(plan.converged);
        uncertain.sent(now,plan.command_angle);fifo.push_back({now+std::uint64_t(std::llround(config.actuator.input_delay_seconds*1e9)),plan.command_angle});
        for(int j=0;j<50;++j) {
            auto at=now+std::uint64_t(j)*1'000'000;
            while(!fifo.empty()&&fifo.front().apply_ns<=at){held=fifo.front().angle;fifo.pop_front();}
            for(int axis=0;axis<2;++axis){const double a=(40*(held[axis]-state.angle[axis])-state.rate[axis])/.025;state.angle[axis]+=state.rate[axis]*h;state.rate[axis]+=a*h;}
        }
        record("mismatched_sine",t+dt,ref.front(),state,plan);
        now+=50'000'000;
        if(tick>20){const auto error=cv::norm(state.angle-ref.front().angle);error2+=error*error;++count;}
    }
    std::cout<<"mismatched_model_rmse_rad="<<std::sqrt(error2/count)<<'\n';check(std::sqrt(error2/count)<.015);
    // Replay the simulator's axis PID equations at an explicitly fixed 120 Hz.
    // This is a source-equation comparison, not a Bevy/Talos engine measurement.
    ActuatorMpc pid_mpc(config,config.actuator);state={};fifo.clear();held={};error2=0;count=0;
    cv::Vec2d previous_error{};const double pid_dt=1./120.;
    for(int tick=0;tick<160;++tick) {
        const double t=tick*dt;std::vector<GimbalState> ref;
        for(int i=1;i<=config.mpc.horizon;++i) {
            const double s=t+i*dt;ref.push_back({{.12*std::sin(.8*s),.06*std::sin(.6*s)},{.096*std::cos(.8*s),.036*std::cos(.6*s)}});
        }
        const auto plan=pid_mpc.solve(now,state,ref);check(plan.converged);
        pid_mpc.sent(now,plan.command_angle);fifo.push_back({now+std::uint64_t(std::llround(config.actuator.input_delay_seconds*1e9)),plan.command_angle});
        for(int j=0;j<6;++j) {
            auto at=now+std::uint64_t(std::llround(j*pid_dt*1e9));
            while(!fifo.empty()&&fifo.front().apply_ns<=at){held=fifo.front().angle;fifo.pop_front();}
            for(int axis=0;axis<2;++axis) {
                const double error=held[axis]-state.angle[axis];
                state.rate[axis]=std::clamp(50*error+.1*(error-previous_error[axis])/pid_dt,-100.,100.);
                previous_error[axis]=error;state.angle[axis]+=state.rate[axis]*pid_dt;
            }
            state.angle[1]=std::clamp(state.angle[1],config.min_pitch,config.max_pitch);
        }
        record("talos_pid_equations",t+dt,ref.front(),state,plan);now+=50'000'000;
        if(tick>20){const auto error=cv::norm(state.angle-ref.front().angle);error2+=error*error;++count;}
    }
    std::cout<<"talos_pid_equation_rmse_rad="<<std::sqrt(error2/count)<<'\n';check(std::sqrt(error2/count)<.015);
    // A changed measured state must alter the command even with the same target and history.
    ActuatorMpc first(config,config.actuator),second(config,config.actuator);
    std::vector<GimbalState> zero(config.mpc.horizon);
    GimbalState perturbation;perturbation.angle={.01,0};
    check(cv::norm(first.solve(now,{},zero).command_angle-second.solve(now,perturbation,zero).command_angle)>1e-4);
}
