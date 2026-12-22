#include "control_scheduler.hpp"
#include "app_config.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <string_view>
#include <iostream>
#include <source_location>
#include <thread>

using namespace ekf;
namespace {
void check(bool ok,std::source_location location=std::source_location::current()) {
    if(!ok)throw std::runtime_error("Scheduler check at line "+std::to_string(location.line()));
}
std::uint64_t now_ns(){return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::system_clock::now().time_since_epoch()).count();}
struct Command {std::uint64_t time;double distance;};
RobotTracker target(const AppConfig& config) {
    RobotTracker result(config.tracker);
    check(bool(result.initialize({{{4,0,0},3.141592653589793,1.,std::nullopt}})));
    return result;
}
const CameraTransform camera{{0,0,1,-1,0,0,0,-1,0},{},{}};
void wait_for(const std::function<bool()>& condition) {
    const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(3);
    while(!condition()&&std::chrono::steady_clock::now()<deadline) std::this_thread::sleep_for(std::chrono::milliseconds(2));
    check(condition());
}
}
int main(int argc,char**argv) {
    using namespace std::chrono_literals;
    check(argc==2);auto config=load_config(argv[1]);auto full_model=config.gimbal;
    // Optional offline timing run. Use EKF_CONTROL_CSV to capture per-tick data.
    if (const char* mode=std::getenv("IMCA_CONTROL_BENCH")) {
        const bool step=std::string_view(mode)=="step";
        std::vector<double> intervals;
        std::uint64_t previous=0;
        ControlScheduler run(full_model,[&](std::uint64_t t,cv::Vec2d angle,double distance){
            if(distance<0)return;
            check(std::abs(angle[0])<=full_model.max_yaw && std::abs(angle[1])<=full_model.max_pitch);
            if(previous)intervals.push_back((t-previous)*1e-6);
            previous=t;
        });
        const auto begin=std::chrono::steady_clock::now();
        for(int i=0;i<500;++i){
            std::this_thread::sleep_until(begin+i*10ms);
            RobotTracker tracker(config.tracker);
            const double yaw=step ? ((i/50)%2 ? -1.35 : 1.35) : std::atan(.5*std::sin(.04*i));
            const double x=step ? 4*std::cos(yaw) : 4;
            const double y=x*std::tan(yaw);
            check(bool(tracker.initialize({{{x,y,.3},3.141592653589793+(step?yaw:0),1.,std::nullopt}})));
            auto t=now_ns();
            run.publish({tracker,t,t,std::uint64_t(i+1),camera});
        }
        std::this_thread::sleep_until(begin+5s);
        run.stop();
        check(!intervals.empty());
        std::sort(intervals.begin(),intervals.end());
        std::cout<<"commands="<<intervals.size()+1<<" skipped="<<run.report().skipped_ticks
                 <<" median_ms="<<intervals[intervals.size()/2]<<" p99_ms="<<intervals[intervals.size()*99/100]
                 <<" max_ms="<<intervals.back()<<'\n';
        return 0;
    }
    config.gimbal.aim.plate_tracking=false;config.gimbal.aim.ballistic=false;config.gimbal.actuator.enabled=false;
    ClockBridge bridge;
    check(bridge.observe(100,1000));check(bridge.unixAt(200)==1100);
    check(!bridge.observe(300,100'001'200));check(bridge.unixAt(400)==100'001'300);
    check(!bridge.observe(500,1000));
    auto filter=target(config);const auto before=*filter.snapshot();
    // Two 40 ms old images 50 ms apart across a 464 ms wall-clock rollback.
    auto early=capture_steady_ns(960'000'000,1'000'000'000,500'000'000,.2);
    auto later=capture_steady_ns(546'000'000,586'000'000,550'000'000,.2);
    check(early && later && *later-*early==50'000'000);
    check(!capture_steady_ns(960'000'000,586'000'000,550'000'000,.2));
    check(!capture_steady_ns(300'000'000,586'000'000,550'000'000,.2));
    {
        auto c=config.gimbal;
        c.aim.ballistic=true;
        c.aim.max_flight_seconds=.25;
        c.mpc.dt=.01;
        c.mpc.horizon=40;
        const XYZState receding{{},{-4,0,0}};
        AimReferenceGenerator generator(c.aim);
        const auto prefix=generator.generate(filter,1,1,40,.01,receding,0,true);
        check(!prefix.empty() && prefix.size()<40);
        bool rejected_tail=false;
        try {generator.generate(filter,1,1,40,.01,receding,0);}
        catch(const std::invalid_argument&){rejected_tail=true;}
        check(rejected_tail);

        c.aim.max_flight_seconds=.01;
        c.timeout_seconds=.25;
        ControlScheduler follow(c,[](std::uint64_t,cv::Vec2d,double){});
        auto publish=[&](std::uint64_t wall,int seq) {
            auto st=std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count();
            auto steady=static_cast<std::uint64_t>(st);
            follow.publish({filter,wall,wall,std::uint64_t(seq),camera,steady,steady});
            wait_for([&]{auto r=follow.report();return r.frame_ns==wall && r.command_ns;});
            const auto r=follow.report();
            check(r.aim.empty() && r.plan && r.status.starts_with("Tracking center"));
        };
        const auto wall=now_ns();
        publish(wall,1);
        publish(wall-464'000'000,2);
        wait_for([&]{return follow.report().status.starts_with("Stopped: stale");});
        follow.stop();
    }
    auto predicted=filter.predictAt(1000,100'001'000);
    check(predicted.timestamp_ns==100'001'000);
    check((before.state-filter.snapshot()->state).norm()==0);
    check((before.covariance-filter.snapshot()->covariance).norm()==0);
    check(predicted.covariance.trace()>before.covariance.trace());
    bool rejected=false;try{filter.predictAt(1000,999);}catch(const std::invalid_argument&){rejected=true;}check(rejected);
    for(double dt:{.01,.02,.05}) {
        auto options=config.gimbal;options.mpc.dt=dt;options.control_period_seconds=0;options.timeout_seconds=.35;
        std::mutex mutex;std::vector<Command> commands;
        auto send=[&](std::uint64_t ns,cv::Vec2d,double distance){std::lock_guard lock(mutex);commands.push_back({ns,distance});};
        ControlScheduler scheduler(options,send);
        const auto start=now_ns();scheduler.publish({filter,start,start,1,camera});
        auto count=[&]{std::lock_guard lock(mutex);return std::count_if(commands.begin(),commands.end(),[](auto c){return c.distance>=0;});};
        // No further visual updates: control must still issue multiple periodic commands.
        wait_for([&]{return count()>=3;});
        wait_for([&]{std::lock_guard lock(mutex);return commands.size()>2&&commands.back().distance==-1;});
        scheduler.stop();
        std::lock_guard lock(mutex);
        std::vector<double> intervals;std::uint64_t previous=0;
        for(auto c:commands)if(c.distance>=0){check(c.time-start<=350'000'000ULL);if(previous)intervals.push_back((c.time-previous)*1e-9);previous=c.time;}
        check(intervals.size()>=2);
        std::sort(intervals.begin(),intervals.end());
        std::cout<<"period_ms="<<dt*1000<<" commands="<<count_if(commands.begin(),commands.end(),[](auto c){return c.distance>=0;})
            <<" median_interval_ms="<<intervals[intervals.size()/2]*1000<<'\n';
    }
    // Old observation + individually fresh image age previously passed two separate .2s gates.
    auto options=config.gimbal;options.mpc.dt=.01;options.timeout_seconds=.2;
    std::atomic<int> issued=0;
    ControlScheduler stale(options,[&](std::uint64_t,cv::Vec2d,double distance){if(distance>=0)++issued;});
    auto now=now_ns();stale.publish({filter,now-120'000'000,now-240'000'000,1,camera});
    std::this_thread::sleep_for(std::chrono::milliseconds(45));stale.stop();check(issued==0);
    std::atomic<int> slow_commands=0;
    ControlScheduler slow(options,[&](std::uint64_t,cv::Vec2d,double distance){
        if(distance>=0){++slow_commands;std::this_thread::sleep_for(std::chrono::milliseconds(28));}
    });
    now=now_ns();slow.publish({filter,now,now,1,camera});
    wait_for([&]{return slow.report().skipped_ticks>0;});
    slow.clear("explicit invalidation");slow.stop();check(slow_commands>0);
    // Exercise the production plate -> ballistic -> delayed-actuator path in the worker.
    auto full=full_model;full.actuator.enabled=true;full.timeout_seconds=.35;std::atomic<int> full_commands=0;
    ControlScheduler integrated(full,[&](std::uint64_t,cv::Vec2d angle,double distance) {
        if(distance>=0){check(std::isfinite(angle[0])&&std::isfinite(angle[1]));++full_commands;}
    });
    now=now_ns();integrated.publish({filter,now,now,1,camera});
    wait_for([&]{return full_commands>=3;});
    const auto report=integrated.report();
    integrated.clear("lost target");
    for (int i=0; i<2; ++i) {
        const auto cleared=integrated.report();
        check(!cleared.plan && cleared.aim.empty() && !cleared.command_ns && !cleared.frame_ns);
        check(cleared.status=="lost target");
        std::this_thread::sleep_for(std::chrono::milliseconds(25));
    }
    integrated.stop();
    check(report.plan.has_value()&&report.plan->converged);
    check(report.aim.size()==std::size_t(full.mpc.horizon));
    check(report.aim.front().hit_ns>report.aim.front().launch_ns);
    check(report.reference_start_ns==report.control_ns+std::llround(full.mpc.dt*1e9));
    std::cout<<"integrated_model_commands="<<full_commands<<" solve_ms="<<report.plan->solve_ms<<" reference_ms="<<report.reference_ms<<" flight_s="<<report.aim.front().flight_seconds<<'\n';
}
