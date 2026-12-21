// Explicit diagnostic: virtual plate measurements, real Talos frames/actuator.
// This tool never reports virtual measurements as visual detections or hit truth.
#include "app_config.hpp"
#include "control_scheduler.hpp"
#include "detail/simulator_protocol.hpp"
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numbers>
#include <csignal>
using namespace ekf;
namespace {volatile std::sig_atomic_t stop=0;void quit(int){stop=1;}}
int main(int argc,char**argv) {
 try {
    if(argc!=4)throw std::runtime_error("Usage: gimbal_live_validate CONFIG FEEDBACK_CSV DURATION_SECONDS (virtual target; no visual detector)");
    auto config=load_config(argv[1]);const double duration=std::stod(argv[3]);
    if(!std::isfinite(duration)||duration<=0||duration>120)throw std::runtime_error("Duration must be in (0,120]");
    std::signal(SIGINT,quit);std::signal(SIGTERM,quit);
    SimulatorFrameReader reader(config.simulator);ObservationFrame coordinates(config.camera);
    // Read the existing Talos v2 RuntimeState without consuming any IPC slot.
    std::ifstream runtime(config.simulator.metadata_path,std::ios::binary);
    const auto following=[&] {
        runtime.clear();runtime.seekg(detail::talos::kMetadataSize-64+sizeof(std::uint64_t));
        char active=0;runtime.read(&active,1);return bool(runtime)&&active==1;
    };
    if(!following())throw std::runtime_error("Talos subscription OFF: enable F5 before actuator validation");
    std::ofstream csv(argv[2]);if(!csv)throw std::runtime_error("Cannot open feedback CSV");
    csv<<"source,sequence,timestamp_ns,elapsed_s,yaw_rad,pitch_rad,target_x,target_y,target_z\n"<<std::setprecision(15);
    ControlScheduler control(config.gimbal,[&](std::uint64_t ns,cv::Vec2d angle,double distance){reader.command_gimbal(ns,angle,distance);});
    RobotTracker target(config.tracker);std::uint64_t initial_ns=0,previous_ns=0;cv::Vec3d origin;GimbalState initial;double yaw=0;
    cv::Matx33d initial_plate_rotation;
    const auto start=std::chrono::steady_clock::now();int frames=0;
    std::cout<<"DIAGNOSTIC virtual target -> plate/ballistic reference -> MPC -> real Talos actuator; fire_advice=0\n"<<std::flush;
    while(!stop&&std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()<duration) {
        if(!following())throw std::runtime_error("Talos subscription disabled during actuator validation");
        SimulatorFrame frame;if(!reader.wait_for_frame(frame,std::chrono::milliseconds(100)))continue;
        const auto wall_ns=std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
        // A reconnect may expose an unread buffer left by the previous consumer.
        // Do not bind the diagnostic origin or time to that old frame.
        if(frame.timestamp_ns>std::uint64_t(wall_ns)||double(wall_ns-frame.timestamp_ns)*1e-9>config.gimbal.timeout_seconds)continue;
        const auto camera=coordinates.camera_transform(frame);if(!camera)continue;
        const auto sight=line_of_sight({camera->rotation*cv::Vec3d(0,0,1),{}},{},yaw,.001);yaw=sight.angle[0];
        if(!initial_ns){initial_ns=frame.timestamp_ns;origin=camera->muzzle_origin.value_or(camera->origin);initial=sight;}
        if(previous_ns&&frame.timestamp_ns<=previous_ns)continue;
        const double t=(frame.timestamp_ns-initial_ns)*1e-9;
        // First 10 s: fixed target; next 20 s: smooth moving virtual plate.
        const double motion=std::max(0.,t-10.);
        const cv::Vec2d aim=initial.angle+cv::Vec2d(.035+.06*(1-std::cos(.8*motion)),.015*(1-std::cos(.6*motion)));
        const auto point=origin+sight_direction(aim)*4.;
        std::vector<PlateMeasurement> measurement{{point,aim[0]+std::numbers::pi,1,std::nullopt}};
        if(!target.initialized()){
            if(!target.initialize(measurement))throw std::runtime_error("Virtual target initialization failed");
            initial_plate_rotation=target.plates()[config.tracker.initial_slot].rotation;
        }
        else {
            const double delta=aim[0]-initial.angle[0]-.035;
            const cv::Matx33d rz(std::cos(delta),-std::sin(delta),0,std::sin(delta),std::cos(delta),0,0,0,1);
            measurement[0].rotation=rz*initial_plate_rotation;
            target.predict((frame.timestamp_ns-previous_ns)*1e-9);
            if(!target.update(target.joint_observation(measurement,target.plates(),{{0,config.tracker.initial_slot}})))throw std::runtime_error("Virtual target update failed");}
        previous_ns=frame.timestamp_ns;
        control.publish({target,frame.timestamp_ns,frame.timestamp_ns,frame.sequence,*camera});
        csv<<"virtual_target_real_actuator,"<<frame.sequence<<','<<frame.timestamp_ns<<','<<t<<','<<sight.angle[0]<<','<<sight.angle[1]<<','<<point[0]<<','<<point[1]<<','<<point[2]<<'\n';++frames;
    }
    control.stop();std::cout<<"feedback_frames="<<frames<<" final_status="<<control.report().status<<'\n';
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
