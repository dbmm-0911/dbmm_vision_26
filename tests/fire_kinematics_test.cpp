#include "gimbal_kinematics.hpp"
#include "fire_control.hpp"
#include <opencv2/core/quaternion.hpp>
#include <numbers>
#include <source_location>
#include <stdexcept>
using namespace ekf;
void check(bool c,std::source_location at=std::source_location::current()){if(!c)throw std::runtime_error("Fire/kinematics line "+std::to_string(at.line()));}
int main(){
 GimbalTelemetry t;t.simulator=true;t.pitch_limit=std::numbers::pi/4;
 const auto mount=cv::Quatd::createFromAngleAxis(-25*std::numbers::pi/180,cv::Vec3d(0,1,0));t.mount_wxyz={mount.w,mount.x,mount.y,mount.z};
 GimbalKinematics k(t);check(std::abs(k.to_world({},0).angle[1]-25*std::numbers::pi/180)<1e-9);
 auto below=k.to_joints({{0,-30*std::numbers::pi/180},{}},0);check(!below.reachable);check(std::abs(below.state.angle[1]+t.pitch_limit)<1e-9);
 for(double tilt:{-.25,0.,.2}){
  auto parent=cv::Quatd::createFromAngleAxis(tilt,cv::Vec3d(1,0,0));t.parent_wxyz={parent.w,parent.x,parent.y,parent.z};GimbalKinematics transformed(t);
  for(double y:{-3.,-.5,.8,3.})for(double p:{-.7,0.,.7}){
   GimbalState q{{y,p},{.2,-.1}};auto world=transformed.to_world(q,y);auto inverse=transformed.to_joints(world,y);
   check(inverse.reachable&&cv::norm(inverse.state.angle-q.angle)<1e-7);check(cv::norm(inverse.state.rate-q.rate)<1e-5);
  }
 }
 auto projection=impact_error_projection({1,0,0},{25,0,0});check(cv::norm(projection*cv::Vec3d(1,0,0))<1e-12);check(cv::norm(projection*cv::Vec3d(0,1,0)-cv::Vec3d(0,1,0))<1e-12);
 FireConfig c;c.enabled=true;FireControl f(c);FireInput in;in.now_ns=1'000'000'000;in.simulator_authorized=true;in.mechanics=true;in.observation_eligible=true;in.reachable=true;in.converged=true;in.ballistic=true;in.slot=0;in.view_cosine=1;
 check(f.evaluate(in).reason=="settling");in.now_ns+=250'000'000;check(f.evaluate(in).fire);f.sent(in.now_ns);in.now_ns+=50'000'000;check(f.evaluate(in).reason=="cooldown");
 in.now_ns+=200'000'000;in.stddev={.001,.02};check(f.evaluate(in).reason=="outside_plate_envelope");
 in.stddev={};in.reachable=false;check(f.evaluate(in).reason=="mechanically_unreachable");in.reachable=true;in.simulator_authorized=false;check(!f.evaluate(in).fire);in.simulator_authorized=true;
 in.observation_age=.2;check(f.evaluate(in).reason=="stale_observation");in.observation_age=0;in.reference_transition=true;check(!f.evaluate(in).fire);in.reference_transition=false;
 in.observation_eligible=false;check(f.evaluate(in).reason=="unqualified_visual_observation");
 in.observation_eligible=true;in.spin_hold=true;in.distance=2;in.slot_observed=true;
 in.angle_error=.1;
 for(int i=0;i<4;++i){in.now_ns+=50'000'000;check(f.evaluate(in).reason=="waiting_for_plate");}
 in.slot=1;in.angle_error=0;in.now_ns+=50'000'000;check(f.evaluate(in).fire);
 in.angle_error=.012;in.miss={.024,0};in.now_ns+=50'000'000;check(f.evaluate(in).fire);
 in.miss[1]=.025;in.now_ns+=50'000'000;check(f.evaluate(in).reason=="outside_plate_envelope");
 in.miss={};in.angle_error=0;
 in.slot_observed=false;in.now_ns+=50'000'000;check(!f.evaluate(in).fire);
 in.slot_observed=true;in.now_ns+=100'000'000;check(f.evaluate(in).reason=="settling");
 in.hold_error=.1;check(f.evaluate(in).reason=="not_aligned");
 in.spin_hold=false;in.direct_spin=true;in.angle_error=.012;in.miss={.024,0};
 check(f.evaluate(in).reason=="settling");
 in.observed_span=.21;check(f.evaluate(in).fire);
 in.slot_observed=false;check(f.evaluate(in).reason=="unobserved_plate");
 in.slot_observed=true;in.miss[1]=.025;check(f.evaluate(in).reason=="outside_plate_envelope");
 in.miss={};in.reference_transition=true;check(!f.evaluate(in).fire);
}
