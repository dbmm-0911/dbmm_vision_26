#include "gimbal_kinematics.hpp"
#include <opencv2/core/quaternion.hpp>
#include <algorithm>
#include <cmath>
#include <numbers>
#include <stdexcept>
namespace ekf {
namespace {
cv::Matx33d rotation(cv::Vec4d q){double n=cv::norm(q);if(!std::isfinite(n)||n<.1)throw std::invalid_argument("Invalid actuator quaternion");return cv::Quatd(q[0]/n,q[1]/n,q[2]/n,q[3]/n).toRotMat3x3();}
}
GimbalKinematics::GimbalKinematics(const GimbalTelemetry& t):parent_(rotation(t.parent_wxyz)),mount_(rotation(t.mount_wxyz)*cv::Vec3d(1,0,0)),limit_(t.pitch_limit),current_pitch_(t.local_angle[1]) {
 if(!t.simulator||!std::isfinite(limit_)||limit_<=0||limit_>=1.55||!std::isfinite(current_pitch_))throw std::invalid_argument("Invalid joint limits");
}
cv::Vec2d GimbalKinematics::forward(cv::Vec2d q,double near) const {
 const double cy=std::cos(q[0]),sy=std::sin(q[0]),cp=std::cos(q[1]),sp=std::sin(q[1]);
 const auto v=parent_*cv::Vec3d(cy*(cp*mount_[0]-sp*mount_[2])-sy*mount_[1],sy*(cp*mount_[0]-sp*mount_[2])+cy*mount_[1],sp*mount_[0]+cp*mount_[2]);
 return {unwrap_near(std::atan2(v[1],v[0]),near),std::atan2(v[2],std::hypot(v[0],v[1]))};
}
cv::Matx22d GimbalKinematics::jacobian(cv::Vec2d q,double near) const {
 const double h=1e-5;const auto base=forward(q,near),a=forward(q+cv::Vec2d(h,0),base[0]),b=forward(q+cv::Vec2d(0,h),base[0]);
 return {(a[0]-base[0])/h,(b[0]-base[0])/h,(a[1]-base[1])/h,(b[1]-base[1])/h};
}
GimbalState GimbalKinematics::to_world(const GimbalState& q,double near) const {return {forward(q.angle,near),jacobian(q.angle,near)*q.rate};}
JointReference GimbalKinematics::to_joints(const GimbalState& world,double near) const {
 const auto v=parent_.t()*sight_direction(world.angle);const double radius=std::hypot(mount_[0],mount_[2]),alpha=std::atan2(mount_[2],mount_[0]);
 if(radius<.1)throw std::invalid_argument("Unsupported muzzle mount");
 const double root=std::asin(std::clamp(v[2]/radius,-1.,1.));double selected=0,best=1e100;bool valid=false;
 for(double p:{root-alpha,std::numbers::pi-root-alpha})for(int turn=-1;turn<=1;++turn){double candidate=p+turn*2*std::numbers::pi;bool inside=std::abs(candidate)<=limit_+1e-8&&std::abs(v[2])<=radius+1e-8;double cost=std::abs(candidate-current_pitch_)+(inside?0:10);if(cost<best){best=cost;selected=candidate;valid=inside;}}
 selected=std::clamp(selected,-limit_,limit_);
 const double x=std::cos(selected)*mount_[0]-std::sin(selected)*mount_[2];
 JointReference out;out.reachable=valid;out.state.angle={unwrap_near(std::atan2(v[1],v[0])-std::atan2(mount_[1],x),near),selected};
 const auto j=jacobian(out.state.angle,world.angle[0]);if(valid&&std::abs(cv::determinant(j))>1e-6)out.state.rate=j.inv()*world.rate;else out.state.rate={};return out;
}
}
