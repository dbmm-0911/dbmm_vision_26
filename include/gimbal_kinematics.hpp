#pragma once
#include "gimbal_mpc.hpp"
#include "gimbal_telemetry.hpp"
namespace ekf {
struct JointReference {GimbalState state;bool reachable=false;};
class GimbalKinematics {
public:
    explicit GimbalKinematics(const GimbalTelemetry& telemetry);
    GimbalState to_world(const GimbalState& joints,double yaw_near) const;
    JointReference to_joints(const GimbalState& world,double yaw_near) const;
private:
    cv::Matx33d parent_;
    cv::Vec3d mount_;
    double limit_,current_pitch_;
    cv::Vec2d forward(cv::Vec2d joint,double yaw_near) const;
    cv::Matx22d jacobian(cv::Vec2d joint,double yaw_near) const;
};
}
