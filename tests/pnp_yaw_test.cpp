#include "pnp_solver.hpp"
#include <opencv2/calib3d.hpp>
#include <cmath>
#include <stdexcept>
void check(bool x){if(!x)throw std::runtime_error("yaw-only regression failed");}
cv::Matx33d rz(double t){return {cos(t),-sin(t),0,sin(t),cos(t),0,0,0,1};}
int main(){
 ekf::PnPConfig config{{1300,0,720,0,1300,540,0,0,1},{},.135,.055,.25,5,16};
 std::array<cv::Point3f,4> model{{{-.0675f,-.0275f,0},{-.0675f,.0275f,0},{.0675f,.0275f,0},{.0675f,-.0275f,0}}};
 cv::Vec3d t(.1,.04,3.);ekf::YawConstraint constraint;
 // optical <- level: level +X goes forward, +Z goes up.
 constraint.optical_from_level={0,-1,0,0,0,-1,1,0,0};
 const double b=15*CV_PI/180;cv::Matx33d mount(0,sin(b),-cos(b),1,0,0,0,-cos(b),-sin(b));
 for(double tilt:{0.,.2})for(double yaw:{2.6,3.0,3.5}){
  const cv::Matx33d ry(cos(tilt),0,sin(tilt),0,1,0,-sin(tilt),0,cos(tilt));auto context=constraint;context.optical_from_level=constraint.optical_from_level*ry;
  auto R=context.optical_from_level*rz(yaw)*mount;cv::Vec3d rv;cv::Rodrigues(R,rv);std::vector<cv::Point2f> image;cv::projectPoints(std::vector<cv::Point3f>(model.begin(),model.end()),rv,t,config.camera_matrix,config.distortion,image);
  ekf::ArmorDetection d;d.confidence=1;std::copy(image.begin(),image.end(),d.keypoints.begin());
  auto fitted=ekf::fit_plate_yaw(d,model,t,config,context,yaw+.25);check(bool(fitted));check(!fitted->boundary);check(std::abs(fitted->yaw-yaw)<1e-3);check(fitted->rms_px<1e-3);
  config.yaw_only_enabled=false;auto original=ekf::PnPSolver(config).solve(d);config.yaw_only_enabled=true;auto reduced=ekf::PnPSolver(config).solve(d,std::nullopt,context);
  check(bool(original)&&bool(reduced));check(reduced->pose.yaw_refined);check(cv::norm(original->pose.tvec-reduced->pose.tvec)<1e-12);
 }
 auto invalid=constraint;invalid.optical_from_level=cv::Matx33d::zeros();ekf::ArmorDetection d;check(!ekf::fit_plate_yaw(d,model,t,config,invalid,0));
}
