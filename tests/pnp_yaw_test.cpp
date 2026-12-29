#include "observation_frame.hpp"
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

 // P1-1 回归：近正对仰视前哨站（mount_pitch = -15°）存在 IPPE 双解镜像分支；
 // 施加微小角点噪声令纯重投影偏向 -40° 错分支时，带重力先验的选支必须选回 -15° 物理分支。
 {
  const double elev = 20.0 * CV_PI / 180.0;  // 相机仰视 +20°（类似实录）
  const cv::Matx33d cam_pitch(cos(-elev), 0, sin(-elev), 0, 1, 0, -sin(-elev), 0, cos(-elev));
  const cv::Matx33d optical_to_world = cam_pitch * cv::Matx33d(0, 0, 1, -1, 0, 0, 0, -1, 0);
  const double ob = -15.0 * CV_PI / 180.0;
  const cv::Matx33d omount(0, sin(ob), -cos(ob), 1, 0, 0, 0, -cos(ob), -sin(ob));
  const cv::Matx33d R_world = rz(CV_PI - 0.12) * omount;
  const cv::Matx33d R_opt = optical_to_world.t() * R_world;
  cv::Vec3d rv_true;
  cv::Rodrigues(R_opt, rv_true);
  const cv::Vec3d t_true(0.05, -0.02, 2.2);
  std::vector<cv::Point2f> proj;
  cv::projectPoints(std::vector<cv::Point3f>(model.begin(), model.end()), rv_true, t_true,
                    config.camera_matrix, config.distortion, proj);
  // 施加亚像素纵向微扰模拟实测角点噪声。
  proj[0].y -= 0.45f; proj[1].y += 0.45f; proj[2].y += 0.35f; proj[3].y -= 0.35f;
  ekf::ArmorDetection od;
  od.confidence = 1.0f;
  od.armor_class = ekf::ArmorClass::Outpost;
  std::copy(proj.begin(), proj.end(), od.keypoints.begin());

  ekf::YawConstraint outpost_c;
  outpost_c.optical_from_level = optical_to_world.t();
  outpost_c.mount_pitch = ob;
  outpost_c.prefer_pitch_branch = true;
  outpost_c.refine_yaw = false;
  config.yaw_only_enabled = false;
  const auto branch_only = ekf::PnPSolver(config).solve(od, std::nullopt, outpost_c);
  check(bool(branch_only) && !branch_only->pose.yaw_refined);
  cv::Matx33d R_sel;
  cv::Rodrigues(branch_only->pose.rvec, R_sel);
  const cv::Vec3d n_sel = optical_to_world * R_sel * cv::Vec3d(0, 0, -1);
  const double p_sel_deg = std::asin(std::clamp(n_sel[2], -1.0, 1.0)) * 180.0 / CV_PI;
  check(std::abs(p_sel_deg - (-15.0)) < 12.0 && cv::norm(branch_only->pose.tvec - t_true) < 0.08);

  outpost_c.refine_yaw = true;
  const auto yaw_ref = ekf::PnPSolver(config).solve(od, std::nullopt, outpost_c);
  check(bool(yaw_ref) && yaw_ref->pose.yaw_refined);
  cv::Rodrigues(yaw_ref->pose.rvec, R_sel);
  const cv::Vec3d n_ref = optical_to_world * R_sel * cv::Vec3d(0, 0, -1);
  const double p_ref_deg = std::asin(std::clamp(n_ref[2], -1.0, 1.0)) * 180.0 / CV_PI;
  check(std::abs(p_ref_deg - (-15.0)) < 0.5 && cv::norm(yaw_ref->pose.tvec - t_true) < 0.08);

  // 普通车辆（Hero）在未开启 yaw_only_enabled 时必须保持自由解（含 -5°/0°/+5° 坡度不拉向 +15°）与原协方差下限；
  // 缺少 tracker_outpost 时不得对 Outpost 套用 +15°；yaw_support_from_tracker 且无支持轨时不得绕过门控拟合。
  const ekf::CameraTransform cam{cv::Matx33d(0, 0, 1, -1, 0, 0, 0, -1, 0), {0, 0, 0}};
  ekf::PnPConfig def_cfg = config;
  def_cfg.yaw_only_enabled = false;
  def_cfg.outpost_yaw_only_enabled = true;
  const ekf::PosePriors priors(def_cfg, cam, {}, nullptr, 0.03, false, 15.0 * CV_PI / 180.0, -15.0 * CV_PI / 180.0);
  check(!priors.yaw_constraint(ekf::ArmorClass::Hero).has_value());
  const auto out_yc = priors.yaw_constraint(ekf::ArmorClass::Outpost);
  check(out_yc && out_yc->prefer_pitch_branch && out_yc->refine_yaw &&
        std::abs(out_yc->mount_pitch - ob) < 1e-6);

  const ekf::PosePriors missing_outpost(def_cfg, cam, {}, nullptr, 0.03, false, 15.0 * CV_PI / 180.0, std::nullopt);
  check(!missing_outpost.yaw_constraint(ekf::ArmorClass::Outpost).has_value());

  ekf::PnPConfig sup_cfg = def_cfg;
  sup_cfg.yaw_only_enabled = true;
  sup_cfg.yaw_support_from_tracker = true;
  const ekf::PosePriors no_tracker(sup_cfg, cam, {}, nullptr, 0.03, false, 15.0 * CV_PI / 180.0, -15.0 * CV_PI / 180.0);
  check(!no_tracker.yaw_constraint(ekf::ArmorClass::Hero).has_value());
  const auto no_tracker_out = no_tracker.yaw_constraint(ekf::ArmorClass::Outpost);
  check(no_tracker_out && no_tracker_out->prefer_pitch_branch && !no_tracker_out->refine_yaw);

  for (double car_pitch_deg : {-5.0, 0.0, 5.0}) {
   const double cb = car_pitch_deg * CV_PI / 180.0;
   const double cy = 175.0 * CV_PI / 180.0;
   const cv::Matx33d cm(0, sin(cb), -cos(cb), 1, 0, 0, 0, -cos(cb), -sin(cb));
   cv::Vec3d crv;
   cv::Rodrigues(cam.rotation.t() * rz(cy) * cm, crv);
   const cv::Vec3d ct(0.03, -3.0 * std::tan(-10.0 * CV_PI / 180.0), 3.0);
   std::vector<cv::Point2f> cpx;
   def_cfg.project(std::vector<cv::Point3f>(model.begin(), model.end()), cpx, crv, ct);
   ekf::ArmorDetection cdet;
   cdet.confidence = 1.0f;
   cdet.armor_class = ekf::ArmorClass::Hero;
   std::copy(cpx.begin(), cpx.end(), cdet.keypoints.begin());
   const auto car_sol = ekf::PnPSolver(def_cfg).solve(cdet, std::nullopt, priors.yaw_constraint(ekf::ArmorClass::Hero));
   check(bool(car_sol) && !car_sol->pose.yaw_refined);
   cv::Matx33d cR;
   cv::Rodrigues(car_sol->pose.rvec, cR);
   const double got_pitch = std::asin(std::clamp((cam.rotation * cR * cv::Vec3d(0, 0, -1))[2], -1.0, 1.0)) * 180.0 / CV_PI;
   check(std::abs(got_pitch - car_pitch_deg) < 0.2);

   // 即使显式传 refine_yaw=false 给 yaw_only_enabled=true 的 PnPSolver，也不得绕过门控强行拟合。
   ekf::YawConstraint disabled_refine;
   disabled_refine.optical_from_level = cam.rotation.t();
   disabled_refine.mount_pitch = 15.0 * CV_PI / 180.0;
   disabled_refine.prefer_pitch_branch = false;
   disabled_refine.refine_yaw = false;
   const auto gated = ekf::PnPSolver(sup_cfg).solve(cdet, std::nullopt, disabled_refine);
   check(bool(gated) && !gated->pose.yaw_refined);

   // 验证普通车协方差下限保持基线（显著小于前哨站下限）。
   ekf::ArmorDetection out_same = cdet;
   out_same.armor_class = ekf::ArmorClass::Outpost;
   const auto out_cov_sol = ekf::PnPSolver(def_cfg).solve(out_same);
   check(bool(out_cov_sol) && car_sol->pose.pose_covariance && out_cov_sol->pose.pose_covariance);
   check((*car_sol->pose.pose_covariance)(0, 0) + 5e-5 < (*out_cov_sol->pose.pose_covariance)(0, 0));
  }
 }
}
