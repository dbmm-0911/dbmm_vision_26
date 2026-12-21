// Re-run PnP and association from recorded pixel corners and synchronized camera
// poses. No simulator target truth is read. This isolates tracking from detection.
#include "app_config.hpp"
#include "observation_frame.hpp"
#include "plate_association.hpp"
#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <fstream>
#include <iostream>
#include <filesystem>
namespace {
cv::Vec3d vec(const cv::FileNode& n){return {double(n[0]),double(n[1]),double(n[2])};}
cv::Matx33d mat(const cv::FileNode& n){cv::Matx33d m;int i=0;for(auto v:n)m.val[i++]=double(v);if(i!=9)throw std::runtime_error("Invalid camera matrix");return m;}
}
int main(int argc,char**argv){try{
 if(argc!=4)throw std::runtime_error("Usage: tracking_replay CONFIG RECORDED_FRAMES_DIR OUTPUT_CSV");
 auto c=ekf::load_config(argv[1]);ekf::PnPSolver pnp(c.pnp);ekf::ObservationFrame transform(c.camera);ekf::RobotTracker tracker(c.tracker);ekf::PlateAssociation association(c.association);
 std::vector<std::filesystem::path> files;for(auto e:std::filesystem::directory_iterator(argv[2]))if(e.path().extension()==".json")files.push_back(e.path());std::sort(files.begin(),files.end());
 std::ofstream out(argv[3]);out<<"timestamp_ns,sequence,candidates,observations,matches,initialized,observation_age_s,x,y,z,yaw,yaw_rate,pitch,roll\n";
 std::uint64_t previous=0,last=0;int resets=0,updates=0,missing=0;double max_age=0;
 for(auto path:files){cv::FileStorage f(path.string(),cv::FileStorage::READ);auto ns=std::stoull(f["timestamp_ns"].string());double dt=previous?(ns-previous)*1e-9:0;previous=ns;
  ekf::CameraTransform camera{mat(f["camera"]["optical_to_tracking"]),vec(f["camera"]["origin"]),std::nullopt};
  std::vector<ekf::PlateMeasurement> observed;int candidates=0;
  for(auto n:f["refined_detections"]){++candidates;ekf::ArmorDetection d;d.confidence=float(n["confidence"]);int k=0;for(auto p:n["keypoints"])d.keypoints[k++]={float(p[0]),float(p[1])};k=0;for(auto p:n["keypoint_confidence"])d.keypoint_confidence[k++]=float(p);
   std::optional<ekf::ArmorPose> prior;double best=1e100;cv::Point2d center;for(auto p:d.keypoints)center+=cv::Point2d(p)*.25;const auto box=cv::boundingRect(std::vector<cv::Point2f>(d.keypoints.begin(),d.keypoints.end()));
   if(tracker.initialized()&&dt<c.gimbal.timeout_seconds)for(auto plate:tracker.plates(dt)){auto optical=camera.rotation.t()*(plate.center-camera.origin);if(optical[2]<=.1)continue;cv::Point2d pixel(c.pnp.camera_matrix(0,0)*optical[0]/optical[2]+c.pnp.camera_matrix(0,2),c.pnp.camera_matrix(1,1)*optical[1]/optical[2]+c.pnp.camera_matrix(1,2));double distance=cv::norm(pixel-center);if(distance<best&&distance<std::max(12.,.5*std::hypot(box.width,box.height))){best=distance;ekf::ArmorPose pose;pose.tvec=optical;cv::Rodrigues(camera.rotation.t()*plate.rotation,pose.rvec);prior=pose;}}
   ekf::YawConstraint constraint;cv::Matx33d tilt=cv::Matx33d::eye();
                    if(auto snapshot=tracker.snapshot();c.pnp.yaw_support_from_tracker&&snapshot){const double p=snapshot->state[15],r=snapshot->state[16];tilt=cv::Matx33d(std::cos(p),0,std::sin(p),0,1,0,-std::sin(p),0,std::cos(p))*cv::Matx33d(1,0,0,0,std::cos(r),-std::sin(r),0,std::sin(r),std::cos(r));}
                    constraint.optical_from_level=camera.rotation.t()*tilt;
                    std::optional<ekf::YawConstraint> yaw_context=constraint;if(c.pnp.yaw_support_from_tracker&&!tracker.initialized())yaw_context.reset();
                    auto o=pnp.solve(d,prior,yaw_context);if(o){cv::Matx33d r;cv::Rodrigues(o->pose.rvec,r);observed.push_back(transform.measurement(*o,camera,camera.rotation*r));}
  }
  if(tracker.initialized()&&(ns-last)*1e-9>c.track_timeout_seconds){tracker=ekf::RobotTracker(c.tracker);++resets;}
  std::optional<ekf::PlateMatch> seed;size_t matched=0;
  if(tracker.initialized())tracker.predict(dt);else {seed=tracker.initialize(observed);if(seed){++matched;last=ns;}}
  if(tracker.initialized()&&observed.size()>matched){auto plates=tracker.plates();auto m=association.match(tracker,observed,plates,camera.origin,seed);if(!m.empty()&&tracker.update(tracker.joint_observation(observed,plates,m))){matched+=m.size();last=ns;}}
  if (const auto reason=tracker.reset_if_divergent(observed,matched!=0,dt)) {
      std::cerr<<"EKF reset at frame "<<f["sequence"].string()<<" ("<<reason<<")\n";
      matched=0;last=0;++resets;
  }
  if(matched)++updates;else ++missing;
  double age=last?(ns-last)*1e-9:0;max_age=std::max(max_age,age);out<<ns<<','<<f["sequence"].string()<<','<<candidates<<','<<observed.size()<<','<<matched<<','<<bool(seed)<<','<<age;
  if(auto s=tracker.snapshot())out<<','<<s->state[0]<<','<<s->state[1]<<','<<s->state[2]<<','<<s->state[9]<<','<<s->state[10]<<','<<s->state[15]<<','<<s->state[16];out<<'\n';
 }
 std::cout<<"frames="<<files.size()<<" updated="<<updates<<" missing="<<missing<<" resets="<<resets<<" max_observation_age_s="<<max_age<<'\n';
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
