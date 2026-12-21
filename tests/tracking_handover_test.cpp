#include "app_config.hpp"
#include "observation_frame.hpp"
#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <iostream>
#include <stdexcept>
void check(bool ok,const char* message){if(!ok)throw std::runtime_error(message);}
int main(int argc,char**argv){if(argc!=2)return 1;auto config=ekf::load_config(argv[1]);
 ekf::PnPSolver pnp(config.pnp);ekf::ObservationFrame frame(config.camera);
 const double pitch=15*CV_PI/180;
 const cv::Matx33d front(0,-std::sin(pitch),std::cos(pitch),-1,0,0,0,-std::cos(pitch),-std::sin(pitch));
 ekf::RobotTracker truth(config.tracker);check(bool(truth.initialize({{{2.788,0,0},CV_PI,1.,front}})),"truth initialization");const auto center=truth.center();const auto initial=truth.plates();
 const ekf::CameraTransform camera{{0,0,1,-1,0,0,0,-1,0},{0,0,.1},std::nullopt};
 const std::vector<cv::Point3f> model{{-.0675f,-.0275f,0},{-.0675f,.0275f,0},{.0675f,.0275f,0},{.0675f,-.0275f,0}};
 for(double rate:{.4,3.}){
  ekf::RobotTracker tracker(config.tracker);ekf::PlateAssociation association(config.association);double last=0,max_age=0;int updates=0;std::array<bool,4> slots{};
  for(int tick=0;tick<1500;++tick){double time=tick/60.,elapsed=std::max(0.,time-1.),ramp=rate/20.,angle=elapsed<ramp?10*elapsed*elapsed:rate*(elapsed-.5*ramp);cv::Matx33d spin(std::cos(angle),-std::sin(angle),0,std::sin(angle),std::cos(angle),0,0,0,1);
   std::vector<ekf::PlateMeasurement> observed;
   for(auto plate:initial){auto position=center+spin*(plate.center-center);auto rotation=spin*plate.rotation;auto normal=rotation*cv::Vec3d(0,0,-1);auto view=camera.origin-position;if(normal.dot(view)/cv::norm(view)<.45)continue;
    cv::Vec3d r;cv::Rodrigues(camera.rotation.t()*rotation,r);auto t=camera.rotation.t()*(position-camera.origin);std::vector<cv::Point2f> projected;cv::projectPoints(model,r,t,config.pnp.camera_matrix,config.pnp.distortion,projected);
    ekf::ArmorDetection detection;detection.confidence=1;detection.keypoint_confidence.fill(1);for(int k=0;k<4;++k)detection.keypoints[k]=projected[k]+cv::Point2f(.15F*std::sin(tick*.7+k),.15F*std::cos(tick*.3+k));
    std::optional<ekf::ArmorPose> prior;double best=1e9;
    cv::Point2d image_center;for(auto pixel:detection.keypoints)image_center+=cv::Point2d(pixel)*.25;
    const auto box=cv::boundingRect(std::vector<cv::Point2f>(detection.keypoints.begin(),detection.keypoints.end()));
    if(tracker.initialized())for(auto prediction:tracker.plates(1./60)){
     auto predicted_t=camera.rotation.t()*(prediction.center-camera.origin);if(predicted_t[2]<=.1)continue;
     const cv::Point2d predicted_pixel(config.pnp.camera_matrix(0,0)*predicted_t[0]/predicted_t[2]+config.pnp.camera_matrix(0,2),config.pnp.camera_matrix(1,1)*predicted_t[1]/predicted_t[2]+config.pnp.camera_matrix(1,2));
     const double distance=cv::norm(predicted_pixel-image_center);
     if(distance<best&&distance<std::max(12.,.5*std::hypot(box.width,box.height))){best=distance;ekf::ArmorPose pose;pose.tvec=predicted_t;cv::Rodrigues(camera.rotation.t()*prediction.rotation,pose.rvec);prior=pose;}
    }
    auto observation=pnp.solve(detection,prior);check(bool(observation),"projected PnP rejected");cv::Matx33d result;cv::Rodrigues(observation->pose.rvec,result);observed.push_back(frame.measurement(*observation,camera,camera.rotation*result));
   }
   std::optional<ekf::PlateMatch> seed;size_t matched=0;
   if(tracker.initialized())tracker.predict(1./60);else{seed=tracker.initialize(observed);matched=bool(seed);}
   if(tracker.initialized()&&observed.size()>matched){auto pred=tracker.plates();auto matches=association.match(tracker,observed,pred,camera.origin,seed);if(!matches.empty()&&tracker.update(tracker.joint_observation(observed,pred,matches))){matched+=matches.size();for(auto m:matches)slots[m.slot]=true;}}
   if(matched){last=time;++updates;}max_age=std::max(max_age,time-last);
  }
  std::cout<<"rate="<<rate<<" updates="<<updates<<" max_gap="<<max_age<<'\n';check(updates>1400,"handover loses too many updates");check(max_age<.2,"handover exceeds observation timeout");check(std::all_of(slots.begin(),slots.end(),[](bool x){return x;}),"handover did not visit all slots");check(cv::norm(tracker.center()-center)<.08,"center drift");
 }
 // The preliminary gate must use the observation's anisotropic range noise,
 // just as the joint innovation does; precise outliers must still be rejected.
 ekf::RobotTracker ranged(config.tracker);
 check(bool(ranged.initialize({{{2.788,0,0},CV_PI,1.,front}})),"range initialization");
 auto prediction=ranged.plates();
 ekf::PlateMeasurement uncertain{prediction[0].center+cv::Vec3d(.25,0,0),CV_PI,1.,prediction[0].rotation,cv::Matx33d(.01,0,0,0,.000009,0,0,0,.000009)};
 ekf::PlateAssociation association(config.association);
 check(association.match(ranged,{uncertain},prediction,camera.origin).size()==1,"range covariance lost in preliminary gate");
 uncertain.position_covariance=cv::Matx33d::eye()*.000009;
 check(association.match(ranged,{uncertain},prediction,camera.origin).empty(),"precise positional outlier accepted");

}
