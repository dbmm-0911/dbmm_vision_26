// Oracle-only model audit. Simulator marker observations are test inputs here;
// this executable has no image detector, aim generator, MPC or IPC command writer.
#include "app_config.hpp"
#include <opencv2/core/quaternion.hpp>
#include <opencv2/calib3d.hpp>
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
namespace {
cv::Vec3d vec(const cv::FileNode& n){return {double(n[0]),double(n[1]),double(n[2])};}
int slot(const std::string& name){if(name=="1_ARMOR_ROOT")return 0;if(name=="_ARMOR_ROOT")return 1;if(name=="2_ARMOR_ROOT")return 2;if(name=="3_ARMOR_ROOT")return 3;throw std::runtime_error("Unknown plate identity");}
}
int main(int argc,char**argv){try{
 if(argc<5)throw std::runtime_error("Usage: ekf_truth_replay CONFIG GEOMETRY_JSON SIMULATOR_FRAMES OUTPUT_CSV [--visible-only] [--start-ns N]");
 bool visible_only=false;std::uint64_t start_ns=0;
 for(int i=5;i<argc;++i){std::string flag=argv[i];if(flag=="--visible-only")visible_only=true;else if(flag=="--start-ns"&&i+1<argc)start_ns=std::stoull(argv[++i]);else throw std::runtime_error("Unknown audit option");}
 int reference_group=0;
 auto config=ekf::load_config(argv[1]).tracker;config.initial_slot=0;
 // Known precise oracle measurement uncertainty, not PnP's production R.
 config.measurement_stddev={.001,.001,.001,.01};config.orientation_stddev={.01,.01,.01};
 cv::FileStorage geometry(argv[2],cv::FileStorage::READ);auto mean=vec(geometry["geometry_mean"]);const auto offset=vec(geometry["body_center_offset_group0"]);config.geometry_mean=mean;
 ekf::RobotTracker tracker(config);std::vector<std::filesystem::path> files;for(auto e:std::filesystem::directory_iterator(argv[3]))if(e.path().extension()==".json")files.push_back(e.path());std::sort(files.begin(),files.end());
 std::ofstream out(argv[4]);if(!out)throw std::runtime_error("Cannot create output");out<<"timestamp_ns,sequence,initialized,matched,nis,center_error_m,plate_rms_m,yaw_rate_radps,truth_yaw_rate_radps,yaw_error_rad,r0_error_m,dr_error_m,dz_error_m\n";out.precision(12);
 std::uint64_t previous=0;int count=0;double max_center=0,sum_center=0;
 for(auto path:files){cv::FileStorage f(path.string(),cv::FileStorage::READ);if(std::stoull(f["timestamp_ns"].string())<start_ns)continue;std::string enemy;cv::Vec3d origin;cv::Matx33d body;double truth_rate=0,truth_yaw=0;
  for(auto t:f["targets"])if(int(t["controlled"])==0){enemy=t["robot_id"].string();origin=vec(t["origin_world"]);auto q=t["rotation_wxyz"];cv::Quatd quat{double(q[0]),double(q[1]),double(q[2]),double(q[3])};body=quat.normalize().toRotMat3x3();truth_rate=double(t["yaw_rate"]);truth_yaw=std::atan2(body(1,0),body(1,1));break;}
  if(enemy.empty())continue;
  std::array<ekf::PlateMeasurement,4> measured;std::array<bool,4> present{};
  for(auto p:f["plates"])if(p["robot_id"].string()==enemy){int s=slot(p["name"].string());auto corners=p["corners_world"];auto right=vec(corners[3])-vec(corners[0]);right*=1/cv::norm(right);auto inward=-vec(p["normal_world"]);inward*=1/cv::norm(inward);auto down=inward.cross(right);down*=1/cv::norm(down);right=down.cross(inward);cv::Matx33d r;for(int i=0;i<3;++i){r(i,0)=right[i];r(i,1)=down[i];r(i,2)=inward[i];}measured[s]={vec(p["center_world"]),std::nullopt,1.,r};present[s]=true;}
  if(!std::all_of(present.begin(),present.end(),[](bool b){return b;}))continue;
  auto ns=std::stoull(f["timestamp_ns"].string());if(previous&&ns<=previous)throw std::runtime_error("Non-increasing frame timestamp");double dt=previous?(ns-previous)*1e-9:0;
  std::vector<int> eligible;const auto camera=vec(f["camera"]["origin_world"]);
  for(int s=0;s<4;++s){auto view=camera-measured[s].center;auto normal=*measured[s].rotation*cv::Vec3d(0,0,-1);if(!visible_only||normal.dot(view)>.2*cv::norm(view))eligible.push_back(s);}
  if(eligible.empty())continue;
  previous=ns;
  bool seed=!tracker.initialized();int seed_slot=-1;
  if(seed){seed_slot=eligible.front();config.initial_slot=seed_slot;reference_group=config.slots[seed_slot].group;tracker=ekf::RobotTracker(config);if(!tracker.initialize({measured[seed_slot]}))throw std::runtime_error("Initialization failed");}else tracker.predict(dt);
  std::vector<ekf::PlateMeasurement> observations(measured.begin(),measured.end());std::vector<ekf::PlateMatch> matches;for(int s:eligible)if(s!=seed_slot)matches.push_back({std::size_t(s),std::size_t(s)});
  double nis=0;if(!matches.empty()){auto joint=tracker.joint_observation(observations,tracker.plates(),matches);nis=ekf::mahalanobis_squared(joint.innovation,joint.covariance);if(!tracker.update(joint))throw std::runtime_error("Oracle update rejected at "+std::to_string(ns));}auto state=*tracker.snapshot();auto adjusted_offset=offset+cv::Vec3d(0,0,reference_group*mean[2]);auto expected=origin+body*adjusted_offset;double error=cv::norm(tracker.center()-expected),plate_error=0;auto prediction=tracker.plates();for(int i=0;i<4;++i){auto d=prediction[i].center-measured[i].center;plate_error+=d.dot(d)/4;}
  out<<ns<<','<<f["sequence"].string()<<','<<seed<<','<<matches.size()<<','<<nis<<','<<error<<','<<std::sqrt(plate_error)<<','<<state.state[10]<<','<<truth_rate<<','<<ekf::wrap_angle(state.state[9]-truth_yaw)<<','<<state.state[12]-mean[0]<<','<<state.state[13]-mean[1]<<','<<state.state[14]-mean[2]<<'\n';++count;sum_center+=error*error;max_center=std::max(max_center,error);
 }
 std::cout<<"oracle_frames="<<count<<" center_rmse_m="<<std::sqrt(sum_center/std::max(1,count))<<" max_center_error_m="<<max_center<<'\n';
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
