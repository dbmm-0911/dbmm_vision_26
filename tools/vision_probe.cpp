#include "app_config.hpp"
#include "light_bar_refinement.hpp"
#include <opencv2/imgcodecs.hpp>
#include <iostream>
int main(int argc,char**argv){try{
 if(argc!=3&&argc!=4)throw std::runtime_error("Usage: vision_probe CONFIG IMAGE");
 auto config=ekf::load_config(argv[1]);config.detector.backend=ekf::DetectorBackend::Cpu;config.detector.cuda_engine_path.clear();if(argc==4)config.detector.confidence_threshold=.001;
 auto image=cv::imread(argv[2]);if(image.empty())throw std::runtime_error("Missing image");
 ekf::ArmorPoseDetector detector(config.detector);ekf::ArmorPoseDetector::PreparedInput input;ekf::DetectorTimings timing;
 detector.prepare(image,input,timing);auto raw=detector.infer(image,input,timing);auto refined=raw;ekf::refine_armor_keypoints(image,refined,config.detector.light_bar);
 std::cout<<"raw="<<raw.size()<<" refined="<<refined.size()<<'\n';
 for(const auto& d:raw){std::cout<<"score="<<d.confidence<<" box="<<d.box<<" points=";for(auto p:d.keypoints)std::cout<<p;std::cout<<" kp=";for(auto c:d.keypoint_confidence)std::cout<<c<<',';std::cout<<'\n';}
 ekf::PnPSolver solver(config.pnp);for(const auto& d:refined){auto o=solver.solve(d);std::cout<<"refined_score="<<d.confidence<<" hsv="<<d.light_refined<<" fallback="<<d.network_corner_fallback<<" pnp="<<bool(o);for(auto p:d.keypoints)std::cout<<p;if(o)std::cout<<" pos="<<o->pose.tvec<<" reproj="<<o->pose.reprojection_error_px;std::cout<<'\n';}
}catch(std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
