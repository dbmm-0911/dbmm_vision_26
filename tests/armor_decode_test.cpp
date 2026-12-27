#include "armor_pose_detector.hpp"
#include <stdexcept>
int main(){
 ekf::DetectorConfig config{};config.confidence_threshold=.5;config.nms_threshold=.45;
 cv::Mat output=cv::Mat::zeros(17,4,CV_32F);
 for(int i=0;i<4;++i){output.at<float>(0,i)=60+80*i;output.at<float>(1,i)=100;output.at<float>(2,i)=60;output.at<float>(3,i)=30;output.at<float>(4,i)=i==0?.01:.9-i*.01;
  for(int j=0;j<4;++j){output.at<float>(5+j*3,i)=60+80*i;output.at<float>(6+j*3,i)=100;output.at<float>(7+j*3,i)=i==0?.01:.6+.05*i;}}
 for(bool transpose:{false,true}){
  auto decoded=ekf::decode_armor_pose_output(transpose?cv::Mat(output.t()):output,config,{640,480},1,0,0);
  if(decoded.size()!=3)throw std::runtime_error("Filtered candidate count");
  for(int i=0;i<3;++i)for(float score:decoded[i].keypoint_confidence)if(std::abs(score-(.65+.05*i))>1e-5)throw std::runtime_error("NMS used a filtered index for original keypoint confidence");
 }
 // NaN and huge finite (1e30F) coordinates must not trigger float-to-int overflow UB.
 cv::Mat bad_out=cv::Mat::zeros(17,4,CV_32F);
 bad_out.at<float>(0,0)=std::numeric_limits<float>::quiet_NaN();
 bad_out.at<float>(1,0)=100;bad_out.at<float>(2,0)=40;bad_out.at<float>(3,0)=20;bad_out.at<float>(4,0)=.9F;
 bad_out.at<float>(0,1)=120;bad_out.at<float>(1,1)=100;bad_out.at<float>(2,1)=40;bad_out.at<float>(3,1)=20;bad_out.at<float>(4,1)=.9F;
 bad_out.at<float>(5,1)=std::numeric_limits<float>::quiet_NaN();
 bad_out.at<float>(0,2)=1e30F;bad_out.at<float>(1,2)=100;bad_out.at<float>(2,2)=40;bad_out.at<float>(3,2)=20;bad_out.at<float>(4,2)=.9F;
 bad_out.at<float>(0,3)=100;bad_out.at<float>(1,3)=100;bad_out.at<float>(2,3)=1e30F;bad_out.at<float>(3,3)=1e30F;bad_out.at<float>(4,3)=.9F;
 auto decoded_bad = ekf::decode_armor_pose_output(bad_out,config,{640,480},1,0,0);
 if(decoded_bad.size()!=1 || decoded_bad[0].box.width!=639 || decoded_bad[0].box.height!=479)
  throw std::runtime_error("Abnormal float coordinate handling failed");
}
