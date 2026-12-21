#include "app_config.hpp"
#include "light_bar_refinement.hpp"
#include <opencv2/imgproc.hpp>
#include <opencv2/imgcodecs.hpp>
#include <stdexcept>
int main(int argc,char**argv){if(argc!=3)return 1;auto c=ekf::load_config(argv[1]).detector.light_bar;c.geometric_fallback=true;c.target_color=2;
 cv::Mat image(160,240,CV_8UC3,cv::Scalar(20,20,20));cv::rectangle(image,{60,50,5,40},{255,160,0},cv::FILLED);cv::rectangle(image,{140,50,5,40},{255,160,0},cv::FILLED);cv::rectangle(image,{190,50,5,40},{0,0,255},cv::FILLED);
 auto pairs=ekf::detect_light_pairs(image,c);if(pairs.size()!=1||!pairs[0].geometric_candidate||!pairs[0].light_refined)throw std::runtime_error("RGB same-color pair detection");
 auto strict=pairs;strict[0].light_refined=false;c.allow_network_fallback=false;ekf::refine_armor_keypoints(image,strict,c);if(strict.size()!=1||!strict[0].light_refined)throw std::runtime_error("Convex search polygon refinement");
 image.setTo(cv::Scalar(20,20,20));cv::rectangle(image,{60,50,5,40},{255,160,0},cv::FILLED);cv::line(image,{140,50},{150,90},{255,160,0},4);
 if(!ekf::detect_light_pairs(image,c).empty())throw std::runtime_error("Divergent trim must not pair with armor light");
 image.setTo(cv::Scalar(20,20,20));
 cv::line(image,{60,50},{60,90},{255,160,0},1);
 cv::line(image,{140,50},{140,90},{255,160,0},1);
 auto thin=ekf::detect_light_pairs(image,c);
 if(thin.size()!=1)throw std::runtime_error("Foreshortened single-pixel strips must remain observable");
 image.setTo(cv::Scalar(20,20,20));
 cv::line(image,{60,50},{60,53},{255,160,0},1);
 cv::line(image,{140,50},{140,53},{255,160,0},1);
 if(!ekf::detect_light_pairs(image,c).empty())throw std::runtime_error("Short colored fragments must not become plates");

 image.setTo(cv::Scalar(20,20,20));
 for(int y=50;y<90;y+=6){int dx=(y-50)/6;cv::line(image,{60-dx,y},{60-dx,y+3},{255,160,0},1);cv::line(image,{140-dx,y},{140-dx,y+3},{255,160,0},1);}
 if(ekf::detect_light_pairs(image,c).size()!=1)throw std::runtime_error("Small raster gaps in oblique strips must reconnect");

 auto recorded=cv::imread(argv[2]);
 if(recorded.empty())throw std::runtime_error("Missing recorded oblique-strip fixture");
 auto actual=ekf::detect_light_pairs(recorded,c);
 if(actual.size()!=2)throw std::runtime_error("Recorded frame must yield both adjacent plates");
 for(const auto& pair:actual)
  if(pair.box.width>50||pair.box.x<700||pair.box.x>850)
   throw std::runtime_error("Recorded oblique lights paired across different plates");

}
