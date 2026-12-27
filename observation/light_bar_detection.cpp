#include "light_bar_refinement.hpp"
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
namespace ekf {
std::vector<ArmorDetection> detect_light_pairs(const cv::Mat& bgr,const LightBarConfig& config){
 if(!config.geometric_fallback||!config.target_color)return {};
 cv::Mat hsv,mask,other;cv::cvtColor(bgr,hsv,cv::COLOR_BGR2HSV);
 if(config.target_color==2)cv::inRange(hsv,cv::Scalar(90,80,60),cv::Scalar(140,255,255),mask);
 else {cv::inRange(hsv,cv::Scalar(0,80,60),cv::Scalar(25,255,255),mask);cv::inRange(hsv,cv::Scalar(165,80,60),cv::Scalar(179,255,255),other);mask|=other;}
 // Group fragments across at most two-pixel raster gaps. Fit only ORIGINAL
 // foreground pixels so the grouping dilation cannot inflate PnP endpoints.
 cv::Mat connected,labels,stats,centroids;
 cv::dilate(mask,connected,cv::getStructuringElement(cv::MORPH_RECT,{3,3}));
 const int components=cv::connectedComponentsWithStats(connected,labels,stats,centroids);
 if(components>512)return {};
 struct Bar{cv::Point2f center,direction;float length,width;};std::vector<Bar> bars;
 for(int component=1;component<components;++component){
  const cv::Rect roi(stats.at<int>(component,cv::CC_STAT_LEFT),stats.at<int>(component,cv::CC_STAT_TOP),
                     stats.at<int>(component,cv::CC_STAT_WIDTH),stats.at<int>(component,cv::CC_STAT_HEIGHT));
  std::vector<cv::Point2f> points;
  for(int y=roi.y;y<roi.y+roi.height;++y)for(int x=roi.x;x<roi.x+roi.width;++x)
   if(mask.at<unsigned char>(y,x)&&labels.at<int>(y,x)==component)points.emplace_back(x,y);
  // Thin oblique strips may enclose zero contour area but have ample support.
  if(points.size()<std::size_t(std::max(5,config.min_contour_points)))continue;
  cv::PCA pca(cv::Mat(points).reshape(1),cv::Mat(),cv::PCA::DATA_AS_ROW);cv::Point2f direction(pca.eigenvectors.at<float>(0,0),pca.eigenvectors.at<float>(0,1));if(direction.y<0)direction*=-1;
  if(direction.y<.7||pca.eigenvalues.at<float>(0)<6*pca.eigenvalues.at<float>(1))continue;
  cv::Point2f mean(pca.mean.at<float>(0,0),pca.mean.at<float>(0,1));float lo=1e9,hi=-1e9,across_lo=1e9,across_hi=-1e9;const cv::Point2f n(direction.y,-direction.x);
  for(auto p:points){auto delta=p-mean;lo=std::min(lo,delta.dot(direction));hi=std::max(hi,delta.dot(direction));across_lo=std::min(across_lo,delta.dot(n));across_hi=std::max(across_hi,delta.dot(n));}
  if(hi-lo<config.min_length||(hi-lo+1)/(across_hi-across_lo+1)<3)continue;
  bars.push_back({mean+direction*((hi+lo)*.5F),direction,hi-lo+1,across_hi-across_lo+1});
 }
 if(bars.size()>128)return {}; // Bound pair work in clutter; neural candidates remain available.
 std::vector<ArmorDetection> candidates;
 for(int i=0;i<int(bars.size());++i)for(int j=i+1;j<int(bars.size());++j){
  auto l=bars[i],r=bars[j];if(l.center.x>r.center.x)std::swap(l,r);
  auto delta=r.center-l.center;float length=(l.length+r.length)*.5F,spacing=cv::norm(delta),similar=std::min(l.length,r.length)/std::max(l.length,r.length),parallel=l.direction.dot(r.direction);
  if(parallel<.995F||similar<.65F||spacing/length<1.5F||spacing/length>3.5F||std::abs(delta.dot((l.direction+r.direction)*.5F))>.35F*length)continue;
  ArmorDetection d;d.geometric_candidate=true;d.light_refined=true;d.light_color=config.target_color;
  d.confidence=std::clamp(parallel*similar,0.F,1.F);d.keypoint_confidence.fill(d.confidence);
  d.keypoints={l.center-l.direction*(l.length*.5F),l.center+l.direction*(l.length*.5F),r.center+r.direction*(r.length*.5F),r.center-r.direction*(r.length*.5F)};
  d.box=cv::boundingRect(std::vector<cv::Point2f>(d.keypoints.begin(),d.keypoints.end()))&cv::Rect({},bgr.size());
  if(std::all_of(d.keypoints.begin(),d.keypoints.end(),[&](auto p){return p.x>=1&&p.y>=1&&p.x<bgr.cols-1&&p.y<bgr.rows-1;}))candidates.push_back(d);
 }
 std::sort(candidates.begin(),candidates.end(),[](auto& a,auto& b){return a.confidence>b.confidence;});
 std::vector<ArmorDetection> result;for(auto& d:candidates){if(d.box.area()<=0)continue;bool overlap=false;for(const auto& r:result){double intersection=(d.box&r.box).area();if(intersection/std::max(1,std::min(d.box.area(),r.box.area()))>.5){overlap=true;break;}}if(!overlap)result.push_back(d);}
 return result;
}
}
