#include "gimbal_view.hpp"

#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <numbers>

namespace ekf {
cv::Mat gimbal_panel(const GimbalPlan* plan, const GimbalState& feedback,
                     double dt, std::string_view status) {
    const cv::Scalar white(245,241,232), muted(180,165,146), grid(67,52,42),
                     gold(70,190,255), cyan(212,221,42);
    constexpr double degrees = 180/std::numbers::pi;
    cv::Mat image(900,600,CV_8UC3,cv::Scalar(34,24,17));
    const auto text = [&](int x,int y,const std::string& s,double size,cv::Scalar color,int width=1) {
        cv::putText(image,s,{x,y},cv::FONT_HERSHEY_SIMPLEX,size,color,width,cv::LINE_AA);
    };
    text(26,48,"GIMBAL MPC",0.95,white,2);
    text(26,84,std::string(status),0.61,muted);
    text(26,122,"Gold: target LOS   Cyan: gimbal plan",0.59,white);
    if (!plan || plan->predicted.empty()) {
        text(70,440,"Waiting for target / feedback",0.8,muted);
        text(26,873,"Talos yaw / pitch tracking",0.65,muted);
        return image;
    }
    const auto& current_target = plan->reference.front();
    const double yaw_error = std::remainder(current_target.angle[0]-feedback.angle[0],2*std::numbers::pi);
    const double pitch_error = current_target.angle[1]-feedback.angle[1];
    text(26,168,cv::format("Yaw %.2f deg   Pitch %.2f deg",feedback.angle[0]*degrees,feedback.angle[1]*degrees),0.68,cyan);
    text(26,209,cv::format("Next LOS error: %.2f / %.2f deg",yaw_error*degrees,pitch_error*degrees),0.61,gold);
    for (int axis = 0; axis < 2; ++axis) {
        const int top = 270+axis*250, bottom = top+155;
        double lo = feedback.angle[axis], hi = lo;
        for (const auto* states : {&plan->reference,&plan->predicted})
            for (const auto& s : *states) { lo = std::min(lo,s.angle[axis]); hi = std::max(hi,s.angle[axis]); }
        const double span = std::max(0.04,hi-lo)*1.15;
        const double middle = (lo+hi)*0.5;
        const auto y = [&](double a) { return cvRound((top+bottom)*0.5-(a-middle)*155/span); };
        const auto x = [&](std::size_t i) { return 65+cvRound((i+1)*500.0/plan->predicted.size()); };
        text(26,top-15,axis ? "PITCH / deg (up positive)" : "YAW / deg (unwrapped)",0.62,white);
        for (int k = 0; k <= 2; ++k) {
            const int py = top+k*(bottom-top)/2;
            cv::line(image,{65,py},{565,py},grid,1,cv::LINE_AA);
            text(2,py+4,cv::format("%.1f",(middle+span*(0.5-0.5*k))*degrees),0.4,muted);
        }
        for (int k = 0; k < 2; ++k) {
            const auto& states = k ? plan->predicted : plan->reference;
            cv::Point previous(65,y(feedback.angle[axis]));
            for (std::size_t i = 0; i < states.size(); ++i) {
                const cv::Point p(x(i),y(states[i].angle[axis]));
                if (k || i) cv::line(image,previous,p,k ? cyan : gold,k ? 2 : 1,cv::LINE_AA);
                cv::circle(image,p,2,k ? cyan : gold,-1,cv::LINE_AA);
                previous = p;
            }
        }
        text(65,bottom+24,"now",0.5,muted);
        text(475,bottom+24,cv::format("+%.2f s",dt*plan->predicted.size()),0.5,muted);
    }
    text(26,756,cv::format("Rate: %.2f / %.2f rad/s",feedback.rate[0],feedback.rate[1]),0.65,white);
    text(26,798,plan->converged ? "Converged" : "Iteration limit / feasible plan",0.6,plan->converged ? cyan : gold);
    text(420,798,cv::format("%d iter",plan->iterations),0.58,muted);
    text(26,840,plan->recovering ? "Recovering inside pitch travel" : plan->pitch_limited ? "Target clipped to pitch travel" : "Yaw wrap + pitch travel + rate limits",0.58,muted);
    text(26,880,"Control: yaw / pitch    Fire: OFF",0.62,white);
    return image;
}
}  // namespace ekf
