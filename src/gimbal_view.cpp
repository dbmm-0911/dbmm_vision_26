#include "gimbal_view.hpp"

#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <numbers>

namespace ekf {
cv::Mat gimbal_panel(const GimbalPlan* plan, const GimbalState& feedback,
                     double dt, std::string_view status,std::string_view fire_status) {
    const cv::Scalar white(245,241,232), muted(180,165,146), grid(67,52,42),
                     gold(70,190,255), cyan(212,221,42);
    constexpr double degrees = 180/std::numbers::pi;
    cv::Mat image(900,600,CV_8UC3,cv::Scalar(34,24,17));
    const auto text = [&](int x,int y,const std::string& s,double size,cv::Scalar color,int width=1) {
        cv::putText(image,s,{x,y},cv::FONT_HERSHEY_SIMPLEX,size,color,width,cv::LINE_AA);
    };
    std::string fire_label(fire_status);std::replace(fire_label.begin(),fire_label.end(),'_',' ');
    text(26,48,"GIMBAL MPC",0.95,white,2);
    text(26,84,std::string(status),0.61,muted);
    text(26,122,"Gold: target LOS   Cyan: gimbal plan",0.59,white);
    if (!plan || plan->predicted.empty()) {
        text(70,440,"Waiting for target / feedback",0.8,muted);
        text(26,873,"Fire: "+fire_label,0.58,muted);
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
    text(26,880,"Fire: "+fire_label,0.58,fire_status.starts_with("SHOT")?gold:white);
    return image;
}
}  // namespace ekf

namespace ekf {
cv::Mat preview_panel(const AimPreview& preview, std::string_view status, bool show_mpc) {
    constexpr double deg = 180 / std::numbers::pi;
    const cv::Scalar white(245,241,232), muted(186,168,149), grid(73,56,44),
                     gold(70,190,255), cyan(212,221,42), marker(207,135,228);
    cv::Mat image(900,600,CV_8UC3,cv::Scalar(34,24,17));
    auto text = [&](int x,int y,const std::string& str,double size,cv::Scalar color,int thickness=1) {
        cv::putText(image,str,{x,y},cv::FONT_HERSHEY_SIMPLEX,size,color,thickness,cv::LINE_AA);
    };
    const auto& points = preview.points;
    const auto& now = points.front();
    const cv::Scalar fit_color(136,245,143);
    text(26,47,"BALLISTIC REFERENCE",0.78,white,2);
    if (show_mpc) {
        cv::line(image,{374,38},{418,38},fit_color,3,cv::LINE_AA);
        text(429,46,"MPC fit",0.68,fit_color,2);
    }
    text(28,85,std::string(status),0.60,muted);
    for (int axis=0; axis<2; ++axis) {
        const auto color = axis ? cyan : gold;
        const int top = 224 + axis*295, bottom = top+190;
        const int left = 26 + axis*290;
        text(left,130,axis ? "PITCH" : "YAW",0.54,color);
        text(left+85,130,now ? cv::format("%.2f deg",now->reference.angle[axis]*deg) : "--",0.71,color,2);
        text(26,top-20,axis ? "Pitch / deg   (up positive)" : "Yaw / deg   (unwrapped)",0.59,white);
        double lo=0, hi=0;
        bool first=true;
        for (const auto& p : points) if (p) {
            const double angle = p->reference.angle[axis]*deg;
            lo = first ? angle : std::min(lo,angle);
            hi = first ? angle : std::max(hi,angle);
            first=false;
        }
        if (show_mpc && preview.fit) {
            for (int i=0; i<=AimPreview::intervals; ++i) {
                const double angle = preview.fitted(i).angle[axis]*deg;
                lo = std::min(lo,angle);
                hi = std::max(hi,angle);
            }
        }
        const double mid=(hi+lo)/2, span=std::max(1.,(hi-lo)*1.18);
        auto x=[](int i){return 86+cvRound(i*478./AimPreview::intervals);};
        for (int k=0;k<=4;++k) {
            const int y=top+cvRound(k*(bottom-top)/4.);
            cv::line(image,{86,y},{564,y},grid);
            text(4,y+5,cv::format("%.2f",mid+span*(.5-k*.25)),.44,muted);
        }
        for (int i=0;i<=AimPreview::intervals;i+=10) {
            const int px=x(i);
            cv::line(image,{px,top},{px,bottom},grid);
            text(px-14,bottom+28,cv::format("%.1f",i*AimPreview::step_ns*1e-9),.5,muted);
        }
        text(584,bottom+28,"s",.46,muted);
        cv::Point prev;
        for (int i=0;i<=AimPreview::intervals;++i) {
            if (!points[i]) continue;
            const double angle=points[i]->reference.angle[axis]*deg;
            cv::Point p(x(i),cvRound(top+(.5-(angle-mid)/span)*(bottom-top)));
            if (i && points[i-1]) {
                if (points[i]->slot!=points[i-1]->slot) {
                    for (int y=top;y<bottom;y+=12)
                        cv::line(image,{p.x,y},{p.x,y+5},marker,1,cv::LINE_AA);
                    cv::circle(image,p,5,marker,1,cv::LINE_AA);
                } else cv::line(image,prev,p,color,2,cv::LINE_AA);
            }
            cv::circle(image,p,i ? 2 : 4,color,-1,cv::LINE_AA);
            prev=p;
        }
        if (show_mpc && preview.fit) {
            for (int i=0; i<=AimPreview::intervals; ++i) {
                const double angle = preview.fitted(i).angle[axis]*deg;
                const cv::Point p(x(i),cvRound(top+(.5-(angle-mid)/span)*(bottom-top)));
                if (i) cv::line(image,prev,p,fit_color,2,cv::LINE_AA);
                else cv::circle(image,p,5,fit_color,2,cv::LINE_AA);
                prev=p;
            }
        }
    }
    text(26,792,now ? cv::format("Plate %d    TOF %.1f ms",now->slot,now->flight_seconds*1000)
                    : "Plate --    TOF --",.65,white);
    text(360,792,"Plate switch",.56,marker);
    text(26,836,cv::format("%d / %d valid     Solve %.2f ms",
        int(std::count_if(points.begin(),points.end(),[](auto& p){return bool(p);})),int(points.size()),preview.solve_ms),.6,muted);
    if (!show_mpc) {
        text(26,878,"Reference only",.55,muted);
    } else if (preview.fit) {
        const auto& plan = *preview.fit;
        const char* state = plan.recovering ? "Recovery" : plan.pitch_limited ? "Pitch limit" :
                            plan.converged ? "Converged" : "Iteration limit";
        text(26,878,cv::format("MPC %.2f ms   %s",plan.solve_ms,state),.55,fit_color);
    } else {
        text(26,878,"MPC unavailable",.55,muted);
    }
    text(397,878,preview.camera_origin ? "Camera approx." : "Preview only",.53,muted);
    return image;
}
} // namespace ekf
