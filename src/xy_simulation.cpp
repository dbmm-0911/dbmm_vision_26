#include "xy_simulation.hpp"
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>

namespace ekf {

void XYSimulation::reset() {
    history_.clear();
    remainder_ns_ = 0;
    converged_ = false;
}

void XYSimulation::record(std::uint64_t timestamp_ns, cv::Vec2d center) {
    if (!std::isfinite(center[0]) || !std::isfinite(center[1])) {
        reset();
        return;
    }
    if (!history_.empty() && timestamp_ns <= previous_ns_) return;
    if (history_.empty() || timestamp_ns - previous_ns_ > 1'000'000'000) {
        reset();
        previous_ns_ = timestamp_ns;
        previous_ = center;
        state_ = {center, {}};
        start_ns_ = timestamp_ns;
        history_.push_back({0, center, center, 0});
        return;
    }

    // 固定步长推进虚拟点，当前采样位置作为定点参考，无需等待未来帧。
    const auto elapsed = timestamp_ns - previous_ns_;
    for (auto offset = period_ns - remainder_ns_; offset <= elapsed; offset += period_ns) {
        const auto current = previous_ + (center - previous_)*(double(offset)/elapsed);
        std::fill(future_.begin(), future_.end(), XYState{current, {}});
        const auto plan = controller_.solve(state_, future_);
        converged_ = plan.converged;
        state_ = plan.predicted.front();
        const double time = (previous_ns_ - start_ns_ + offset)*1e-9;
        history_.push_back({time, current, state_.position, cv::norm(state_.position-current)});
        if (history_.size() > 201) history_.pop_front();
    }
    remainder_ns_ = (remainder_ns_ + elapsed) % period_ns;
    previous_ = center;
    previous_ns_ = timestamp_ns;
}

cv::Mat XYSimulation::panel(std::span<const cv::Vec2d> forecast) const {
    if (!std::all_of(forecast.begin(), forecast.end(), [](const auto& p) {
            return std::isfinite(p[0]) && std::isfinite(p[1]);
        })) forecast = {};
    const cv::Scalar white(245,241,232), muted(180,165,146), grid(67,52,42);
    const cv::Scalar gold(70,190,255), cyan(212,221,42);
    cv::Mat image(900,480,CV_8UC3,cv::Scalar(34,24,17));
    auto label = [&](int x,int y,const std::string& s,double size,cv::Scalar color,int width=1) {
        cv::putText(image,s,{x,y},cv::FONT_HERSHEY_SIMPLEX,size,color,width,cv::LINE_AA);
    };
    auto line = [&](cv::Point a,cv::Point b,cv::Scalar color,int width=1) {
        cv::line(image,a,b,color,width,cv::LINE_AA);
    };
    label(25,48,"XY MPC",1.0,white,2);
    label(220,46,forecast.empty() ? "XY HISTORY" : "EKF  +1.0 s",0.78,muted);
    line({26,91},{64,91},gold,4);
    label(76,98,forecast.empty() ? "Center" : "Forecast",0.64,white);
    line({253,91},{291,91},cyan,3);
    label(303,98,"Simulated",0.64,white);
    if (history_.empty()) {
        label(62,440,"Waiting for EKF center",0.93,muted);
        return image;
    }
    cv::Vec2d lo = history_.front().reference, hi = lo;
    double max_error = 0.01;
    auto include = [&](const cv::Vec2d& p) {
        for (int j=0; j<2; ++j) {
            lo[j] = std::min(lo[j],p[j]);
            hi[j] = std::max(hi[j],p[j]);
        }
    };
    for (const auto& s : history_) {
        include(s.reference);
        include(s.position);
        max_error = std::max(max_error,s.error);
    }
    for (const auto& p : forecast) include(p);
    include(previous_);
    const double current_error = cv::norm(state_.position-previous_);
    max_error = std::max(max_error,current_error);
    const auto origin = (lo+hi)*0.5;
    const double span = std::max({0.5,hi[0]-lo[0],hi[1]-lo[1]})*1.15;
    auto point = [&](cv::Vec2d p) {
        const auto d = (p-origin)*(400/span);
        return cv::Point(240+cvRound(d[0]),345-cvRound(d[1]));
    };
    for (int i=-2; i<=2; ++i) {
        line({240+i*100,145},{240+i*100,545},grid);
        line({40,345+i*100},{440,345+i*100},grid);
    }
    label(38,133,"Y up   /   X right",0.51,muted);
    label(262,133,cv::format("%.3g m / grid",span/4),0.51,muted);
    const cv::Scalar past(100,120,150);
    for (std::size_t i=1; i<history_.size(); ++i)
        line(point(history_[i-1].reference),point(history_[i].reference),past,2);
    line(point(history_.back().reference),point(previous_),past,2);
    for (std::size_t i=1; i<history_.size(); ++i)
        line(point(history_[i-1].position),point(history_[i].position),cyan,3);
    auto last = previous_;
    for (const auto& p : forecast) {
        line(point(last),point(p),gold,4);
        last = p;
    }
    if (!forecast.empty())
        cv::drawMarker(image,point(last),gold,cv::MARKER_DIAMOND,19,3,cv::LINE_AA);
    cv::circle(image,point(previous_),12,gold,3,cv::LINE_AA);
    cv::circle(image,point(state_.position),7,cyan,-1,cv::LINE_AA);
    label(32,577,forecast.empty() ? "Ring: current center" : "Ring: now      Diamond: +1.0 s",0.64,muted);
    line({24,593},{456,593},grid);
    label(25,637,"Position error",0.68,white);
    label(260,638,cv::format("%.4f m",current_error),0.88,cyan,2);
    label(6,680,cv::format("%.2g",max_error),0.45,muted);
    label(25,801,"0",0.5,muted);
    line({76,675},{456,675},grid);
    line({76,795},{456,795},grid);
    auto error_point = [&](std::size_t i) {
        return cv::Point(456-cvRound((history_.size()-1-i)*config_.dt*380/10.0),
                         795-cvRound(120*history_[i].error/max_error));
    };
    for (std::size_t i=1;i<history_.size();++i)
        line(error_point(i-1),error_point(i),cyan,2);
    cv::circle(image,{456,795-cvRound(120*current_error/max_error)},3,cyan,-1,cv::LINE_AA);
    label(74,820,"-10 s",0.5,muted);
    label(420,820,"now",0.5,muted);
    label(25,871,"20 Hz",0.6,muted);
    label(173,871,history_.size()==1 ? "Ready" : converged_ ? "Converged" : "Iteration limit",
          0.6,converged_ ? cyan : gold);
    return image;
}
}  // namespace ekf
