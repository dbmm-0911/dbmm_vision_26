#include "xyz_simulation.hpp"
#include "detail/xyz_plot.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace ekf {
namespace {
bool finite(const XYZState& s) {
    for (int i = 0; i < 3; ++i)
        if (!std::isfinite(s.position[i]) || !std::isfinite(s.velocity[i])) return false;
    return true;
}

XYZState interpolate(const XYZState& a, const XYZState& b, double t) {
    return {a.position+(b.position-a.position)*t, a.velocity+(b.velocity-a.velocity)*t};
}
}  // namespace

void XYZSimulation::reset() {
    history_.clear();
    forecast_.clear();
    plan_ = {};
    remainder_ns_ = 0;
}

void XYZSimulation::record(std::uint64_t timestamp_ns, XYZState target,
                           std::span<const XYZState> forecast) {
    if (!forecast.empty() && forecast.size() != steps)
        throw std::invalid_argument("XYZ forecast must contain 20 states");
    if (!finite(target) || !std::all_of(forecast.begin(), forecast.end(), finite)) {
        reset();
        return;
    }
    if (!history_.empty() && timestamp_ns <= previous_ns_) return;
    forecast_.assign(forecast.begin(), forecast.end());
    if (forecast_.empty()) {
        for (int i = 1; i <= steps; ++i)
            forecast_.push_back({target.position+target.velocity*(i*dt), target.velocity});
    }
    if (history_.empty() || timestamp_ns-previous_ns_ > 1'000'000'000) {
        history_.clear();
        remainder_ns_ = 0;
        plan_ = {};
        previous_ns_ = start_ns_ = timestamp_ns;
        previous_ = target;
        state_ = {target.position, {}};
        history_.push_back({0, target, state_, 0});
        return;
    }

    const auto elapsed = timestamp_ns-previous_ns_;
    // 将当前帧及其预测序列重采样到控制时钟，所有参考点对应控制步的未来时刻。
    const auto at = [&](std::uint64_t offset_ns) {
        if (offset_ns <= elapsed)
            return interpolate(previous_, target, double(offset_ns)/elapsed);
        const auto ahead = offset_ns-elapsed;
        const auto index = static_cast<std::size_t>((ahead-1)/period_ns);
        const double alpha = double(ahead-index*period_ns)/period_ns;
        return interpolate(index == 0 ? target : forecast_[index-1], forecast_[index], alpha);
    };
    std::array<XYZState, steps> reference;
    for (auto offset = period_ns-remainder_ns_; offset <= elapsed; offset += period_ns) {
        for (int j = 0; j < steps; ++j)
            reference[j] = at(offset+(j+1)*period_ns);
        plan_ = controller_.solve(state_, reference);
        state_ = plan_.predicted.front();
        const auto current = at(offset);
        history_.push_back({(previous_ns_-start_ns_+offset)*1e-9, current, state_,
                            cv::norm(state_.position-current.position)});
        if (history_.size() > 201) history_.pop_front();
    }
    remainder_ns_ = (remainder_ns_+elapsed)%period_ns;
    previous_ = target;
    previous_ns_ = timestamp_ns;
}

cv::Mat XYZSimulation::panel() const {
    const cv::Scalar white(245,241,232), muted(180,165,146), grid(67,52,42),
                     gold(70,190,255), cyan(212,221,42), past(100,120,150);
    cv::Mat image(900,600,CV_8UC3,cv::Scalar(34,24,17));
    const auto label = [&](int x, int y, const std::string& s, double size, cv::Scalar color, int width=1) {
        cv::putText(image,s,{x,y},cv::FONT_HERSHEY_SIMPLEX,size,color,width,cv::LINE_AA);
    };
    const auto line = [&](cv::Point a, cv::Point b, cv::Scalar color, int width=1) {
        cv::line(image,a,b,color,width,cv::LINE_AA);
    };
    label(26,46,"XYZ MPC",1.0,white,2);
    label(290,44,"EKF  +0.05 to +1.00 s",0.65,muted);
    label(26,84,"Gold: EKF    Cyan: platform / MPC plan",0.6,white);
    if (history_.empty()) {
        label(100,440,"Waiting for EKF XYZ",0.9,muted);
        return image;
    }
    std::vector<cv::Vec3d> points;
    for (const auto& s : history_) { points.push_back(s.reference.position); points.push_back(s.platform.position); }
    points.push_back(previous_.position);
    for (const auto& s : forecast_) points.push_back(s.position);
    for (const auto& s : plan_.predicted) points.push_back(s.position);
    const detail::XYZPlot plot(image,{45,112,510,405},points);
    for (std::size_t i = 1; i < history_.size(); ++i) {
        line(plot(history_[i-1].reference.position),plot(history_[i].reference.position),past,2);
        line(plot(history_[i-1].platform.position),plot(history_[i].platform.position),cyan,3);
    }
    auto forecast_line = [&](cv::Vec3d start, const auto& states, cv::Scalar color) {
        for (const auto& s : states) {
            line(plot(start),plot(s.position),color);
            cv::circle(image,plot(s.position),2,color,-1,cv::LINE_AA);
            start = s.position;
        }
        if (!states.empty()) cv::drawMarker(image,plot(start),color,cv::MARKER_DIAMOND,14,2,cv::LINE_AA);
    };
    line(plot(history_.back().reference.position),plot(previous_.position),past,2);
    forecast_line(previous_.position,forecast_,gold);
    // plan 的起点是最后一个控制步之前的平台状态。
    if (!plan_.predicted.empty()) {
        const auto& first = plan_.predicted.front();
        const auto v0 = first.velocity-plan_.acceleration*dt;
        forecast_line(first.position-(v0+first.velocity)*(0.5*dt),plan_.predicted,cyan);
    }
    cv::circle(image,plot(previous_.position),10,gold,2,cv::LINE_AA);
    cv::circle(image,plot(state_.position),6,cyan,-1,cv::LINE_AA);
    const double error = cv::norm(state_.position-previous_.position);
    label(26,551,cv::format("XYZ:  %.3f   %.3f   %.3f m",previous_.position[0],previous_.position[1],previous_.position[2]),0.65,white);
    label(26,589,"3D position error",0.65,muted);
    label(315,590,cv::format("%.4f m",error),0.9,cyan,2);
    double peak = std::max(0.01,error), lo_z = previous_.position[2], hi_z = lo_z;
    for (const auto& s : history_) {
        peak = std::max(peak,s.error);
        lo_z = std::min({lo_z,s.reference.position[2],s.platform.position[2]});
        hi_z = std::max({hi_z,s.reference.position[2],s.platform.position[2]});
    }
    const double z_span = std::max(0.1,hi_z-lo_z);
    lo_z -= 0.05*z_span;
    const auto x = [&](std::size_t i) { return 565-cvRound((history_.size()-1-i)*dt*500/10); };
    line({65,614},{565,614},grid);
    line({65,694},{565,694},grid);
    line({65,756},{565,756},grid);
    line({65,826},{565,826},grid);
    label(26,737,"Z (m): EKF / platform",0.55,muted);
    label(2,627,cv::format("%.2g",peak),0.4,muted);
    label(2,773,cv::format("%.2g",hi_z),0.4,muted);
    for (std::size_t i = 1; i < history_.size(); ++i) {
        const auto& a = history_[i-1];
        const auto& b = history_[i];
        line({x(i-1),694-cvRound(80*a.error/peak)},{x(i),694-cvRound(80*b.error/peak)},cyan,2);
        for (int k = 0; k < 2; ++k) {
            const double za = k ? a.platform.position[2] : a.reference.position[2];
            const double zb = k ? b.platform.position[2] : b.reference.position[2];
            line({x(i-1),826-cvRound(70*(za-lo_z)/(1.1*z_span))},
                 {x(i),826-cvRound(70*(zb-lo_z)/(1.1*z_span))},k ? cyan : gold,2);
        }
    }
    label(65,850,"-10 s",0.5,muted);
    label(530,850,"now",0.5,muted);
    label(26,883,"20 Hz",0.55,muted);
    label(153,883,history_.size()==1 ? "Ready" : plan_.converged ? "Converged" : "Iteration limit",0.55,cyan);
    label(420,883,cv::format("%d iter",plan_.iterations),0.55,muted);
    return image;
}

}  // namespace ekf
