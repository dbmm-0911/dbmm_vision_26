#pragma once

#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <span>

namespace ekf::detail {

// 等比例轴测投影。XYZ 使用相同的米/像素比例，不压缩竖直方向。
class XYZPlot {
public:
    XYZPlot(cv::Mat& image, cv::Rect area, std::span<const cv::Vec3d> points) {
        cv::Vec3d lo{}, hi{};
        if (!points.empty()) lo = hi = points.front();
        for (const auto& p : points)
            for (int j = 0; j < 3; ++j) {
                lo[j] = std::min(lo[j], p[j]);
                hi[j] = std::max(hi[j], p[j]);
            }
        const double extent = std::max({0.5, hi[0]-lo[0], hi[1]-lo[1], hi[2]-lo[2]}) * 1.15;
        center_ = (lo+hi)*0.5;
        scale_ = std::min(area.width/(1.7321*extent), area.height/(2*extent));
        origin_ = {area.x+area.width*0.5, area.y+area.height*0.5};
        const auto base = center_ - cv::Vec3d::all(extent*0.5);
        for (int i = 0; i <= 4; ++i) {
            const double d = extent*i/4;
            cv::line(image, (*this)(base+cv::Vec3d(d,0,0)), (*this)(base+cv::Vec3d(d,extent,0)), {67,52,42}, 1, cv::LINE_AA);
            cv::line(image, (*this)(base+cv::Vec3d(0,d,0)), (*this)(base+cv::Vec3d(extent,d,0)), {67,52,42}, 1, cv::LINE_AA);
        }
        const cv::Scalar colors[] = {{100,130,230}, {130,210,100}, {235,155,100}};
        const char* labels[] = {"X", "Y", "Z"};
        for (int axis = 0; axis < 3; ++axis) {
            auto end = base;
            end[axis] += extent;
            cv::arrowedLine(image, (*this)(base), (*this)(end), colors[axis], 2, cv::LINE_AA, 0, 0.04);
            cv::putText(image, labels[axis], (*this)(end)+cv::Point(5,-4), cv::FONT_HERSHEY_SIMPLEX, 0.5, colors[axis], 1, cv::LINE_AA);
        }
    }

    cv::Point operator()(cv::Vec3d p) const {
        const auto d = p-center_;
        return {cvRound(origin_.x + scale_*0.8660254*(d[0]-d[1])),
                cvRound(origin_.y + scale_*(0.5*(d[0]+d[1])-d[2]))};
    }

private:
    cv::Vec3d center_;
    cv::Point2d origin_;
    double scale_;
};

}  // namespace ekf::detail
