#include "app_config.hpp"
#include <opencv2/calib3d.hpp>
#include <iostream>
#include <limits>
#include <stdexcept>

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    const auto config = ekf::load_config(argv[1]);
    const auto& calibration = config.pnp;
    const double x = config.camera_input.width - 1, y = config.camera_input.height - 1;
    const std::vector<cv::Point2d> pixels{
        {0,0}, {x,0}, {x,y}, {0,y}, {x/2,y/2}, {0,y/2}, {x,y/2}, {x/2,0}, {x/2,y}};
    std::vector<cv::Point2d> rays;
    cv::undistortPoints(pixels, rays, calibration.camera_matrix, calibration.distortion);
    std::vector<cv::Point3d> points;
    for (auto ray : rays) points.emplace_back(ray.x, ray.y, 1);
    std::vector<cv::Point2d> projected;
    calibration.project(points, projected);
    auto pinhole = calibration;
    pinhole.distortion = {};
    double max_shift = 0, max_error = 0;
    for (std::size_t i = 0; i < points.size(); ++i) {
        const cv::Vec3d point(points[i]);
        const auto p = calibration.project_optical(point);
        if (!p || !(cv::norm(*p - projected.at(i)) < 1e-8))
            throw std::runtime_error("Single and batch projections differ");
        max_error = std::max(max_error, cv::norm(*p - pixels[i]));
        max_shift = std::max(max_shift, cv::norm(*p - pinhole.project_optical(point).value()));
    }
    if (max_error > 1e-3 || calibration.project_optical({0,0,-1}) ||
        calibration.project_optical({0,0,0}) ||
        calibration.project_optical({std::numeric_limits<double>::infinity(),0,1}))
        throw std::runtime_error("Projection round trip or depth validation failed");
    std::cout << "Max round trip error: " << max_error << " px, max distortion shift: "
              << max_shift << " px\n";
}
