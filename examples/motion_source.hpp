#pragma once
#include "xyz_mpc.hpp"
#include <Eigen/Core>
#include <array>
#include <cmath>

namespace ekf::demo {
using ekf::XYZState;
using Point = cv::Vec3d;
constexpr int steps = 20;
constexpr double dt = 1.0 / steps;
constexpr double memory = 0.95;
constexpr double force_sigma = 0.25;
constexpr double sensor_sigma = 0.08;  // 每轴位置观测标准差，米
constexpr double drag = 0.18;

struct Motion {
    XYZState body;
    Point force{};

    // 有阻尼的随机振子。预测时未来随机扰动取条件期望零。
    void advance(Point noise) {
        force = memory*force + noise;
        auto a = force - 0.65*body.velocity - 0.52*body.position;
        for (int i=0; i<3; ++i)
            a[i] -= drag*body.velocity[i]*std::abs(body.velocity[i]);
        body.position += dt*body.velocity + (0.5*dt*dt)*a;
        body.velocity += dt*a;
    }
};

// 三轴的动力学和噪声相互独立。每轴估计位置、速度、外力。
struct MotionEKF {
    using Matrix = Eigen::Matrix3d;
    Motion mean{};
    std::array<Matrix,3> covariance{};
    bool ready = false;

    void observe(Point measurement) {
        constexpr double variance = sensor_sigma*sensor_sigma;
        if (!ready) {
            mean.body.position = measurement;
            covariance.fill(Eigen::Vector3d(variance,1,1).asDiagonal().toDenseMatrix());
            ready = true;
            return;
        }
        const Point velocity = mean.body.velocity;
        mean.advance({});
        constexpr double h = 0.5*dt*dt;
        const Eigen::Vector3d g(h,dt,1);
        const Matrix process = (g*g.transpose())*(force_sigma*force_sigma);
        const Eigen::Vector3d sensor(1,0,0);
        for (int i=0; i<3; ++i) {
            // 对非线性阻力 -drag*v*|v| 在上一后验处线性化。
            const double d = -0.65 - 2*drag*std::abs(velocity[i]);
            Matrix f;
            f << 1-0.52*h, dt+h*d, h*memory,
                 -0.52*dt, 1+dt*d, dt*memory,
                 0, 0, memory;
            const Matrix prior = f*covariance[i]*f.transpose()+process;
            const Eigen::Vector3d gain = (prior*sensor)/(prior(0,0)+variance);
            const Eigen::Vector3d correction = gain*(measurement[i]-mean.body.position[i]);
            mean.body.position[i] += correction[0];
            mean.body.velocity[i] += correction[1];
            mean.force[i] += correction[2];
            const Matrix residual = Matrix::Identity()-gain*sensor.transpose();
            covariance[i] = residual*prior*residual.transpose() + (gain*gain.transpose())*variance;
        }
    }
};

}  // namespace ekf::demo
