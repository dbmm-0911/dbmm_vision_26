#pragma once

#include "motion_mpc.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <string>

namespace ekf {
namespace detail {
inline constexpr double kDiffScale = 4.0;  // 平衡速度和差分约束的收敛速率。

template<int Axes>
bool finite_state(const MotionState<Axes>& s) {
    for (int axis = 0; axis < Axes; ++axis)
        if (!std::isfinite(s.position[axis]) || !std::isfinite(s.velocity[axis])) return false;
    return true;
}

inline bool positive(double x) { return std::isfinite(x) && x > 0; }

// 在距离硬限位 distance 内制动。包含一步内反向时的轨迹极值检查。
inline double braking_velocity(double distance, double velocity, double acceleration, double dt) {
    if (!std::isfinite(distance)) return std::numeric_limits<double>::infinity();
    // 贴近制动边界时直接使用最大制动，避免极小距离的舍入误差放大成加速度越界。
    if (velocity > 0 && velocity*velocity/(2*acceleration) >= distance-1e-12)
        return velocity-acceleration*dt;
    const double remainder = distance-0.5*dt*velocity;
    if (remainder < 0 && velocity > 0)
        return velocity-dt*velocity*velocity/(2*distance);
    const double adt = acceleration*dt;
    const double remaining = std::max(0.0,remainder);
    // 预留 v²/(2a)+dt*|v|/2 的停车距离，最后一个控制步可把速度降为零而无需反向。
    const double safe = 2*acceleration*remaining/(adt+std::sqrt(adt*adt+2*acceleration*remaining));
    // 实测初值可能只满足连续制动距离，此时先用最大制动进入较保守的离散停车区。
    return std::max(velocity-adt,safe);
}

}  // namespace detail

template<int Axes>
MotionMpc<Axes>::MotionMpc(MotionMpcConfig config)
    : MotionMpc(config, MotionLimits<Axes>{cv::Vec<double, Axes>::all(config.max_speed),
                                        cv::Vec<double, Axes>::all(config.max_acceleration)}) {}

template<int Axes>
MotionMpc<Axes>::MotionMpc(MotionMpcConfig config, MotionLimits<Axes> limits)
    : config_(config), limits_(limits) {
    const auto& c = config_;
    const int n = c.horizon;
    if (n < 1 || n > 256 || !detail::positive(c.dt) || !detail::positive(c.max_speed) ||
        !detail::positive(c.max_acceleration) || !detail::positive(c.position_weight) ||
        !detail::positive(c.velocity_weight) || !detail::positive(c.acceleration_weight) ||
        c.max_iterations < 1 || !detail::positive(c.tolerance)) {
        throw std::invalid_argument("Invalid motion MPC configuration");
    }
    for (int axis = 0; axis < Axes; ++axis) {
        if (!detail::positive(limits_.max_speed[axis]) || !detail::positive(limits_.max_acceleration[axis]) ||
            !(limits_.min_position[axis] < limits_.max_position[axis]))
            throw std::invalid_argument("Invalid motion MPC axis limits");
        bounded_position_ |= std::isfinite(limits_.min_position[axis]) || std::isfinite(limits_.max_position[axis]);
    }

    // 以未来各步速度 V 为优化变量。梯形积分得到位置，差分得到速度增量。
    position_map_ = Eigen::MatrixXd::Zero(n, n);
    constraints_ = Eigen::MatrixXd::Zero((bounded_position_ ? 3 : 2)*n, n);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j)
            position_map_(i,j) = c.dt * (i == j ? 0.5 : 1.0);
        constraints_(i,i) = 1;
        constraints_(n+i,i) = 1;
        if (i > 0) constraints_(n+i,i-1) = -1;
    }
    auto diff = constraints_.middleRows(n,n);
    diff *= detail::kDiffScale;
    if (bounded_position_) constraints_.bottomRows(n) = position_map_;
    const double r = c.acceleration_weight / (c.dt*c.dt);
    // ADMM 的二次子问题在每个周期共用同一个正定矩阵。
    const double rho = c.velocity_weight + std::sqrt(r*c.velocity_weight);
    const Eigen::MatrixXd cost =
        c.position_weight * (position_map_.transpose() * position_map_) +
        c.velocity_weight * Eigen::MatrixXd::Identity(n, n) +
        r / (detail::kDiffScale*detail::kDiffScale) * (diff.transpose() * diff);
    const Eigen::MatrixXd system = cost + rho * (constraints_.transpose() * constraints_);
    if (!system.allFinite() || free_factor_.compute(cost).info() != Eigen::Success || factor_.compute(system).info() != Eigen::Success)
        throw std::invalid_argument("Ill-conditioned motion MPC configuration");
}

template<int Axes>
MotionPlan<Axes> MotionMpc<Axes>::solve(const MotionState<Axes>& current,
                                     std::span<const MotionState<Axes>> reference) const {
    const auto started = std::chrono::steady_clock::now();
    const auto& c = config_;
    const int n = c.horizon;
    if (reference.size() != static_cast<std::size_t>(n) || !detail::finite_state<Axes>(current) ||
        !std::all_of(reference.begin(), reference.end(), detail::finite_state<Axes>))
        throw std::invalid_argument("Invalid motion MPC state or reference");

    for (int axis = 0; axis < Axes; ++axis) {
        const double p = current.position[axis], v = current.velocity[axis];
        const double a = limits_.max_acceleration[axis];
        if (std::abs(v) > limits_.max_speed[axis] || p < limits_.min_position[axis] ||
            p > limits_.max_position[axis] ||
            (v > 0 && v*v/(2*a) > limits_.max_position[axis]-p+1e-12) ||
            (v < 0 && v*v/(2*a) > p-limits_.min_position[axis]+1e-12))
            throw std::invalid_argument("Motion MPC state cannot satisfy axis limits");
    }

    const int rows = static_cast<int>(constraints_.rows());
    const double r = c.acceleration_weight / (c.dt*c.dt);
    const double rho = c.velocity_weight + std::sqrt(r*c.velocity_weight);
    using AxisMatrix = Eigen::Matrix<double, Eigen::Dynamic, Axes>;
    AxisMatrix pos(n,Axes), vel(n,Axes);
    AxisMatrix z = AxisMatrix::Zero(rows,Axes);
    for (int i = 0; i < n; ++i) {
        for (int axis = 0; axis < Axes; ++axis) {
            const double v0 = current.velocity[axis];
            pos(i,axis) = reference[i].position[axis] -
                current.position[axis] - 0.5*c.dt*v0;
            vel(i,axis) = reference[i].velocity[axis];
            z(i,axis) = v0;
            if (i == 0) z(n,axis) = detail::kDiffScale*v0;
            if (bounded_position_) z(2*n+i,axis) = (i+0.5)*c.dt*v0;
        }
    }
    AxisMatrix rhs = c.position_weight * position_map_.transpose()*pos + c.velocity_weight*vel;
    for (int axis = 0; axis < Axes; ++axis)
        rhs(0,axis) += r*current.velocity[axis];

    AxisMatrix dual = AxisMatrix::Zero(rows,Axes), v, av, previous;
    MotionPlan<Axes> plan{};
    // The unconstrained minimizer is also the constrained optimum when feasible.
    v = free_factor_.solve(rhs);
    // Small active sets are common at a direction reversal. Project the free
    // solution onto active faces in the cost metric. Accept only a feasible
    // solution with nonnegative outward multipliers, otherwise fall back to ADMM.
    plan.converged = true;
    for (int axis=0; axis<Axes && plan.converged; ++axis) {
        const double base = current.position[axis]+0.5*c.dt*current.velocity[axis];
        const Eigen::VectorXd free = v.col(axis);
        const Eigen::VectorXd mapped = constraints_*free;
        Eigen::VectorXd lower(rows), upper(rows);
        lower.head(n).setConstant(-limits_.max_speed[axis]);
        upper.head(n).setConstant(limits_.max_speed[axis]);
        const double dv = detail::kDiffScale*limits_.max_acceleration[axis]*c.dt;
        lower.segment(n,n).setConstant(-dv);
        upper.segment(n,n).setConstant(dv);
        lower[n] += detail::kDiffScale*current.velocity[axis];
        upper[n] += detail::kDiffScale*current.velocity[axis];
        if (bounded_position_) {
            lower.tail(n).setConstant(limits_.min_position[axis]-base);
            upper.tail(n).setConstant(limits_.max_position[axis]-base);
        }
        Eigen::VectorXd values = mapped;
        constexpr int capacity = 24;
        int active[capacity], sign[capacity], count=0;
        Eigen::MatrixXd normals(n,capacity);
        Eigen::MatrixXd gram(capacity,capacity);
        Eigen::VectorXd residual(capacity);
        plan.converged = false;
        for (int step=0; step<=std::min(capacity,c.max_iterations-1); ++step) {
            Eigen::Index i,j;
            const double above=(values-upper).maxCoeff(&i);
            const double below=(lower-values).maxCoeff(&j);
            if (std::max(above,below)<=1e-10) {
                plan.converged=true;
                plan.iterations=std::max(plan.iterations,step);
                break;
            }
            if (step==capacity || step+1>=c.max_iterations) break;
            const int face=above>below ? i : j;
            active[count]=face;
            sign[count]=above>below ? 1 : -1;
            residual[count]=mapped[face]-(above>below ? upper[face] : lower[face]);
            normals.col(count)=free_factor_.solve(constraints_.row(face).transpose());
            for(int k=0;k<=count;++k)
                gram(count,k)=gram(k,count)=constraints_.row(active[k]).dot(normals.col(count));
            ++count;
            Eigen::LLT<Eigen::MatrixXd> llt(gram.topLeftCorner(count,count));
            if(llt.info()!=Eigen::Success) break;
            const Eigen::VectorXd lambda=llt.solve(residual.head(count));
            bool valid=lambda.allFinite();
            for(int k=0;k<count;++k) valid &= sign[k]*lambda[k]>=-1e-10;
            if(!valid) break;
            v.col(axis).noalias()=free-normals.leftCols(count)*lambda;
            values.noalias()=constraints_*v.col(axis);
        }
    }
    for (int k = 1; !plan.converged && k <= c.max_iterations; ++k) {
        v = factor_.solve(rhs + rho * constraints_.transpose()*(z-dual));
        av = constraints_*v;
        std::swap(previous,z);
        z = av + dual;
        // 第一项差分为 V[0] - v0，所以该行的边界以 v0 为中心。
        for (int i = 0; i < rows; ++i) {
            for (int axis = 0; axis < Axes; ++axis) {
                const double limit = i < n ? limits_.max_speed[axis] :
                    detail::kDiffScale*limits_.max_acceleration[axis]*c.dt;
                const double offset = i == n ? detail::kDiffScale*current.velocity[axis] : 0;
                double& value = z(i,axis);
                if (i < 2*n) value = std::clamp(value, offset-limit, offset+limit);
                else {
                    const double base = current.position[axis]+0.5*c.dt*current.velocity[axis];
                    value = std::clamp(value, limits_.min_position[axis]-base, limits_.max_position[axis]-base);
                }
            }
        }
        dual += av-z;
        plan.iterations = k;
        plan.primal_residual = (av-z).cwiseAbs().maxCoeff();
        plan.dual_residual = rho*(constraints_.transpose()*(z-previous)).cwiseAbs().maxCoeff();
        if (plan.primal_residual <= c.tolerance && plan.dual_residual <= c.tolerance) {
            plan.converged = true;
            break;
        }
    }
    if (!v.allFinite()) throw std::runtime_error("Non-finite motion MPC solution");

    // 消除求解残差，即使达到迭代上限也返回满足两类约束的轨迹。
    MotionState<Axes> s = current;
    plan.predicted.reserve(n);
    for (int i = 0; i < n; ++i) {
        const auto old = s.velocity;
        for (int axis = 0; axis < Axes; ++axis) {
            const double a = limits_.max_acceleration[axis], dv = a*c.dt;
            double lo = std::max(-limits_.max_speed[axis], old[axis]-dv);
            double hi = std::min(limits_.max_speed[axis], old[axis]+dv);
            if (bounded_position_) {
                lo = std::max(lo, -detail::braking_velocity(std::max(0.0,s.position[axis]-limits_.min_position[axis]), -old[axis], a, c.dt));
                hi = std::min(hi, detail::braking_velocity(std::max(0.0,limits_.max_position[axis]-s.position[axis]), old[axis], a, c.dt));
            }
            if (lo > hi+1e-9) throw std::runtime_error("Infeasible motion MPC trajectory: step="+
                std::to_string(i)+" axis="+std::to_string(axis)+" p="+std::to_string(s.position[axis])+
                " v="+std::to_string(old[axis])+" lo="+std::to_string(lo)+" hi="+std::to_string(hi));
            s.velocity[axis] = std::clamp(v(i,axis), lo, std::max(lo,hi));
        }
        s.position += (old+s.velocity)*(0.5*c.dt);
        if (i == 0) plan.acceleration = (s.velocity-old)/c.dt;
        plan.predicted.push_back(s);
    }
    plan.solve_ms = std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-started).count();
    return plan;
}

}  // namespace ekf
