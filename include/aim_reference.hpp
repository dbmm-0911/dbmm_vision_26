#pragma once
#include "robot_tracker.hpp"
#include "aim_config.hpp"
#include "gimbal_mpc.hpp"
#include <functional>

namespace ekf {
struct Intercept {
    GimbalState sight;
    cv::Vec3d target_position{};
    double flight_seconds=0, residual_m=0;
};
// Vacuum gravity model. Target callback takes time after actual muzzle release.
std::optional<Intercept> ballistic_intercept(const std::function<cv::Vec3d(double)>& target,
    cv::Vec3d muzzle,cv::Vec3d inherited_velocity,const AimConfig& config,double yaw_near);
struct AimSample {
    GimbalState reference;
    std::uint64_t launch_ns=0,hit_ns=0;
    int slot=-1;
    double flight_seconds=0,residual_m=0;
    cv::Vec3d target_position{},muzzle_position{},inherited_velocity{};
    double projectile_speed=0,gravity=0;
};
struct AimPreview {
    static constexpr std::uint64_t step_ns = 50'000'000;
    static constexpr int intervals = 40;
    static constexpr double duration = intervals * step_ns * 1e-9;
    GimbalState feedback{};
    std::optional<GimbalPlan> fit;
    void fit_mpc(const GimbalMpc& solver, const GimbalState& current);
    const GimbalState& fitted(int i) const { return i ? fit->predicted.at(i-1) : feedback; }
    bool stationary_spin = false;
    double center_displacement_m = 0;
    std::array<std::optional<AimSample>, intervals+1> points{};
    bool camera_origin = false;
    double solve_ms = 0;
};

class AimReferenceGenerator {
public:
    explicit AimReferenceGenerator(AimConfig config={});
    // Frame-aligned, inclusive grid. Missing solutions leave holes at their own times.
    AimPreview preview(const RobotTracker& target, std::uint64_t frame_ns,
                       const XYZState& muzzle, double yaw_near);
    // Feed only accepted EKF updates. Never infer stationarity from missed frames.
    bool stationary_spin(const RobotTracker& target, std::uint64_t frame_ns) const;
    void observe_center(const RobotTracker& target, std::uint64_t frame_ns);
    void reset(){slot_=-1; anchor_ns_=last_ns_=0; settled_=false;}
    // Follow-only callers can request the contiguous solved prefix. Empty means no
    // usable first step. Other callers still require a complete ballistic solution.
    std::vector<AimSample> generate(const RobotTracker& target,std::uint64_t state_ns,
        std::uint64_t now_ns,int horizon,double dt,const XYZState& muzzle,double yaw_near,
        bool allow_prefix=false, bool direct_spin=false);
private:
    std::optional<AimSample> select(const RobotTracker& target, std::uint64_t launch,
        double age, const XYZState& muzzle, double near, int previous, bool direct_spin=false) const;
    AimConfig config_;
    int slot_=-1;
    cv::Vec3d anchor_{};
    std::uint64_t anchor_ns_=0, last_ns_=0;
    bool settled_=false;
};
} // namespace ekf
