#pragma once
#include <opencv2/core.hpp>
#include <cstdint>
#include <optional>
#include <string>
namespace ekf {
cv::Matx33d impact_error_projection(cv::Vec3d normal,cv::Vec3d relative_velocity);
struct FireConfig {
    bool enabled=false;
    bool fixed_spin_reference=false;
    double half_width=.0675,half_height=.0275,edge_margin=.005;
    double sigma=2,measurement_floor=.004;
    double max_frame_age=.08,max_observation_age=.08;
    double settle_seconds=.2,interval_seconds=.2,application_delay_seconds=.006;
    double max_angle_error=.0087,max_rate=1.,min_view_cosine=.5,max_reference_step=.15;
};
struct FireInput {
    std::uint64_t now_ns=0;
    bool simulator_authorized=false,mechanics=false,observation_eligible=false,reachable=false,converged=false,ballistic=false,reference_transition=false;
    bool spin_hold=false,slot_observed=false;
    bool direct_spin=false;
    double observed_span=0;
    double hold_error=0, distance=0;
    int slot=-1;
    double frame_age=0,observation_age=0,angle_error=0,rate=0,view_cosine=0;
    cv::Vec2d miss{},stddev{};
};
struct FireDecision {bool fire=false;std::string reason="disabled";cv::Vec2d miss{},stddev{};};
class FireControl {
public:
    explicit FireControl(FireConfig config={});
    void reset();
    FireDecision evaluate(const FireInput& input);
    void sent(std::uint64_t timestamp_ns);
private:
    FireConfig config_;
    int slot_=-1;
    std::uint64_t last_hold_ns_=0;
    std::optional<std::uint64_t> stable_since_,last_fire_;
};
}
