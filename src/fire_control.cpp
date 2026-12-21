#include "fire_control.hpp"
#include <cmath>
#include <stdexcept>
namespace ekf {
cv::Matx33d impact_error_projection(cv::Vec3d normal,cv::Vec3d velocity){
 const double denominator=normal.dot(velocity);if(!std::isfinite(denominator)||std::abs(denominator)<1e-3)throw std::invalid_argument("Grazing impact covariance");
 return cv::Matx33d::eye()-cv::Matx33d(velocity[0]*normal[0],velocity[0]*normal[1],velocity[0]*normal[2],velocity[1]*normal[0],velocity[1]*normal[1],velocity[1]*normal[2],velocity[2]*normal[0],velocity[2]*normal[1],velocity[2]*normal[2])*(1/denominator);
}
FireControl::FireControl(FireConfig c):config_(c){
 for(double v:{c.half_width,c.half_height,c.edge_margin,c.sigma,c.measurement_floor,c.max_frame_age,c.max_observation_age,c.settle_seconds,c.interval_seconds,c.application_delay_seconds,c.max_angle_error,c.max_rate,c.min_view_cosine,c.max_reference_step})if(!std::isfinite(v)||v<=0)throw std::invalid_argument("Invalid fire configuration");
 if(c.edge_margin>=c.half_height||c.edge_margin>=c.half_width||c.min_view_cosine>=1)throw std::invalid_argument("Invalid fire envelope");
}
void FireControl::reset(){slot_=-1;stable_since_.reset();/* Preserve cooldown across target/clock invalidation. */}
void FireControl::sent(std::uint64_t ns){last_fire_=ns;}
FireDecision FireControl::evaluate(const FireInput& in){
 FireDecision out;out.miss=in.miss;out.stddev=in.stddev;
 const auto reject=[&](const char* why){stable_since_.reset();slot_=-1;out.reason=why;return out;};
 if(!config_.enabled)return reject("disabled");
 if(!in.simulator_authorized)return reject("simulator_not_authorized");
 if(!in.mechanics)return reject("missing_mechanics");
 if(!in.observation_eligible)return reject("unqualified_visual_observation");
 if(!in.reachable)return reject("mechanically_unreachable");
 if(!in.converged||!in.ballistic||in.slot<0)return reject("invalid_solution");
 if(in.reference_transition)return reject("reference_transition");
 for(double v:{in.frame_age,in.observation_age,in.angle_error,in.rate,in.view_cosine,in.miss[0],in.miss[1],in.stddev[0],in.stddev[1]})if(!std::isfinite(v))return reject("non_finite");
 if(in.frame_age<0||in.frame_age>config_.max_frame_age||in.observation_age<0||in.observation_age>config_.max_observation_age)return reject("stale_observation");
 // A plate passing the fixed sight does not interrupt actuator stability.
 if(in.rate>config_.max_rate)return reject("not_aligned");
 if(in.spin_hold){
  if(!std::isfinite(in.hold_error)||in.hold_error>config_.max_angle_error)return reject("not_aligned");
  constexpr int ring=-2;
  if(slot_!=ring||!stable_since_||in.now_ns<=last_hold_ns_||
     (in.now_ns-last_hold_ns_)*1e-9>config_.max_frame_age){
   slot_=ring;
   stable_since_=in.now_ns;
  }
  last_hold_ns_=in.now_ns;
  if(!in.slot_observed){out.reason="unobserved_plate";return out;}
  // Hold error already constrains the actuator. Bound the plate centre
  // offset by its apparent size, then check both projected axes below.
  if(!std::isfinite(in.distance)||in.distance<=0)return reject("invalid_distance");
  const double aperture=std::atan2(config_.half_width-config_.edge_margin,in.distance);
  if(in.angle_error>aperture){out.reason="waiting_for_plate";return out;}
 }else if(in.direct_spin){
  if(!in.slot_observed)return reject("unobserved_plate");
  if(!std::isfinite(in.distance)||in.distance<=0)return reject("invalid_distance");
  if(in.angle_error>std::atan2(config_.half_width-config_.edge_margin,in.distance))
   return reject("not_aligned");
 }else if(in.angle_error>config_.max_angle_error)return reject("not_aligned");
 if(in.view_cosine<config_.min_view_cosine)return reject("grazing_plate");
 for(int axis=0;axis<2;++axis){if(in.stddev[axis]<0)return reject("invalid_uncertainty");
  const double half=axis?config_.half_height:config_.half_width;
  const double uncertainty=config_.sigma*std::hypot(in.stddev[axis],config_.measurement_floor);
  if(std::abs(in.miss[axis])+uncertainty+config_.edge_margin>=half){
   if(!in.spin_hold)return reject("outside_plate_envelope");
   out.reason="outside_plate_envelope";
   return out;
  }
 }
 // In direct spin mode the visual thread has multiple observations per
 // actuator tick. Require a confirmed same-slot track and a valid impact now.
 if(in.direct_spin){
  if(!std::isfinite(in.observed_span)||in.observed_span<config_.settle_seconds)
   return reject("settling");
 }else{
 if(!in.spin_hold&&(slot_!=in.slot||!stable_since_||in.now_ns<*stable_since_)){slot_=in.slot;stable_since_=in.now_ns;out.reason="settling";return out;}
 if((in.now_ns-*stable_since_)*1e-9<config_.settle_seconds){out.reason="settling";return out;}
 }
 if(last_fire_&&(in.now_ns<*last_fire_||(in.now_ns-*last_fire_)*1e-9<config_.interval_seconds)){out.reason="cooldown";return out;}
 out.fire=true;out.reason="ready";return out;
}
}
