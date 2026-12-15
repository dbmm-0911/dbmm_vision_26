#pragma once

#include "motion_mpc.hpp"

namespace ekf {

using XYState = MotionState<2>;
using XYMpcConfig = MotionMpcConfig;
using XYPlan = MotionPlan<2>;
using XYMpc = MotionMpc<2>;
extern template class MotionMpc<2>;

}  // namespace ekf
