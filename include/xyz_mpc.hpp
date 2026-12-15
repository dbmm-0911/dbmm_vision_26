#pragma once

#include "motion_mpc.hpp"

namespace ekf {

using XYZState = MotionState<3>;
using XYZMpcConfig = MotionMpcConfig;
using XYZPlan = MotionPlan<3>;
using XYZMpc = MotionMpc<3>;
extern template class MotionMpc<3>;

}  // namespace ekf
