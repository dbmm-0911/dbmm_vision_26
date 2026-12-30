#pragma once

#include "armor_class.hpp"

namespace ekf {

class RobotTracker;

struct PriorTrackerEntry {
    const RobotTracker* tracker = nullptr;
    ArmorClass armor_class = ArmorClass::Unknown;
};

}  // namespace ekf
