#pragma once

#include <algorithm>
#include <cctype>
#include <string>
#include <string_view>

namespace ekf {

/// 装甲板类别枚举，用于区分四板车、前哨站及负样本过滤。
enum class ArmorClass {
    Unknown = 0,
    Hero,       // 1 号英雄
    Engineer,   // 2 号工程
    Infantry3,  // 3 号步兵
    Infantry4,  // 4 号步兵
    Infantry5,  // 5 号步兵
    Outpost,    // 前哨站
    Guard,      // 哨兵
    Base,       // 基地
    Negative,   // 负样本（非装甲板）
};

inline const char* armor_class_name(ArmorClass cls) {
    switch (cls) {
        case ArmorClass::Unknown: return "unknown";
        case ArmorClass::Hero: return "1";
        case ArmorClass::Engineer: return "2";
        case ArmorClass::Infantry3: return "3";
        case ArmorClass::Infantry4: return "4";
        case ArmorClass::Infantry5: return "5";
        case ArmorClass::Outpost: return "outpost";
        case ArmorClass::Guard: return "guard";
        case ArmorClass::Base: return "base";
        case ArmorClass::Negative: return "negative";
    }
    return "unknown";
}

inline ArmorClass parse_armor_class(std::string_view raw) {
    std::string key(raw);
    std::transform(key.begin(), key.end(), key.begin(), [](unsigned char c) {
        return static_cast<char>(std::tolower(c));
    });
    if (key == "1" || key == "hero") return ArmorClass::Hero;
    if (key == "2" || key == "engineer") return ArmorClass::Engineer;
    if (key == "3" || key == "infantry3") return ArmorClass::Infantry3;
    if (key == "4" || key == "infantry4") return ArmorClass::Infantry4;
    if (key == "5" || key == "infantry5") return ArmorClass::Infantry5;
    if (key == "outpost" || key == "outpost_armor") return ArmorClass::Outpost;
    if (key == "guard" || key == "sentry" || key == "old_guard" || key == "new_guard") return ArmorClass::Guard;
    if (key == "base") return ArmorClass::Base;
    if (key == "negative" || key == "neg" || key == "none" || key == "0") return ArmorClass::Negative;
    return ArmorClass::Unknown;
}

inline bool is_valid_target_class(ArmorClass cls) {
    return cls != ArmorClass::Negative;
}

}  // namespace ekf
