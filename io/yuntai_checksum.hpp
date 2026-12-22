#pragma once

#include <cstdint>
#include <span>

namespace io {

inline constexpr std::uint8_t yuntai_head = 0xAA;

constexpr std::uint8_t yuntai_checksum(std::span<const std::uint8_t> data) {
    std::uint8_t sum = yuntai_head;
    for (auto byte : data) sum = static_cast<std::uint8_t>(sum + byte);
    return sum;
}

}  // namespace io
