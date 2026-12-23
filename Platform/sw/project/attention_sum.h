#pragma once
#include <cstdint>

namespace attention {
namespace row_sum {
// Each half accumulates 256 biased bytes, at most 65280. The low half
// cannot carry into the high half. Undo the bias once at the row boundary.
struct Packed {
  uint32_t lanes = 0;
  void add(uint32_t word) {
    const uint32_t u = word ^ 0x80808080u;
    lanes += (u & 0x00ff00ffu) + ((u >> 8) & 0x00ff00ffu);
  }
  int finish512() const { return int(lanes & 65535u) + int(lanes >> 16) - 512*128; }
};
inline bool aligned(const void* a, const void* b) {
  return ((reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(b)) & 3u) == 0;
}
}  // namespace row_sum
}  // namespace attention
