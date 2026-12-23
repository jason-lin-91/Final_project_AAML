// A sufficient condition for one uniform row on the pinned attention LUT.
#pragma once
#include <cstdint>

namespace attention {
namespace bound {
constexpr int kDim = 64;
constexpr int kMaxDot = kDim * 255 * 255;

// Positive requantization with right shift followed by the monotone LUT
// gives a single interval around zero. Find its largest symmetric subset.
template<class InClass>
int radius(InClass in_class) {
  int lo = 0, hi = kMaxDot;
  while (lo < hi) {
    const int mid = lo + (hi - lo + 1) / 2;
    if (in_class(mid) && in_class(-mid)) lo = mid;
    else hi = mid - 1;
  }
  return lo;
}

inline uint32_t squared(const int8_t* x, int zero) {
  uint32_t sum = 0;
  for (int j = 0; j < kDim; ++j) {
    const int d = int(x[j]) - zero;
    sum += d * d;
  }
  return sum;
}

// No square root. Both products fit in 44 bits. A miss runs the real GEMM.
inline bool uniform(uint32_t query, uint32_t max_key, uint32_t limit) {
  return uint64_t(query) * max_key <= uint64_t(limit) * limit;
}
}  // namespace bound
}  // namespace attention
