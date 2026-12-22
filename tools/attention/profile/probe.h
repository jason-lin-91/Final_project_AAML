#pragma once
#include <stdint.h>

// One interval fits in unsigned mcyclelo; the host checks every full Invoke
// against the runner's 64-bit result. This also handles rollover within a span.
namespace bprofile {
static inline uint32_t ticks() {
  uint32_t t;
#if defined(__riscv)
  __asm__ volatile("csrr %0, mcycle" : "=r"(t) : : "memory");
#else
  extern uint32_t host_tick();
  t = host_tick();
#endif
  return t;
}

enum Part { kResidual, kVariance, kGain, kAffine, kReduceV, kPackV,
            kBmmRepack, kParts };
void add(Part part, uint32_t elapsed);
void job(uint32_t m, uint32_t n, uint32_t k, uint32_t ctrl, uint32_t setup,
         uint32_t start, uint32_t wait, uint32_t busy, uint32_t status);
}  // namespace bprofile
