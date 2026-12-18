// Mac only. Compile the layout TU against the original v1 command encoder,
// exercising its actual USE_NPU=1 branch. Other TFLM ops stay in software.
// We can match a 32-bit address against the three known allocations; we
// never dereference a truncated address. No timing/cache/RTL simulation.
#if defined(__riscv) || defined(NDEBUG)
#error "This diagnostic requires host assertions"
#endif
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include "tensorflow/lite/kernels/internal/common.h"
#undef USE_NPU
#define USE_NPU 1
#include "attention_layout.cc"

namespace {
struct Command {
  uint32_t m, n, k;
  int32_t za, zb, mul, shift, offset;
};
Command job;
int phase, calls, single;
// ATTENTION_ISA_FAULT=1:0x400 drops the first command's writes and
// reports an AXI error on STATUS. Commands are numbered from one.
int fault_command;
unsigned fault_status;
bool injected;
const uint32_t sequence[] = {
  NPU_OP_CAP, NPU_OP_SET_DIM, NPU_OP_SET_A, NPU_OP_SET_B, NPU_OP_SET_C,
  NPU_OP_SET_BIAS, NPU_OP_SET_OFFSET, NPU_OP_SET_QMUL, NPU_OP_SET_QOUT,
  NPU_OP_SET_CTRL, NPU_OP_START, NPU_OP_WAIT, NPU_OP_STATUS
};
uint32_t address(const int8_t* p) {
  assert(!(reinterpret_cast<uintptr_t>(p) & 31));
  return uint32_t(reinterpret_cast<uintptr_t>(p));
}
}  // namespace

uint32_t software_cfu_raw(uint32_t fn, uint32_t op, CfuWord a, CfuWord b) {
  assert(!injected && fn == 6 && op == sequence[phase++]);
  const int h = calls % 8;
  const int8_t* x = attention::Weights(h);
  const int8_t* y = attention::packed_v;
  int8_t* z = attention::Result(h);
  switch (op) {
    case NPU_OP_CAP:
      if (!calls) {
        if (const char* fault = std::getenv("ATTENTION_ISA_FAULT")) {
          char trailing;
          assert(std::sscanf(fault, "%d:%x%c", &fault_command,
                             &fault_status, &trailing) == 2);
          assert(fault_command > 0 && fault_status && !(fault_status & ~0x701u));
        }
      }
      return 65536;
    case NPU_OP_SET_DIM: {
      job.m = a & 0xffff;
      job.n = a >> 16;
      job.k = b;
      bool same = true;
      for (int i = 1; i < 125; ++i)
        same &= std::memcmp(x, x + i * 128, 125) == 0;
      assert(job.m == (same ? 1 : 125) && job.n == 64 && job.k == 125);
      single += same;
      break;
    }
    case NPU_OP_SET_A: assert(a == address(x) && b == 128); break;
    case NPU_OP_SET_B: assert(a == address(y) && b == 128); break;
    case NPU_OP_SET_C: assert(a == address(z) && b == 64); break;
    case NPU_OP_SET_BIAS: assert(!a && !b); break;
    case NPU_OP_SET_OFFSET: job.za = int32_t(a); job.zb = int32_t(b); break;
    case NPU_OP_SET_QMUL: job.mul = int32_t(a); job.shift = int32_t(b); break;
    case NPU_OP_SET_QOUT:
      job.offset = int32_t(a);
      assert(b == 0x007fff80);
      break;
    case NPU_OP_SET_CTRL: assert(a == 7 && !b); break;  // A,B,C synchronization
    case NPU_OP_START: {
      // Prepared parameters from the independent BMM2 probe. First eight
      // commands use layer 1, next eight layer 4, all zero-based.
      const bool first = calls % 16 < 8;
      assert(job.za == 128 && job.zb == (first ? -4 : 14));
      assert(job.mul == (first ? 1443500273 : 1328061720));
      assert(job.shift == (first ? -7 : -6) && job.offset == (first ? 23 : -3));
      assert(z + job.m * 64 <= x);
      break;
    }
    case NPU_OP_WAIT:
      assert(!a && !b);
      if (calls + 1 == fault_command) return 3511;
      for (uint32_t i = 0; i < job.m; ++i)
        for (uint32_t j = 0; j < job.n; ++j) {
          int acc = 0;
          for (uint32_t k = 0; k < job.k; ++k)
            acc += (x[i*128+k] + job.za) * (y[j*128+k] + job.zb);
          const int raw = tflite::MultiplyByQuantizedMultiplier(
              acc, job.mul, job.shift) + job.offset;
          z[i*64+j] = std::min(127, std::max(-128, raw));
        }
      return 3511;  // Nonzero cycles also on success, never a status word.
    case NPU_OP_STATUS:
      assert(!a && !b);
      ++calls;
      phase = 0;
      if (calls == fault_command) {
        injected = true;
        std::fprintf(stderr, "ISA_FAULT command=%d status=0x%x rows=%u\n",
                     calls, fault_status, job.m);
        return fault_status;
      }
      if (!(calls % 16))
        std::printf("ISA_PROBE cumulative=%d single=%d dense=%d\n",
                    calls, single, calls-single);
      break;
    default: std::abort();
  }
  return 0;
}
