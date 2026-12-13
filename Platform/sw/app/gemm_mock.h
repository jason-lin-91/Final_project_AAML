#ifndef PLATFORM_SW_APP_GEMM_MOCK_H_
#define PLATFORM_SW_APP_GEMM_MOCK_H_

#include <stddef.h>
#include <stdint.h>
#include "gemm_wire.h"

// Software-only, single-stream GEMM protocol. Strides are in elements of
// the corresponding tensor. Host pointers are native-width, not a wire ABI.
namespace gm {
constexpr int kMaxM = 64, kMaxN = 64, kMaxK = 2048, kChunk = 64;
constexpr int kQkvSlot = 0, kFfnSlot = 1;
constexpr size_t kQkvBytes = 64000, kFfnBytes = 16 * 2048;
constexpr int kMaxRanges = 16;

struct Job {
  int level, m, n, k, sa, sb, sy;
  int za, zb, zy, multiplier, shift, lo, hi;
  const int8_t *a, *b;
  const int32_t *bias;
  void *y;
  bool transposed_b;  // false: B[N,K], true: B[K,N]
  // Optional software backend policies. They do not change the matrix result.
  bool resident, zero_clamp, skip_zero, lanes;
};

// Command-local IDs for the host mock. They are not physical addresses.
// The descriptor and its payloads remain bound only for a synchronous call.
constexpr uint32_t kWireId = 0x10000000, kAId = 0x20000000, kBId = 0x30000000;
constexpr uint32_t kDstId = 0x40000000, kBiasId = 0x50000000;
struct Bindings {
  const int8_t *a, *b;
  const int32_t* bias;
  void* dst;
  size_t a_bytes, b_bytes, bias_bytes, dst_bytes;
};

bool encode(const Job& job, Wire* wire, Bindings* buffers);
bool encode_load(bool weights, int slot, const void* src, size_t bytes,
                 Wire* wire, Bindings* buffers);
bool submit_wire(const Wire& wire, const Bindings& buffers);

struct Stats {
  uint64_t commands, read_bytes, write_bytes, macs;
  uint64_t dot_commands, tile_commands, quant_commands, load_commands;
  uint64_t a_bytes, b_bytes, bias_bytes, scratch_read_bytes, scratch_write_bytes;
  uint64_t tap_bytes, k_chunks, publish_calls, acquire_calls;
  uint64_t resident_jobs, lane_jobs, clamped, skipped_macs;
};

// Errors are sticky until reset. begin() drops prior publication ranges,
// preserving resident tensors and counters. Unacquired writes fail begin().
// Request the host-only SIMD panel path. Returns true when available.
bool set_panel(bool enable);
void reset();
bool begin();
const char* error();
const Stats& stats();
bool publish(const void* ptr, size_t bytes);
bool acquire(const void* ptr, size_t bytes);
bool cpu_readable(const void* ptr, size_t bytes);

int8_t* scratch(int slot);  // opaque handle for address arithmetic only
bool invalidate(int slot);  // discard a slot before assembling a fresh Y
bool load(int slot, const void* src, size_t bytes);  // requires publish()
bool load_weights(int slot, const void* src, size_t bytes);  // B payload
bool tap(void* dst, const void* src, size_t bytes);  // requires CPU-owned dst

// CPU postprocessing for L1/L2 uses the same checked arithmetic as L3.
// On invalid parameters or overflow, leave out untouched and set error().
bool requantize(int32_t dot, int32_t bias, const Job& job, int8_t* out);

// L1: 1x1 raw D returned via rd, copied into CPU job.y. L2: raw int32 D
// written by mock. L3: int8 Y including optional bias and requantization.
bool submit(const Job& job);
uint32_t dispatch(uint32_t funct7, uintptr_t rs1, uintptr_t rs2);
}  // namespace gm
#endif
