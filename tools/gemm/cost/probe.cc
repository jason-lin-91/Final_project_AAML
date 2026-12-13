// Opt-in CPU-only firmware. Link instead of main.cc and software_cfu.cc.
// No model, device commands, or mock GEMM execution. See README.md.
#if !GEMM_COST_PROBE || !GEMM_MOCK || !defined(CFU_SOFTWARE_DEFINED)
#error "Use the isolated GEMM cost probe configuration"
#endif
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "cfu.h"
#include "gemm_mock.h"
#include "perf.h"
#include "platform_config.h"

namespace {
constexpr unsigned kRounds = 9;
constexpr int kRows = 64, kDepth = 2048, kHidden = 512, kKeep = 512;
alignas(32) int8_t a[kRows*kDepth], weights[kHidden*kDepth];
alignas(32) int8_t packed_a[kRows*kKeep], packed_b[kHidden*kKeep];
alignas(32) int8_t rows[125*kHidden], output[64*64];
alignas(32) int32_t dots[64*64], bias[64];
uint8_t live[kDepth], indices[125], first[125];
uint16_t kept[kDepth];
unsigned calls;
gm::Job tile, quant_tile;

inline void barrier() { __asm__ volatile("" ::: "memory"); }
using Work = unsigned (*)();

__attribute__((noinline)) unsigned empty() { barrier(); return 1; }

unsigned quantize() {
  // Four FC-like rows per BMM-like row. Charge one unit per int8 result.
  for (int r = 0; r < 64; ++r)
    for (int c = 0; c < 64; ++c)
      if (!gm::requantize(dots[r*64+c], r%5 ? bias[c] : 0, tile,
                          output+r*64+c)) return 0;
  __asm__ volatile("" : : "m"(output));
  return 64*64;
}

unsigned compact() {
  // Same scan + indexed gathers and pack_bytes accounting as compact().
  memset(live, 0, sizeof(live));
  for (int r = 0; r < kRows; ++r)
    for (int h = 0; h < kDepth; ++h) live[h] |= a[r*kDepth+h] != -128;
  int depth = 0;
  for (int h = 0; h < kDepth; ++h)
    if (live[h]) kept[depth++] = h;
  if (depth != kKeep) return 0;
  for (int r = 0; r < kRows; ++r)
    for (int h = 0; h < depth; ++h)
      packed_a[r*depth+h] = a[r*kDepth+kept[h]];
  for (int t = 0; t < kHidden; ++t)
    for (int h = 0; h < depth; ++h)
      packed_b[t*depth+h] = weights[t*kDepth+kept[h]];
  __asm__ volatile("" : : "m"(packed_a), "m"(packed_b));
  return kRows*kDepth + 2*(kRows+kHidden)*depth;
}

unsigned hash_rows() {
  // RowMap::collect charges 2*k on every memcmp, including early exits.
  uint8_t buckets[256] = {};
  unsigned bytes = 0, count = 0;
  for (int r = 0; r < 125; ++r) {
    const int8_t* row = rows+r*kHidden;
    uint32_t h = 0;
    for (int pos = 0; pos < kHidden; pos += 8)
      h = h*33u + static_cast<uint8_t>(row[pos]);
    bytes += kHidden/8;
    uint8_t slot = static_cast<uint8_t>(h ^ (h>>16));
    while (buckets[slot]) {
      const int id = buckets[slot]-1;
      bytes += 2*kHidden;
      if (!memcmp(row, rows+first[id]*kHidden, kHidden)) break;
      ++slot;
    }
    if (buckets[slot]) {
      indices[r] = buckets[slot]-1;
    } else {
      buckets[slot] = count+1;
      indices[r] = count;
      first[count++] = r;
    }
  }
  __asm__ volatile("" : : "m"(indices), "m"(first));
  return count == 32 ? bytes : 0;
}

unsigned copy_rows() {
  for (int r = 0; r < 64; ++r)
    memcpy(packed_a+r*512, rows+r*512, 512);
  __asm__ volatile("" : : "m"(packed_a));
  return 2*64*512;  // count both source and destination bytes
}

unsigned cmd_l2() {
  return gm::submit(tile) ? 1 : 0;
}

unsigned cmd_l3() {
  return gm::submit(quant_tile) ? 1 : 0;
}

unsigned cmd_load() { return gm::load(0, a, 64*64) ? 1 : 0; }

struct Case { const char* name; Work work; unsigned reps; bool command; };
const Case tests[] = {{"quant", quantize, 2, false}, {"pack", compact, 1, false},
                      {"probe", hash_rows, 4, false}, {"copy", copy_rows, 4, false},
                      {"l2", cmd_l2, 128, true}, {"l3", cmd_l3, 128, true},
                      {"load", cmd_load, 128, true}};
constexpr unsigned kCases = sizeof(tests)/sizeof(tests[0]);

// Barriers also keep writes to the synthetic buffers observable at -O3.
// No formatting, allocation, input generation or UART in this interval.
__attribute__((noinline)) uint64_t timed(Work work, unsigned reps, unsigned* units) {
  unsigned n = 0;
  barrier();
  const uint64_t start = perf_get_mcycle64();
  barrier();
  for (unsigned r = 0; r < reps; ++r) {
    n += work();
    barrier();
  }
  const uint64_t elapsed = perf_get_mcycle64()-start;
  barrier();
  *units = n;
  return elapsed;
}

void prepare() {
  gm::reset();
  for (int i = 0; i < kRows*kDepth; ++i) a[i] = i%4 ? -128 : i%251-125;
  for (int i = 0; i < kHidden*kDepth; ++i) weights[i] = i%255-127;
  for (int i = 0; i < 125*kHidden; ++i) rows[i] = (i%(32*kHidden))%251-125;
  for (int i = 0; i < 64*64; ++i) dots[i] = (i-2048)*127;
  for (int i = 0; i < 64; ++i) bias[i] = (i-32)*17;
  tile.level = 2;
  tile.m = tile.n = tile.k = tile.sa = tile.sb = tile.sy = 64;
  tile.a = a;
  tile.b = weights;
  tile.y = dots;
  tile.multiplier = 1 << 30;
  tile.shift = -10;
  tile.zy = -4;
  tile.lo = -128;
  tile.hi = 127;
  quant_tile = tile;
  quant_tile.level = 3;
  quant_tile.y = output;
  quant_tile.bias = bias;
}
}  // namespace

// Stop at the software instruction boundary. In this separate firmware the
// normal software_cfu.cc is omitted. No matrix, memory device or wait loop.
__attribute__((noinline)) uint32_t software_cfu_raw(uint32_t f3, uint32_t f7,
                                                    CfuWord rs1, CfuWord rs2) {
  if (f3 != gm::kFunct3 || f7 != gm::kFunct7 ||
      rs1 != gm::kWireId || rs2 != sizeof(gm::Wire)) return 1;
  ++calls;
  return 0;
}

int main() {
#ifndef __riscv
  return 1;  // perf.h returns zero outside RISC-V. Never produce host samples.
#endif
  prepare();
  printf("\nGEMM_COST_BEGIN version=1 rounds=%u cases=%u hz=%u\n",
         kRounds, kCases, unsigned(PLATFORM_CLOCK_HZ));
  for (unsigned r = 0; r < kRounds; ++r) {
    for (unsigned i = 0; i < kCases; ++i) {
      const auto& t = tests[(i+r)%kCases];
      const unsigned warm = t.work();
      const unsigned before = calls;
      unsigned n = 0, dummy = 0;
      const uint64_t base = timed(empty, t.reps, &dummy);
      const uint64_t ticks = timed(t.work, t.reps, &n);
      if (!warm || n != warm*t.reps || dummy != t.reps || !base || ticks <= base ||
          gm::error() || gm::stats().commands || calls-before != (t.command ? t.reps : 0)) {
        printf("GEMM_COST_ERROR round=%u kind=%s\n", r, t.name);
        return 1;
      }
      printf("GEMM_COST round=%u kind=%s units=%u ticks=", r, t.name, n);
      perf_print_cycles(ticks);
      printf(" base=");
      perf_print_cycles(base);
      putchar('\n');
    }
  }
  printf("GEMM_COST_END records=%u\n", kRounds*kCases);
  return 0;
}
