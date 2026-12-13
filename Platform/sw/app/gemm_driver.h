#ifndef PLATFORM_SW_APP_GEMM_DRIVER_H_
#define PLATFORM_SW_APP_GEMM_DRIVER_H_

#include <stdint.h>

// Single-interpreter validation driver for the pinned BERT graph.
// Configure before AllocateTensors. No dispatch until explicitly enabled.
namespace gemm {
struct Quant {
  int za, zb, zy, multiplier, shift, lo, hi;
};

// Each feature is independently selectable. Keep the switches in application
// code, since the course Makefile gives app and TFLM different flags.
struct Config {
  int level, tile;
  bool fold, reuse, qkv, ffn, bmm, plan, weights, sparse;
  int sparse_rows;
  bool unique, constant, panel;
  bool resident, zero_clamp, center, skip_zero, resident_512, lanes;
};
Config build_config();
bool configure(Config config);
#ifdef GEMM_SUITE
bool configure(const char* name);
#endif
bool enabled();
bool direct_bmm();
void begin_sample(int sample);
void begin_op(int op);
bool end_sample(bool report = true);
// TFLM initializes all nodes before Prepare. One interpreter at a time.
void init_graph();
void enter_fc(int layer, int op);
void leave_fc(int layer);

int prepare_fc(int src, int dst, const int8_t* weights, const int32_t* bias,
                int n, int k, Quant quant);
void fc(int src, int dst, const int8_t* a, const int8_t* weights, int8_t* y,
        int rows, int cols, int depth, int layer);
void bmm(const int8_t* a, const int8_t* b, int8_t* y, int heads, int m, int n,
         int k, bool transposed_b, Quant quant);

// By default a partial plan requires a materialized, exact output for the
// omitted rows. No implicit mask inference or reliance on stale arena data.
// Plans refer to original row coordinates. When chaining is enabled the
// driver may query FFN2 at FFN1 time. A returned buffer must remain valid
// and disjoint from the destination until its own operator has consumed it.
// Returning false or requesting all rows keeps normal optimizations enabled.
struct Plan {
  int sample, op, head, first, count;
  const int8_t* preserved;
  int bytes;
  // Only for graph-proved dead rows. Supply no preservation buffer or bytes.
  // The caller must select the pinned graph and verify every live output.
  bool discard;
};
typedef bool (*Planner)(int sample, int op, int head, Plan* out);
void set_planner(Planner callback);
bool discard_dead_rows(int sample, int op, int head, Plan* out);
}  // namespace gemm
#endif
