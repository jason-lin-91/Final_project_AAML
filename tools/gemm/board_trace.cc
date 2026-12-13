// Linked only into the disposable diagnostic firmware trees.
#include "board_trace.h"
#include <stdio.h>
#include <string.h>
#include "perf.h"
#include "tensorflow/lite/micro/memory_helpers.h"
#if GEMM_MOCK
#include "gemm_driver.h"
#include "gemm_plan.h"
#endif

#if !defined(CFU_SOFTWARE_DEFINED) || TENSOR_ARENA_SIZE != 8000000
#error "Diagnostic image requires the pinned arena and USE_SOFTWARE_CFU=1"
#endif

namespace board_trace {
namespace {
constexpr int kOps = 358;
struct Record {
  uint64_t cycles;
  int tensor, type;
  unsigned size, hash;
};
Record ops[kOps];
int sample, next_op;
#if TRACE_SAMPLE >= 0
// Largest output in the pinned model is 125 x 2048 int8.
uint8_t dump[256000];
#endif
}  // namespace

bool configure() {
#ifdef __riscv
  const char* target = "riscv";
#else
  const char* target = "host";
#endif
  printf("GEMM_BOARD %s %s %s %s dump=%d,%d\n", TRACE_ID, TRACE_ROLE,
         target, TRACE_CONFIG, TRACE_SAMPLE, TRACE_OP);
  puts("TRACE_SOURCE " TRACE_SOURCE);
  puts("TRACE_SWITCHES " TRACE_SWITCHES);
  puts("DIAGNOSTIC ONLY: Invoke includes output hashing and is not a performance baseline.");
  return true;
}

void begin_sample(int index) {
  sample = index;
  next_op = 0;
#if GEMM_MOCK
  if (!gemm::enabled()) gemm::begin_sample(index);
#if GEMM_DISCARD
  gemm::set_planner(gemm::discard_dead_rows);
#endif
#endif
}

bool capture(int op, const TfLiteNode* node, TfLiteContext* ctx, uint64_t cycles) {
  if (op != next_op || op >= kOps || !node->outputs || node->outputs->size != 1)
    return false;
  const int id = node->outputs->data[0];
  const TfLiteEvalTensor* y = ctx->GetEvalTensor(ctx, id);
  size_t bytes = 0;
  if (!y || !y->data.raw ||
      tflite::TfLiteEvalTensorByteLength(y, &bytes) != kTfLiteOk || bytes == 0)
    return false;
  uint32_t hash = 2166136261u;
  size_t live = bytes;
#if GEMM_DISCARD
  const int prefix = gemm::live::prefix(op, int(bytes));
  if (prefix < 0 || size_t(prefix) > bytes) return false;
  live = prefix;
#endif
  for (size_t i = 0; i < live; ++i)
    hash = (hash ^ static_cast<uint8_t>(y->data.raw[i])) * 16777619u;
  ops[op] = {cycles, id, int(y->type), unsigned(bytes), hash};
#if TRACE_SAMPLE >= 0
  if (sample == TRACE_SAMPLE && op == TRACE_OP) {
    if (bytes > sizeof(dump)) return false;
    memcpy(dump, y->data.raw, bytes);
  }
#endif
  ++next_op;
  return true;
}

bool end_sample() {
  if (next_op != kOps) return false;
#if GEMM_MOCK
  if (!gemm::end_sample()) return false;
#endif
  // UART output is deferred until the runner has stopped its Invoke counter.
  for (int i = 0; i < kOps; ++i) {
    const Record& r = ops[i];
    printf("GEMM_OP %d,%d,%d,%d,%u,%08x,", sample, i, r.tensor, r.type, r.size, r.hash);
    perf_print_cycles(r.cycles);
    putchar('\n');
  }
#if TRACE_SAMPLE >= 0
  if (sample == TRACE_SAMPLE) {
    const unsigned n = ops[TRACE_OP].size;
    const char* hex = "0123456789abcdef";
    for (unsigned i = 0; i < n; i += 32) {
      printf("GEMM_DATA %u ", i);
      for (unsigned j = i; j < n && j < i + 32; ++j) {
        putchar(hex[dump[j] >> 4]);
        putchar(hex[dump[j] & 15]);
      }
      putchar('\n');
    }
  }
#endif
  return true;
}
}  // namespace board_trace
