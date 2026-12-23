#include "probe.h"
#include "tflm_ops.h"
#include <stdio.h>
#include <string.h>

namespace bprofile {
namespace {
constexpr unsigned kNodes = 358, kRuns = 5, kCount = kNodes * kRuns;
struct Event {
  unsigned id, m, n, k, ctrl, setup, start, wait, busy, status;
};
struct Row {
  uint32_t total;
  uint32_t part[kParts];
};
Row times[kCount];
Event jobs[1024];
struct State {
  unsigned count, errors, commands;
  bool inside;
} state;
using Fn = TfLiteStatus (*)(TfLiteContext*, TfLiteNode*);

template <tflite::BuiltinOperator code>
struct Timer {
  static Fn real;
  static TfLiteStatus timed(TfLiteContext* ctx, TfLiteNode* node) {
    if (state.inside || state.count >= kCount || !node->outputs || node->outputs->size != 1 ||
        node->outputs->data[0] != int(150 + state.count % kNodes)) {
      ++state.errors;
      return real(ctx, node);
    }
    state.inside = true;
    const uint32_t a = ticks();
    const TfLiteStatus status = real(ctx, node);
    const uint32_t elapsed = ticks() - a;
    state.inside = false;
    times[state.count++].total = elapsed;
    return status;
  }
  static void hook(ProjectOpResolver* resolver) {
    auto* r = const_cast<TfLiteRegistration*>(resolver->FindOp(code));
    if (!r || !r->invoke) { ++state.errors; return; }
    real = r->invoke;
    r->invoke = timed;
  }
};
template <tflite::BuiltinOperator code> Fn Timer<code>::real;
}  // namespace

void attach(ProjectOpResolver* resolver) {
  // The board startup zeros .bss but can leave .sbss untouched. Reset all
  // probe state explicitly before Prepare, including on repeat menu entries.
  state = State{};
  memset(times, 0, sizeof(times));
  memset(jobs, 0, sizeof(jobs));
#define TRACE_OP(name) Timer<tflite::BuiltinOperator_##name>::hook(resolver)
  TRACE_OP(ADD);
  TRACE_OP(BATCH_MATMUL);
  TRACE_OP(CAST);
  TRACE_OP(DEQUANTIZE);
  TRACE_OP(FULLY_CONNECTED);
  TRACE_OP(GATHER);
  TRACE_OP(MEAN);
  TRACE_OP(MUL);
  TRACE_OP(QUANTIZE);
  TRACE_OP(RESHAPE);
  TRACE_OP(RSQRT);
  TRACE_OP(SOFTMAX);
  TRACE_OP(SQUARED_DIFFERENCE);
  TRACE_OP(STRIDED_SLICE);
  TRACE_OP(SUB);
  TRACE_OP(TANH);
  TRACE_OP(TRANSPOSE);
  TRACE_OP(RELU);
#undef TRACE_OP
}

void add(Part part, uint32_t elapsed) {
  if (!state.inside || state.count >= kCount) { ++state.errors; return; }
  times[state.count].part[part] += elapsed;
}

void job(uint32_t m, uint32_t n, uint32_t k, uint32_t ctrl, uint32_t setup,
         uint32_t start, uint32_t wait, uint32_t busy, uint32_t status) {
  if (!state.inside || state.commands >= sizeof(jobs)/sizeof(jobs[0])) { ++state.errors; return; }
  jobs[state.commands++] = Event{state.count, unsigned(m), unsigned(n), unsigned(k),
      unsigned(ctrl), unsigned(setup), unsigned(start), unsigned(wait),
      unsigned(busy), unsigned(status)};
}

void dump() {
  const unsigned count = state.count, commands = state.commands;
  printf("\nPROFILE_BEGIN nodes=%u jobs=%u errors=%u\n", count, commands, state.errors);
  if (count != kCount || commands > sizeof(jobs)/sizeof(jobs[0]) || state.errors) {
    printf("PROFILE_INVALID\n");
    return;
  }
  for (unsigned i = 0; i < count; ++i) {
    printf("OP %u %u", i, unsigned(times[i].total));
    for (unsigned j = 0; j < kParts; ++j) printf(" %u", unsigned(times[i].part[j]));
    putchar('\n');
  }
  for (unsigned i = 0; i < commands; ++i) {
    const Event& e = jobs[i];
    printf("JOB %u %u %u %u %u %u %u %u %u %u\n", e.id, e.m, e.n, e.k,
           e.ctrl, e.setup, e.start, e.wait, e.busy, e.status);
  }
  printf("PROFILE_END\n");
}
}  // namespace bprofile

// Only the diagnostic link wraps the call from the official runner. Its own
// summary and all measurements remain in place. No serial IO during Invoke.
extern "C" void __real__Z21print_profile_summaryv();
extern "C" void __wrap__Z21print_profile_summaryv() {
  __real__Z21print_profile_summaryv();
  bprofile::dump();
}
