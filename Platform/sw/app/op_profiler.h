#ifndef PLATFORM_SW_APP_OP_PROFILER_H_
#define PLATFORM_SW_APP_OP_PROFILER_H_

// Per-operator cycle profiler for TFLM (header-only, model builds only).
// Plug into MicroInterpreter via its `profiler` ctor argument. TFLM calls
// BeginEvent/EndEvent around every op Invoke with the op name as the tag.
// Enabled with -DOP_PROFILE=1 (e.g. APP_DEFINES += -DOP_PROFILE=1).

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "perf.h"
#include "tensorflow/lite/micro/micro_profiler_interface.h"

class OpProfiler : public tflite::MicroProfilerInterface {
 public:
  static constexpr int kMaxNames = 32;
  static constexpr int kMaxOps = 400;  // BERT-Medium has 358 ops

  void ResetAll() {
    num_names_ = 0;
    memset(names_, 0, sizeof(names_));
    memset(cycles_, 0, sizeof(cycles_));
    memset(calls_, 0, sizeof(calls_));
    ResetInvoke();
  }

  // Call before each Invoke() so per-index stats line up.
  void ResetInvoke() { seq_ = 0; }

  uint32_t BeginEvent(const char* tag) override {
    cur_tag_ = tag;
    cur_start_ = perf_get_mcycle64();
    return 0;
  }

  void EndEvent(uint32_t) override {
    uint64_t d = perf_get_mcycle64() - cur_start_;
    int n = FindOrAdd(cur_tag_);
    if (n >= 0) {
      cycles_[n] += d;
      calls_[n]++;
    }
    if (seq_ < kMaxOps) {
      op_name_[seq_] = n;
      op_cycles_[seq_] += d;
    }
    ++seq_;
  }

  void Print(uint32_t invocations) const {
    uint64_t total = 0;
    for (int i = 0; i < num_names_; ++i) total += cycles_[i];
    printf("\n===== Per-op profile (%u invocations, total op cycles ",
           (unsigned)invocations);
    perf_print_cycles(total);
    printf(") =====\n%-22s %6s %12s %6s\n", "op", "calls", "cycles", "%");
    bool done[kMaxNames] = {false};
    for (int r = 0; r < num_names_; ++r) {
      int best = -1;
      for (int i = 0; i < num_names_; ++i)
        if (!done[i] && (best < 0 || cycles_[i] > cycles_[best])) best = i;
      done[best] = true;
      printf("%-22s %6u ", names_[best], (unsigned)calls_[best]);
      char buf[16];
      printf("%12s ", Fmt(cycles_[best], buf));
      uint32_t permille = total ? (uint32_t)((cycles_[best] * 1000) / total) : 0;
      printf("%3u.%u\n", (unsigned)(permille / 10), (unsigned)(permille % 10));
    }
    printf("\n--- per-op-index (sum over invocations): idx name cycles ---\n");
    int n = seq_ < kMaxOps ? seq_ : kMaxOps;
    for (int i = 0; i < n; ++i) {
      printf("[op] %d %s ", i, op_name_[i] >= 0 ? names_[op_name_[i]] : "?");
      perf_print_cycles(op_cycles_[i]);
      putchar('\n');
    }
  }

 private:
  static const char* Fmt(uint64_t v, char* buf) {
    snprintf(buf, 16, "%u", (unsigned)v);  // per-op totals fit in 32 bits
    return buf;
  }
  int FindOrAdd(const char* tag) {
    for (int i = 0; i < num_names_; ++i)
      if (names_[i] == tag || strcmp(names_[i], tag) == 0) return i;
    if (num_names_ >= kMaxNames) return -1;
    names_[num_names_] = tag;
    return num_names_++;
  }

  const char* names_[kMaxNames];
  uint64_t cycles_[kMaxNames];
  uint32_t calls_[kMaxNames];
  int num_names_ = 0;
  int8_t op_name_[kMaxOps];
  uint64_t op_cycles_[kMaxOps];
  int seq_ = 0;
  const char* cur_tag_ = nullptr;
  uint64_t cur_start_ = 0;
};

#endif  // PLATFORM_SW_APP_OP_PROFILER_H_
