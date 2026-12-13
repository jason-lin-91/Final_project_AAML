#ifndef GEMM_BOARD_TRACE_H_
#define GEMM_BOARD_TRACE_H_

#include "tensorflow/lite/c/common.h"

namespace board_trace {
bool configure();
void begin_sample(int sample);
void begin_op(int op);
bool capture(int op, const TfLiteNode* node, TfLiteContext* ctx, uint64_t cycles);
bool end_sample();
}  // namespace board_trace
#endif
