#ifndef PLATFORM_SW_PROJECT_ATTENTION_NORM_H_
#define PLATFORM_SW_PROJECT_ATTENTION_NORM_H_

#if TFLM_MODEL_ENABLED && ATTENTION_NORM
#include <cstdint>
#include "tensorflow/lite/c/common.h"

namespace attention {
// One interpreter with the pinned, serial execution plan. Prepare every node
// before consulting norm_step(). Return -1 unless all eleven nodes are ready.
void norm_prepare(TfLiteContext* ctx, TfLiteNode* node, int op);
int norm_step(int op);
void norm_start(TfLiteContext* ctx, TfLiteNode* node, int op, bool shared = false);
void norm_finish(int8_t* out);
#if ATTENTION_AUDIT
unsigned norm_aligned_rows();
#if ATTENTION_NORM_STATS && ATTENTION_CFU
unsigned norm_stats_rows();
unsigned norm_table_loads();
#endif
unsigned norm_cache_hits();
const int8_t* norm_observe(int step);
#endif
}  // namespace attention
#endif
#endif
