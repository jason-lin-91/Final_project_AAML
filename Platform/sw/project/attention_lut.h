#ifndef PLATFORM_SW_PROJECT_ATTENTION_LUT_H_
#define PLATFORM_SW_PROJECT_ATTENTION_LUT_H_

#include <cstdint>
#include "tensorflow/lite/c/common.h"

namespace attention {
// The resolver owns one interpreter at a time. Call after each original
// Prepare on the pinned model. L is the zero-based encoder layer number.
void lut_prepare(int op, const TfLiteNode* node);
bool lut_ready(int layer);
#if ATTENTION_QK
bool lut_same_class(int layer, int8_t x, int8_t y);
#endif

// Requires lut_ready(layer) and all mask bytes equal to signed 127.
// Scores and output are 125 bytes each and may be the same buffer.
void lut_row(int layer, const int8_t* scores, int8_t* probabilities);
}  // namespace attention

#endif
