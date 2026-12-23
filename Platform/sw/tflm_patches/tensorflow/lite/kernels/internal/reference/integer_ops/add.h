/* Copyright 2019 The TensorFlow Authors. All Rights Reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
==============================================================================*/
#ifndef TENSORFLOW_LITE_KERNELS_INTERNAL_REFERENCE_INTEGER_OPS_ADD_H_
#define TENSORFLOW_LITE_KERNELS_INTERNAL_REFERENCE_INTEGER_OPS_ADD_H_

#include <algorithm>
#include <limits>

#include "tensorflow/lite/kernels/internal/common.h"
#include "tensorflow/lite/kernels/internal/types.h"

#include "tensorflow/lite/kernels/internal/reference/integer_ops/fast_broadcast.h"

namespace tflite {
namespace reference_integer_ops {

inline void CheckArithmeticParams(const ArithmeticParams& params) {
  TFLITE_DCHECK_LE(params.quantized_activation_min,
                   params.quantized_activation_max);
  // Input offset is negative input zero point. Activation tensors are
  // asymmetric quantized so they span the full int8 range.
  TFLITE_DCHECK_GE(-params.input1_offset, std::numeric_limits<int8_t>::min());
  TFLITE_DCHECK_GE(-params.input2_offset, std::numeric_limits<int8_t>::min());
  TFLITE_DCHECK_LE(-params.input1_offset, std::numeric_limits<int8_t>::max());
  TFLITE_DCHECK_LE(-params.input2_offset, std::numeric_limits<int8_t>::max());
}

inline void ElementWise(
    int size, const ArithmeticParams& params, const int8_t* input1_data,
    const int8_t* input2_data, int8_t* output_data,
    void (*check_arithmetic_params)(const ArithmeticParams&),
    int8_t (*binary_func)(int8_t, int8_t, const ArithmeticParams&)) {
  CheckArithmeticParams(params);
  for (int i = 0; i < size; ++i) {
    output_data[i] = binary_func(input1_data[i], input2_data[i], params);
  }
}

inline void BroadcastBinaryFunction4DSlow(
    const ArithmeticParams& params, const RuntimeShape& input1_shape,
    const int8_t* input1_data, const RuntimeShape& input2_shape,
    const int8_t* input2_data, const RuntimeShape& output_shape,
    int8_t* output_data,
    void (*check_arithmetic_params)(const ArithmeticParams&),
    int8_t (*binary_func)(int8_t, int8_t, const ArithmeticParams&)) {
  NdArrayDesc<4> desc1;
  NdArrayDesc<4> desc2;
  NdArrayDescsForElementwiseBroadcast(input1_shape, input2_shape, &desc1,
                                      &desc2);
  const RuntimeShape extended_output_shape =
      RuntimeShape::ExtendedShape(4, output_shape);

  // In Tensorflow, the dimensions are canonically named (batch_number, row,
  // col, channel), with extents (batches, height, width, depth), with the
  // trailing dimension changing most rapidly (channels has the smallest stride,
  // typically 1 element).
  //
  // In generated C code, we store arrays with the dimensions reversed. The
  // first dimension has smallest stride.
  //
  // We name our variables by their Tensorflow convention, but generate C code
  // nesting loops such that the innermost loop has the smallest stride for the
  // best cache behavior.
  for (int b = 0; b < extended_output_shape.Dims(0); ++b) {
    for (int y = 0; y < extended_output_shape.Dims(1); ++y) {
      for (int x = 0; x < extended_output_shape.Dims(2); ++x) {
        for (int c = 0; c < extended_output_shape.Dims(3); ++c) {
          output_data[Offset(extended_output_shape, b, y, x, c)] = binary_func(
              input1_data[SubscriptToIndex(desc1, b, y, x, c)],
              input2_data[SubscriptToIndex(desc2, b, y, x, c)], params);
        }
      }
    }
  }
}

inline int8_t AddFunc(int8_t x, int8_t y, const ArithmeticParams& params) {
  const int32_t input1_val = params.input1_offset + x;
  const int32_t input2_val = params.input2_offset + y;
  const int32_t shifted_input1_val = input1_val * (1 << params.left_shift);
  const int32_t shifted_input2_val = input2_val * (1 << params.left_shift);
  const int32_t scaled_input1_val =
      MultiplyByQuantizedMultiplierSmallerThanOneExp(
          shifted_input1_val, params.input1_multiplier, params.input1_shift);
  const int32_t scaled_input2_val =
      MultiplyByQuantizedMultiplierSmallerThanOneExp(
          shifted_input2_val, params.input2_multiplier, params.input2_shift);
  const int32_t raw_sum = scaled_input1_val + scaled_input2_val;
  const int32_t raw_output =
      MultiplyByQuantizedMultiplierSmallerThanOneExp(
          raw_sum, params.output_multiplier, params.output_shift) +
      params.output_offset;
  const int32_t clamped_output =
      std::min(params.quantized_activation_max,
               std::max(params.quantized_activation_min, raw_output));
  return static_cast<int8_t>(clamped_output);
}

// Element-wise add that can often be used for inner loop of broadcast add as
// well as the non-broadcast add.
inline void AddElementwise(int size, const ArithmeticParams& params,
                           const int8_t* input1_data, const int8_t* input2_data,
                           int8_t* output_data) {
  ElementWise(size, params, input1_data, input2_data, output_data,
              CheckArithmeticParams, AddFunc);
}

// ---- [Non-GEMM opt] bit-exact int8 Add fast paths --------------------------
// AddFunc() = requant(requant1(x) + requant2(y)). x and y are int8, so the two
// input-side requantizations (the expensive part) are tabulated once per call.

// lut[v + 128] = scaled input value for int8 value v (same math as AddFunc).
inline void BuildAddInputLut(int32_t offset, const ArithmeticParams& params,
                             int32_t multiplier, int shift, int32_t* lut) {
  for (int v = -128; v < 128; ++v) {
    const int32_t val = offset + v;
    const int32_t shifted = val * (1 << params.left_shift);
    lut[v + 128] =
        MultiplyByQuantizedMultiplierSmallerThanOneExp(shifted, multiplier,
                                                       shift);
  }
}

inline int8_t AddFromScaled(int32_t scaled1, int32_t scaled2,
                            const ArithmeticParams& params) {
  const int32_t raw_sum = scaled1 + scaled2;
  const int32_t raw_output =
      RequantOut(raw_sum, params.output_multiplier, params.output_shift) +
      params.output_offset;
  const int32_t clamped_output =
      std::min(params.quantized_activation_max,
               std::max(params.quantized_activation_min, raw_output));
  return static_cast<int8_t>(clamped_output);
}

inline void Add(const ArithmeticParams& params,
                const RuntimeShape& input1_shape, const int8_t* input1_data,
                const RuntimeShape& input2_shape, const int8_t* input2_data,
                const RuntimeShape& output_shape, int8_t* output_data) {
  CheckArithmeticParams(params);

  const int flat_size =
      MatchingElementsSize(input1_shape, input2_shape, output_shape);

  if (flat_size < kFastLutMinElements) {
    AddElementwise(flat_size, params, input1_data, input2_data, output_data);
    return;
  }
  int32_t lut1[256], lut2[256];
  BuildAddInputLut(params.input1_offset, params, params.input1_multiplier,
                   params.input1_shift, lut1);
  BuildAddInputLut(params.input2_offset, params, params.input2_multiplier,
                   params.input2_shift, lut2);
  if (VecEwFlat(params, VEC_MODE_ADD, lut1, lut2, input1_data, 1, input2_data,
                1, output_data, flat_size)) {
    return;
  }
  const RqOut rq(params);
  if (rq.ok) {
    const int32_t* l1 = lut1 + 128;
    const int32_t* l2 = lut2 + 128;
    for (int i = 0; i < flat_size; ++i) {
      output_data[i] = rq(l1[input1_data[i]] + l2[input2_data[i]]);
    }
    return;
  }
  for (int i = 0; i < flat_size; ++i) {
    output_data[i] = AddFromScaled(lut1[input1_data[i] + 128],
                                   lut2[input2_data[i] + 128], params);
  }
}

inline void BroadcastAdd4DSlow(const ArithmeticParams& params,
                               const RuntimeShape& input1_shape,
                               const int8_t* input1_data,
                               const RuntimeShape& input2_shape,
                               const int8_t* input2_data,
                               const RuntimeShape& output_shape,
                               int8_t* output_data) {
  const int out_size = output_shape.FlatSize();
  if (out_size < kFastLutMinElements) {
    BroadcastBinaryFunction4DSlow(params, input1_shape, input1_data,
                                  input2_shape, input2_data, output_shape,
                                  output_data, CheckArithmeticParams, AddFunc);
    return;
  }
  CheckArithmeticParams(params);
  int32_t lut1[256], lut2[256];
  BuildAddInputLut(params.input1_offset, params, params.input1_multiplier,
                   params.input1_shift, lut1);
  BuildAddInputLut(params.input2_offset, params, params.input2_multiplier,
                   params.input2_shift, lut2);

  if (VecEwBroadcast(params, VEC_MODE_ADD, lut1, lut2, input1_shape,
                     input1_data, input2_shape, input2_data, output_shape,
                     output_data)) {
    return;
  }

  // One operand is a single value: tabulate the final int8 result.
  if (input2_shape.FlatSize() == 1 && input1_shape.FlatSize() == out_size) {
    const int32_t s2 = lut2[input2_data[0] + 128];
    int8_t out_lut[256];
    for (int v = 0; v < 256; ++v) out_lut[v] = AddFromScaled(lut1[v], s2, params);
    for (int i = 0; i < out_size; ++i) output_data[i] = out_lut[input1_data[i] + 128];
    return;
  }
  if (input1_shape.FlatSize() == 1 && input2_shape.FlatSize() == out_size) {
    const int32_t s1 = lut1[input1_data[0] + 128];
    int8_t out_lut[256];
    for (int v = 0; v < 256; ++v) out_lut[v] = AddFromScaled(s1, lut2[v], params);
    for (int i = 0; i < out_size; ++i) output_data[i] = out_lut[input2_data[i] + 128];
    return;
  }

  const RqOut rq(params);
  if (rq.ok) {
    const int32_t* l1 = lut1 + 128;
    const int32_t* l2 = lut2 + 128;
    BroadcastApply4D(input1_shape, input2_shape, output_shape, input1_data,
                     input2_data, output_data,
                     [l1, l2, rq](int8_t a, int8_t b) { return rq(l1[a] + l2[b]); });
    return;
  }
  ForEachBroadcast4D(input1_shape, input2_shape, output_shape,
                     [&](int o, int i1, int i2) {
                       output_data[o] = AddFromScaled(
                           lut1[input1_data[i1] + 128],
                           lut2[input2_data[i2] + 128], params);
                     });
}

}  // namespace reference_integer_ops
}  // namespace tflite

#endif  // TENSORFLOW_LITE_KERNELS_INTERNAL_REFERENCE_INTEGER_OPS_ADD_H_
