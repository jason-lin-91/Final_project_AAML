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
#ifndef TENSORFLOW_LITE_KERNELS_INTERNAL_REFERENCE_INTEGER_OPS_MUL_H_
#define TENSORFLOW_LITE_KERNELS_INTERNAL_REFERENCE_INTEGER_OPS_MUL_H_

#include <algorithm>

#include "fixedpoint/fixedpoint.h"
#include "ruy/profiler/instrumentation.h"  // from @ruy
#include "tensorflow/lite/kernels/internal/common.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/fast_broadcast.h"

namespace tflite {
namespace reference_integer_ops {

template <typename T>
inline void MulElementwise(int size, const ArithmeticParams& params,
                           const T* input1_data, const T* input2_data,
                           T* output_data) {
  for (int i = 0; i < size; ++i) {
    const int32_t input1_val = params.input1_offset + input1_data[i];
    const int32_t input2_val = params.input2_offset + input2_data[i];
    const int32_t unclamped_result =
        params.output_offset +
        MultiplyByQuantizedMultiplier(input1_val * input2_val,
                                      params.output_multiplier,
                                      params.output_shift);
    const int32_t clamped_output =
        std::min(params.quantized_activation_max,
                 std::max(params.quantized_activation_min, unclamped_result));
    output_data[i] = static_cast<T>(clamped_output);
  }
}

template <typename T>
inline void Mul(const ArithmeticParams& params,
                const RuntimeShape& input1_shape, const T* input1_data,
                const RuntimeShape& input2_shape, const T* input2_data,
                const RuntimeShape& output_shape, T* output_data) {
  TFLITE_DCHECK_LE(params.quantized_activation_min,
                   params.quantized_activation_max);
  ruy::profiler::ScopeLabel label("Mul/8bit");
  const int flat_size =
      MatchingElementsSize(input1_shape, input2_shape, output_shape);

  MulElementwise(flat_size, params, input1_data, input2_data, output_data);
}

// Mul with 16 bit inputs and int8_t outputs.
inline void Mul(const ArithmeticParams& params,
                const RuntimeShape& input1_shape, const int16_t* input1_data,
                const RuntimeShape& input2_shape, const int16_t* input2_data,
                const RuntimeShape& output_shape, int8_t* output_data) {
  ruy::profiler::ScopeLabel label("Mul/Int16Int8");
  int32_t output_offset = params.output_offset;
  int32_t output_activation_min = params.quantized_activation_min;
  int32_t output_activation_max = params.quantized_activation_max;
  TFLITE_DCHECK_LE(output_activation_min, output_activation_max);

  const int flat_size =
      MatchingElementsSize(input1_shape, input2_shape, output_shape);

  for (int i = 0; i < flat_size; i++) {
    // F0 uses 0 integer bits, range [-1, 1].
    using F0 = gemmlowp::FixedPoint<std::int16_t, 0>;

    F0 unclamped_result =
        F0::FromRaw(input1_data[i]) * F0::FromRaw(input2_data[i]);
    int16_t rescaled_result =
        gemmlowp::RoundingDivideByPOT(unclamped_result.raw(), 8);
    int16_t clamped_result = std::min<int16_t>(
        output_activation_max - output_offset, rescaled_result);
    clamped_result = std::max<int16_t>(output_activation_min - output_offset,
                                       clamped_result);
    output_data[i] = output_offset + clamped_result;
  }
}

template <typename T>
inline void BroadcastMul4DSlow(
    const ArithmeticParams& params, const RuntimeShape& input1_shape,
    const T* input1_data, const RuntimeShape& input2_shape,
    const T* input2_data, const RuntimeShape& output_shape, T* output_data) {
  ruy::profiler::ScopeLabel label("BroadcastMul4DSlow");

  NdArrayDesc<4> desc1;
  NdArrayDesc<4> desc2;
  // The input shapes are extended as part of NdArrayDesc initialization.
  NdArrayDescsForElementwiseBroadcast(input1_shape, input2_shape, &desc1,
                                      &desc2);
  const RuntimeShape extended_output_shape =
      RuntimeShape::ExtendedShape(4, output_shape);

  for (int b = 0; b < extended_output_shape.Dims(0); ++b) {
    for (int y = 0; y < extended_output_shape.Dims(1); ++y) {
      for (int x = 0; x < extended_output_shape.Dims(2); ++x) {
        for (int c = 0; c < extended_output_shape.Dims(3); ++c) {
          const int32_t input1_val =
              params.input1_offset +
              input1_data[SubscriptToIndex(desc1, b, y, x, c)];
          const int32_t input2_val =
              params.input2_offset +
              input2_data[SubscriptToIndex(desc2, b, y, x, c)];
          const int32_t unclamped_result =
              params.output_offset +
              MultiplyByQuantizedMultiplier(input1_val * input2_val,
                                            params.output_multiplier,
                                            params.output_shift);
          const int32_t clamped_output = std::min(
              params.quantized_activation_max,
              std::max(params.quantized_activation_min, unclamped_result));
          output_data[Offset(extended_output_shape, b, y, x, c)] =
              static_cast<T>(clamped_output);
        }
      }
    }
  }
}

// ---- [Non-GEMM opt] bit-exact int8 BroadcastMul fast path ------------------
// Non-template overload: preferred over the generic template for int8 data.
// The int8 product (offset1 + x) * (offset2 + y) spans at most ~131k values and
// the output stage is monotone in it, so for big tensors the whole requantised
// result is tabulated (bit-exact): runs of equal output are found by binary
// search with the real requant, then filled.
constexpr int kProductTableMax = 131200;
constexpr int kProductTableMinElements = 16384;
inline int8_t* ProductTable() {
  static int8_t table[kProductTableMax];
  return table;
}

// Returns true and sets *lo when the table was built.
inline bool BuildProductTable(const ArithmeticParams& params, const RqOut& rq,
                              int32_t* lo_out) {
  if (!rq.ok) return false;
  const int32_t a0 = params.input1_offset - 128, a1 = params.input1_offset + 127;
  const int32_t b0 = params.input2_offset - 128, b1 = params.input2_offset + 127;
  const int32_t c[4] = {a0 * b0, a0 * b1, a1 * b0, a1 * b1};
  int32_t lo = c[0], hi = c[0];
  for (int i = 1; i < 4; ++i) {
    lo = c[i] < lo ? c[i] : lo;
    hi = c[i] > hi ? c[i] : hi;
  }
  if (hi - lo + 1 > kProductTableMax) return false;
  int8_t* tbl = ProductTable();
  int32_t pos = lo;
  while (pos <= hi) {
    const int8_t v = rq(pos);
    int32_t l = pos, r = hi;
    while (l < r) {
      const int32_t m = l + (r - l + 1) / 2;
      if (rq(m) == v) l = m; else r = m - 1;
    }
    for (int32_t k = pos; k <= l; ++k) tbl[k - lo] = v;
    pos = l + 1;
  }
  *lo_out = lo;
  return true;
}

// Non-template int8 same-shape Mul (preferred over the generic template).
inline void Mul(const ArithmeticParams& params,
                const RuntimeShape& input1_shape, const int8_t* input1_data,
                const RuntimeShape& input2_shape, const int8_t* input2_data,
                const RuntimeShape& output_shape, int8_t* output_data) {
  TFLITE_DCHECK_LE(params.quantized_activation_min,
                   params.quantized_activation_max);
  const int flat_size =
      MatchingElementsSize(input1_shape, input2_shape, output_shape);
  const RqOut rq(params);
  if (!rq.ok || flat_size < kFastLutMinElements) {
    MulElementwise(flat_size, params, input1_data, input2_data, output_data);
    return;
  }
  const int32_t o1 = params.input1_offset, o2 = params.input2_offset;
  if (vec_present()) {
    int32_t lut1[256], lut2[256];
    BuildOffsetLut(o1, lut1);
    BuildOffsetLut(o2, lut2);
    if (VecEwFlat(params, VEC_MODE_MUL, lut1, lut2, input1_data, 1,
                  input2_data, 1, output_data, flat_size)) {
      return;
    }
  }
  int32_t lo = 0;
  if (flat_size >= kProductTableMinElements &&
      BuildProductTable(params, rq, &lo)) {
    const int8_t* t = ProductTable() - lo;
    for (int i = 0; i < flat_size; ++i)
      output_data[i] = t[(o1 + input1_data[i]) * (o2 + input2_data[i])];
    return;
  }
  for (int i = 0; i < flat_size; ++i)
    output_data[i] = rq((o1 + input1_data[i]) * (o2 + input2_data[i]));
}

inline int8_t MulInt8(int32_t a, int32_t b, const ArithmeticParams& params) {
  const int32_t unclamped_result =
      params.output_offset +
      RequantOut(a * b, params.output_multiplier, params.output_shift);
  const int32_t clamped_output =
      std::min(params.quantized_activation_max,
               std::max(params.quantized_activation_min, unclamped_result));
  return static_cast<int8_t>(clamped_output);
}

inline void BroadcastMul4DSlow(
    const ArithmeticParams& params, const RuntimeShape& input1_shape,
    const int8_t* input1_data, const RuntimeShape& input2_shape,
    const int8_t* input2_data, const RuntimeShape& output_shape,
    int8_t* output_data) {
  const int out_size = output_shape.FlatSize();
  if (out_size >= kFastLutMinElements && vec_present()) {
    int32_t lut1[256], lut2[256];
    BuildOffsetLut(params.input1_offset, lut1);
    BuildOffsetLut(params.input2_offset, lut2);
    if (VecEwBroadcast(params, VEC_MODE_MUL, lut1, lut2, input1_shape,
                       input1_data, input2_shape, input2_data, output_shape,
                       output_data)) {
      return;
    }
  }
  // One operand is a single value: tabulate the final int8 result.
  if (out_size >= kFastLutMinElements) {
    if (input2_shape.FlatSize() == 1 && input1_shape.FlatSize() == out_size) {
      const int32_t b = params.input2_offset + input2_data[0];
      int8_t lut[256];
      for (int v = -128; v < 128; ++v)
        lut[v + 128] = MulInt8(params.input1_offset + v, b, params);
      for (int i = 0; i < out_size; ++i) output_data[i] = lut[input1_data[i] + 128];
      return;
    }
    if (input1_shape.FlatSize() == 1 && input2_shape.FlatSize() == out_size) {
      const int32_t a = params.input1_offset + input1_data[0];
      int8_t lut[256];
      for (int v = -128; v < 128; ++v)
        lut[v + 128] = MulInt8(a, params.input2_offset + v, params);
      for (int i = 0; i < out_size; ++i) output_data[i] = lut[input2_data[i] + 128];
      return;
    }
  }
  {
    const RqOut rq(params);
    if (rq.ok) {
      const int32_t o1 = params.input1_offset, o2 = params.input2_offset;
      int32_t lo = 0;
      if (out_size >= kProductTableMinElements &&
          BuildProductTable(params, rq, &lo)) {
        const int8_t* t = ProductTable() - lo;
        BroadcastApply4D(input1_shape, input2_shape, output_shape, input1_data,
                         input2_data, output_data,
                         [t, o1, o2](int8_t a, int8_t b) {
                           return t[(o1 + a) * (o2 + b)];
                         });
      } else {
        BroadcastApply4D(input1_shape, input2_shape, output_shape, input1_data,
                         input2_data, output_data,
                         [rq, o1, o2](int8_t a, int8_t b) {
                           return rq((o1 + a) * (o2 + b));
                         });
      }
      return;
    }
  }
  ForEachBroadcast4D(
      input1_shape, input2_shape, output_shape, [&](int o, int i1, int i2) {
        output_data[o] =
            MulInt8(params.input1_offset + input1_data[i1],
                    params.input2_offset + input2_data[i2], params);
      });
}

}  // namespace reference_integer_ops
}  // namespace tflite
#endif  // TENSORFLOW_LITE_KERNELS_INTERNAL_REFERENCE_INTEGER_OPS_MUL_H_
