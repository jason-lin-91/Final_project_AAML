#ifndef TENSORFLOW_LITE_KERNELS_INTERNAL_REFERENCE_INTEGER_OPS_FAST_SQDIFF_H_
#define TENSORFLOW_LITE_KERNELS_INTERNAL_REFERENCE_INTEGER_OPS_FAST_SQDIFF_H_

// [Non-GEMM opt] Bit-exact int8 SquaredDifference. Same idea as the int8 Add
// fast path: tabulate the two input-side requantizations (int8 inputs), keep
// one output requantization per element, hoist broadcast offsets.

#include "tensorflow/lite/kernels/internal/reference/integer_ops/add.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/fast_broadcast.h"

namespace tflite {
namespace reference_integer_ops {

inline int8_t SquaredDiffFromScaled(int32_t scaled1, int32_t scaled2,
                                    const ArithmeticParams& params) {
  const int32_t raw_diff = scaled1 - scaled2;
  // Max of this is 255^2 * (1 << 14), so won't overflow 32 bits.
  const int32_t squared_raw_diff = raw_diff * raw_diff;
  const int32_t raw_output =
      RequantOut(squared_raw_diff, params.output_multiplier,
                 params.output_shift) +
      params.output_offset;
  const int32_t clamped_output =
      std::min(params.quantized_activation_max,
               std::max(params.quantized_activation_min, raw_output));
  return static_cast<int8_t>(clamped_output);
}

// Returns false (and does nothing) when the fast path does not apply.
inline bool SquaredDifferenceInt8Fast(
    const ArithmeticParams& params, const RuntimeShape& input1_shape,
    const int8_t* input1_data, const RuntimeShape& input2_shape,
    const int8_t* input2_data, const RuntimeShape& output_shape,
    int8_t* output_data) {
  const int out_size = output_shape.FlatSize();
  if (out_size < kFastLutMinElements) return false;
  if (input1_shape.DimensionsCount() > 4 || input2_shape.DimensionsCount() > 4 ||
      output_shape.DimensionsCount() > 4) {
    return false;
  }
  int32_t lut1[256], lut2[256];
  BuildAddInputLut(params.input1_offset, params, params.input1_multiplier,
                   params.input1_shift, lut1);
  BuildAddInputLut(params.input2_offset, params, params.input2_multiplier,
                   params.input2_shift, lut2);
  if (VecEwBroadcast(params, VEC_MODE_SQDIFF, lut1, lut2, input1_shape,
                     input1_data, input2_shape, input2_data, output_shape,
                     output_data)) {
    return true;
  }
  const RqOut rq(params);
  if (rq.ok) {
    const int32_t* l1 = lut1 + 128;
    const int32_t* l2 = lut2 + 128;
    auto op = [l1, l2, rq](int8_t a, int8_t b) {
      const int32_t d = l1[a] - l2[b];
      return rq(d * d);
    };
    if (input1_shape == input2_shape) {
      for (int i = 0; i < out_size; ++i)
        output_data[i] = op(input1_data[i], input2_data[i]);
    } else {
      BroadcastApply4D(input1_shape, input2_shape, output_shape, input1_data,
                       input2_data, output_data, op);
    }
    return true;
  }
  if (input1_shape == input2_shape) {
    for (int i = 0; i < out_size; ++i) {
      output_data[i] = SquaredDiffFromScaled(lut1[input1_data[i] + 128],
                                             lut2[input2_data[i] + 128], params);
    }
    return true;
  }
  if (input2_shape.FlatSize() == 1 && input1_shape.FlatSize() == out_size) {
    const int32_t s2 = lut2[input2_data[0] + 128];
    int8_t out_lut[256];
    for (int v = 0; v < 256; ++v)
      out_lut[v] = SquaredDiffFromScaled(lut1[v], s2, params);
    for (int i = 0; i < out_size; ++i) output_data[i] = out_lut[input1_data[i] + 128];
    return true;
  }
  ForEachBroadcast4D(input1_shape, input2_shape, output_shape,
                     [&](int o, int i1, int i2) {
                       output_data[o] = SquaredDiffFromScaled(
                           lut1[input1_data[i1] + 128],
                           lut2[input2_data[i2] + 128], params);
                     });
  return true;
}

}  // namespace reference_integer_ops
}  // namespace tflite

#endif  // TENSORFLOW_LITE_KERNELS_INTERNAL_REFERENCE_INTEGER_OPS_FAST_SQDIFF_H_
