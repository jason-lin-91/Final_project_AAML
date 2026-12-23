/* Copyright 2017 The TensorFlow Authors. All Rights Reserved.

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
#ifndef TENSORFLOW_LITE_KERNELS_INTERNAL_REFERENCE_SOFTMAX_H_
#define TENSORFLOW_LITE_KERNELS_INTERNAL_REFERENCE_SOFTMAX_H_

#include <algorithm>
#include <limits>

#include "fixedpoint/fixedpoint.h"
#include "tensorflow/lite/kernels/internal/common.h"
#include "tensorflow/lite/kernels/internal/cppmath.h"
#include "tensorflow/lite/kernels/internal/quantization_util.h"
#include "tensorflow/lite/kernels/internal/types.h"
#include "tensorflow/lite/kernels/op_macros.h"
#include "vec_isa.h"

namespace tflite {
namespace reference_ops {

inline void Softmax(const SoftmaxParams& params,
                    const RuntimeShape& input_shape, const float* input_data,
                    const RuntimeShape& output_shape, float* output_data) {
  const int trailing_dim = input_shape.DimensionsCount() - 1;
  const int outer_size =
      MatchingFlatSizeSkipDim(input_shape, trailing_dim, output_shape);
  const int depth =
      MatchingDim(input_shape, trailing_dim, output_shape, trailing_dim);

  for (int i = 0; i < outer_size; ++i) {
    // Find max element value which we'll use to ensure numerical stability
    // taking advantage of the following equality:
    // exp(x[i])/sum(exp(x[i])) == exp(x[i]+C)/sum(exp(x[i]+C))
    float max = std::numeric_limits<float>::lowest();
    for (int c = 0; c < depth; ++c) {
      max = std::max(max, input_data[i * depth + c]);
    }

    // Compute sum.
    float sum = 0.f;
    for (int c = 0; c < depth; ++c) {
      const float exp_c = std::exp((input_data[i * depth + c] - max) *
                                   static_cast<float>(params.beta));
      output_data[i * depth + c] = exp_c;
      sum += exp_c;
    }

    // Compute result.
    for (int c = 0; c < depth; ++c) {
      output_data[i * depth + c] = output_data[i * depth + c] / sum;
    }
  }
}

template <typename InputT, typename OutputT>
inline bool VecSoftmaxApplies(const InputT*, const OutputT*) {
  return false;
}
inline bool VecSoftmaxApplies(const int8_t*, const int8_t*) { return true; }

// One int8 softmax row on the vector unit (same arithmetic as the generic loop
// below). Returns false, leaving the row to that loop, if the alignment or the
// shift is outside what the unit handles.
inline bool VecSoftmaxRow(const int8_t* in, int8_t* out, int depth,
                          int diff_min, const int32_t* accum_lut,
                          const int32_t* raw_lut, int accumulation_bits) {
  if ((reinterpret_cast<uintptr_t>(in) ^ reinterpret_cast<uintptr_t>(out)) & 3) {
    return false;
  }
  int head = static_cast<int>((0 - reinterpret_cast<uintptr_t>(in)) & 3);
  if (head > depth) head = depth;
  const int words = (depth - head) >> 2;
  const int tail = head + (words << 2);
  const vec_word_t* in_w = reinterpret_cast<const vec_word_t*>(in + head);
  vec_word_t* out_w = reinterpret_cast<vec_word_t*>(out + head);

  (void)VEC_CMD(VEC_OP_SET_MAX, -128, 0);
  for (int w = 0; w < words; ++w) (void)VEC_CMD(VEC_OP_MAX4, in_w[w], 0);
  for (int c = 0; c < head; ++c) (void)VEC_CMD(VEC_OP_MAX4, vec_splat(in[c]), 0);
  for (int c = tail; c < depth; ++c)
    (void)VEC_CMD(VEC_OP_MAX4, vec_splat(in[c]), 0);
  const int max_in_row =
      static_cast<int32_t>(VEC_CMD(VEC_OP_MAX4, 0x80808080u, 0));

  (void)VEC_CMD(VEC_OP_ACC_CLR, 0, 0);
  for (int w = 0; w < words; ++w) (void)VEC_CMD(VEC_OP_SMSUM4, in_w[w], 0);
  uint32_t sum = VEC_CMD(VEC_OP_ACC_GET, 0, 0);
  for (int c = 0; c < depth; ++c) {
    if (c == head) c = tail;
    if (c >= depth) break;
    const int diff = in[c] - max_in_row;
    if (diff >= diff_min) sum += static_cast<uint32_t>(accum_lut[-diff]);
  }

  int num_bits_over_unit;
  const int32_t scale = GetReciprocal(static_cast<int32_t>(sum),
                                      accumulation_bits, &num_bits_over_unit);
  const int out_shift = num_bits_over_unit + 31 - 8;
  if (out_shift < 0 || out_shift > 31 || scale < 0) return false;

  vec_set_output(scale, -out_shift, -128, -128, 127);
  for (int w = 0; w < words; ++w)
    out_w[w] = VEC_CMD(VEC_OP_SMOUT4, in_w[w], 0);
  // Head and tail bytes go through the unit one at a time.
  for (int c = 0; c < depth; ++c) {
    if (c == head) c = tail;
    if (c >= depth) break;
    const int diff = in[c] - max_in_row;
    if (diff >= diff_min) {
      out[c] = static_cast<int8_t>(VEC_CMD(VEC_OP_SMOUT4, vec_splat(in[c]), 0));
    } else {
      out[c] = -128;
    }
  }
  return true;
}

// Quantized softmax with int8_t/uint8_t input and int8_t/uint8_t/int16_t
// output.
//
// [Non-GEMM opt] Bit-exact LUT version. Since InputT is 8-bit, (x - row_max)
// can only take 256 distinct values in [-255, 0]. The original code evaluates
// the expensive gemmlowp exp_on_negative_values() twice per element (once for
// the sum, once for the output); here it is evaluated once per distinct diff
// and looked up. Every value fed to the remaining arithmetic is identical to
// the original, so the output is bit-exact.
template <typename InputT, typename OutputT>
inline void Softmax(const SoftmaxParams& params,
                    const RuntimeShape& input_shape, const InputT* input_data,
                    const RuntimeShape& output_shape, OutputT* output_data) {
  const int32_t input_beta_multiplier = params.input_multiplier;
  const int32_t input_beta_left_shift = params.input_left_shift;
  const int diff_min = params.diff_min;
  static const int kScaledDiffIntegerBits = 5;
  static const int kAccumulationIntegerBits = 12;
  using FixedPointScaledDiff =
      gemmlowp::FixedPoint<int32_t, kScaledDiffIntegerBits>;
  using FixedPointAccum =
      gemmlowp::FixedPoint<int32_t, kAccumulationIntegerBits>;
  using FixedPoint0 = gemmlowp::FixedPoint<int32_t, 0>;

  const int trailing_dim = input_shape.DimensionsCount() - 1;
  const int outer_size =
      MatchingFlatSizeSkipDim(input_shape, trailing_dim, output_shape);
  const int depth =
      MatchingDim(input_shape, trailing_dim, output_shape, trailing_dim);

  // Index = -(x - row_max) in [0, 255]. Valid only where diff >= diff_min.
  constexpr int kLutSize = 256;
  int32_t exp_raw_lut[kLutSize];    // exp_on_negative_values(...).raw()
  int32_t exp_accum_lut[kLutSize];  // Rescale<kAccumulationIntegerBits>(...)
  for (int d = 0; d < kLutSize; ++d) {
    const int32_t input_diff = -d;
    if (input_diff >= diff_min) {
      const int32_t input_diff_rescaled =
          MultiplyByQuantizedMultiplierGreaterThanOne(
              input_diff, input_beta_multiplier, input_beta_left_shift);
      const FixedPointScaledDiff scaled_diff_f8 =
          FixedPointScaledDiff::FromRaw(input_diff_rescaled);
      const FixedPoint0 e = exp_on_negative_values(scaled_diff_f8);
      exp_raw_lut[d] = e.raw();
      exp_accum_lut[d] = gemmlowp::Rescale<kAccumulationIntegerBits>(e).raw();
    } else {
      exp_raw_lut[d] = 0;
      exp_accum_lut[d] = 0;
    }
  }

  // Vector unit: LUT_A holds the accumulator term, LUT_B the raw exp, both
  // indexed by row_max - x; entries below diff_min are already 0.
  const bool use_vec = VecSoftmaxApplies(input_data, output_data) &&
                       depth >= 8 && vec_present();
  if (use_vec) {
    vec_load_lut_a(exp_accum_lut);
    vec_load_lut_b(exp_raw_lut);
  }

  for (int i = 0; i < outer_size; ++i) {
    const InputT* in_row = input_data + i * depth;
    OutputT* out_row = output_data + i * depth;

    if (use_vec &&
        VecSoftmaxRow(reinterpret_cast<const int8_t*>(in_row),
                      reinterpret_cast<int8_t*>(out_row), depth, diff_min,
                      exp_accum_lut, exp_raw_lut, kAccumulationIntegerBits)) {
      continue;
    }

    InputT max_in_row = std::numeric_limits<InputT>::min();
    for (int c = 0; c < depth; ++c) {
      max_in_row = std::max(max_in_row, in_row[c]);
    }

    // Plain int32 accumulation: FixedPointAccum addition is a wrapping int32
    // add of the raw values, same as here.
    int32_t sum_raw = 0;
    for (int c = 0; c < depth; ++c) {
      const int32_t input_diff = static_cast<int32_t>(in_row[c]) - max_in_row;
      if (input_diff >= diff_min) {
        sum_raw += exp_accum_lut[-input_diff];
      }
    }

    int num_bits_over_unit;
    FixedPoint0 shifted_scale = FixedPoint0::FromRaw(
        GetReciprocal(sum_raw, kAccumulationIntegerBits, &num_bits_over_unit));
    const int out_shift = num_bits_over_unit + 31 - (sizeof(OutputT) * 8);

    if (out_shift >= 0 && out_shift <= 31) {
      // Same arithmetic as below with the row constants held in registers:
      // both operands of the doubling-high-mul are non-negative, so it is
      // exactly (a*b + 2^30) >> 31, and the rounding shift needs no sign term.
      const int32_t sc = shifted_scale.raw();
      const int32_t mask = static_cast<int32_t>((1u << out_shift) - 1u);
      const int32_t half = mask >> 1;
      const int32_t omin = static_cast<int32_t>(std::numeric_limits<OutputT>::min());
      const int32_t omax = static_cast<int32_t>(std::numeric_limits<OutputT>::max());
      const int32_t* lut = exp_raw_lut;
      for (int c = 0; c < depth; ++c) {
        const int32_t input_diff = static_cast<int32_t>(in_row[c]) - max_in_row;
        if (input_diff >= diff_min) {
          const int64_t ab = static_cast<int64_t>(sc) * lut[-input_diff] + (1ll << 30);
          const int32_t hi = static_cast<int32_t>(ab >> 31);
          int32_t r = (hi >> out_shift) + (((hi & mask) > half) ? 1 : 0) + omin;
          r = r > omax ? omax : r;
          r = r < omin ? omin : r;
          out_row[c] = static_cast<OutputT>(r);
        } else {
          out_row[c] = std::numeric_limits<OutputT>::min();
        }
      }
      continue;
    }
    for (int c = 0; c < depth; ++c) {
      const int32_t input_diff = static_cast<int32_t>(in_row[c]) - max_in_row;
      if (input_diff >= diff_min) {
        FixedPoint0 exp_in_0 = FixedPoint0::FromRaw(exp_raw_lut[-input_diff]);
        int32_t unsat_output = gemmlowp::RoundingDivideByPOT(
            (shifted_scale * exp_in_0).raw(), out_shift);

        const int32_t shifted_output =
            unsat_output +
            static_cast<int32_t>(std::numeric_limits<OutputT>::min());

        out_row[c] = static_cast<OutputT>(std::max(
            std::min(shifted_output,
                     static_cast<int32_t>(std::numeric_limits<OutputT>::max())),
            static_cast<int32_t>(std::numeric_limits<OutputT>::min())));
      } else {
        out_row[c] = std::numeric_limits<OutputT>::min();
      }
    }
  }
}

// Computes exp(input - max_input)
inline int16_t SoftMaxCalculateExp(const SoftmaxParams& params,
                                   const int16_t* input_data, const int depth,
                                   int16_t max_in_row, int i, int c) {
  int32_t input_diff = input_data[i * depth + c] - max_in_row;
  // scale the input_diff such that [-65535, 0] correspond to [-10.0, 0.0]
  // exp lut generated with range [-10, 0], as exp(-10) is negligible.
  int32_t scaled_diff = MultiplyByQuantizedMultiplier(
      input_diff, params.input_multiplier, params.input_left_shift);
  // recenter to [-32768, 32767]
  int32_t sym_scaled_diff = scaled_diff + 32767;
  int16_t sat_sym_scaled_diff =
      std::min(std::max(sym_scaled_diff, static_cast<int32_t>(-32768)),
               static_cast<int32_t>(32767));
  // apply the exp() LUT activation function
  return LUTLookup(sat_sym_scaled_diff, params.exp_lut);
}
// Quantized softmax with int16_t input and int16_t output.
inline void SoftmaxInt16(const SoftmaxParams& params,
                         const RuntimeShape& input_shape,
                         const int16_t* input_data,
                         const RuntimeShape& output_shape,
                         int16_t* output_data) {
  const int trailing_dim = input_shape.DimensionsCount() - 1;
  const int outer_size =
      MatchingFlatSizeSkipDim(input_shape, trailing_dim, output_shape);
  const int depth =
      MatchingDim(input_shape, trailing_dim, output_shape, trailing_dim);

  for (int i = 0; i < outer_size; ++i) {
    // Find the largest element
    int16_t max_in_row = std::numeric_limits<int16_t>::min();
    for (int c = 0; c < depth; ++c) {
      max_in_row = std::max(max_in_row, input_data[i * depth + c]);
    }

    // This loops computes the exp values and their sum. We will need the exp
    // values later on in the function so we cache them in the output_data
    // buffer. This is an optimization done to avoid calculating the exp values
    // twice making use of the output_data buffer as scratch memory.
    int32_t sum_of_exps = 0;  // Q16.15 fixed point format.
    int16_t* exp_results_Q015 = output_data + i * depth;
    for (int c = 0; c < depth; ++c) {
      exp_results_Q015[c] =
          SoftMaxCalculateExp(params, input_data, depth, max_in_row, i, c);
      sum_of_exps += exp_results_Q015[c];
    }

    // Compute the reciprocal 1/sum_of_exps
    uint8_t headroom_plus_one =
        CountLeadingZeros(static_cast<uint32_t>(sum_of_exps));
    int32_t shifted_sum =
        ((static_cast<int64_t>(sum_of_exps) << (headroom_plus_one - 1)) +
         (1 << 13)) >>
        14;
    // since the LUT computes 1/(1 + x) we need to first compute x = (sum - 1).
    // also, the LUT expects a symmetrical input, so we must also recenter x
    // from [0, 65535] to [-32768, 32767].
    int32_t sym_shifted_sum = shifted_sum + (-((1 << 15) + (1 << 16)));
    int16_t sat_sym_shifted_sum = static_cast<int16_t>(
        std::min(std::max(sym_shifted_sum, static_cast<int32_t>(-32768)),
                 static_cast<int32_t>(32767)));
    // apply 1/(1 + x) LUT activation function
    int16_t reciprocal_scale_Q015 =
        LUTLookup(sat_sym_shifted_sum, params.one_over_one_plus_x_lut);

    // Rescale the exp_result with reciprocal
    // range of output is [0, 32767] correspond to [0.0, 1.0]
    for (int c = 0; c < depth; ++c) {
      uint8_t right_shift = 31 - headroom_plus_one;
      int64_t round = 1 << (right_shift - 1);
      int32_t result = (static_cast<int64_t>(exp_results_Q015[c]) *
                            static_cast<int64_t>(reciprocal_scale_Q015) +
                        round) >>
                       right_shift;
      output_data[i * depth + c] = static_cast<int16_t>(
          std::min(std::max(result, static_cast<int32_t>(0)),
                   static_cast<int32_t>(32767)));
    }
  }
}

}  // namespace reference_ops
}  // namespace tflite

#endif  // TENSORFLOW_LITE_KERNELS_INTERNAL_REFERENCE_SOFTMAX_H_
