#ifndef TENSORFLOW_LITE_KERNELS_INTERNAL_REFERENCE_INTEGER_OPS_FAST_BROADCAST_H_
#define TENSORFLOW_LITE_KERNELS_INTERNAL_REFERENCE_INTEGER_OPS_FAST_BROADCAST_H_

// [Non-GEMM opt] Helpers shared by the bit-exact fast paths of int8 Add / Mul.
// The original BroadcastBinaryFunction4DSlow recomputes the broadcast offset
// of both inputs for every element (4 multiplies each, via SubscriptToIndex).
// Here the strides come from the same NdArrayDesc, but the offsets are hoisted
// out of the innermost loop, so the visited (output, input1, input2) index
// triples are exactly the ones the original code visits.

#include "tensorflow/lite/kernels/internal/common.h"
#include "tensorflow/lite/kernels/internal/types.h"

namespace tflite {
namespace reference_integer_ops {

// Below this many output elements, building 256-entry tables does not pay off.
constexpr int kFastLutMinElements = 512;

// Bit-exact replacement for MultiplyByQuantizedMultiplier(x, M, shift) when
// shift <= 0 (M > 0). SaturatingRoundingDoublingHighMul reduces to
// (x*M + 2^30) >> 31 (arithmetic): for negative products the reference's
// sign-dependent nudge plus truncating division gives the same floor value,
// and x*M cannot overflow 64 bits nor hit the INT32_MIN*INT32_MIN case.
// Followed by the same RoundingDivideByPOT. Falls back for shift > 0.
inline int32_t RequantOut(int32_t x, int32_t multiplier, int shift) {
  if (shift > 0 || shift < -31 || multiplier <= 0) {
    return MultiplyByQuantizedMultiplier(x, multiplier, shift);
  }
  const int exp = -shift;
  const int64_t ab = static_cast<int64_t>(x) * multiplier + (1ll << 30);
  const int32_t hi = static_cast<int32_t>(ab >> 31);
  const int32_t mask = static_cast<int32_t>((1u << exp) - 1u);
  const int32_t rem = hi & mask;
  const int32_t thr = (mask >> 1) + (hi < 0 ? 1 : 0);
  return (hi >> exp) + (rem > thr ? 1 : 0);
}

// Output stage of the int8 binary ops with every loop-invariant value held in
// a small struct, so the compiler can keep it in registers (the generic
// MultiplyByQuantizedMultiplier has too many branches to do that). Bit-exact
// with  clamp(MultiplyByQuantizedMultiplier(x, M, shift) + offset).
struct RqOut {
  int32_t M;
  int exp;
  int32_t mask;
  int32_t half;
  int32_t off, amin, amax;
  bool ok;
  explicit RqOut(const ArithmeticParams& p)
      : M(p.output_multiplier),
        exp(-p.output_shift),
        mask(0),
        half(0),
        off(p.output_offset),
        amin(p.quantized_activation_min),
        amax(p.quantized_activation_max),
        ok(p.output_shift <= 0 && p.output_shift >= -31 &&
           p.output_multiplier > 0) {
    if (ok) {
      mask = static_cast<int32_t>((1u << exp) - 1u);
      half = mask >> 1;
    }
  }
  inline int32_t raw(int32_t x) const {
    const int64_t ab = static_cast<int64_t>(x) * M + (1ll << 30);
    const int32_t hi = static_cast<int32_t>(ab >> 31);
    const int32_t rem = hi & mask;
    const int32_t thr = half + (hi < 0 ? 1 : 0);
    return (hi >> exp) + (rem > thr ? 1 : 0);
  }
  inline int8_t operator()(int32_t x) const {
    int32_t r = raw(x) + off;
    r = r < amin ? amin : r;
    r = r > amax ? amax : r;
    return static_cast<int8_t>(r);
  }
};

// Applies z = op(x, y) over a broadcast int8 binary op. Same visiting order
// and index triples as the reference BroadcastBinaryFunction4DSlow, but the
// innermost loop is specialised on the (0 or 1) inner strides.
template <typename Op>
inline void BroadcastApply4D(const RuntimeShape& input1_shape,
                             const RuntimeShape& input2_shape,
                             const RuntimeShape& output_shape,
                             const int8_t* in1, const int8_t* in2,
                             int8_t* out, const Op& op_in) {
  NdArrayDesc<4> desc1;
  NdArrayDesc<4> desc2;
  NdArrayDescsForElementwiseBroadcast(input1_shape, input2_shape, &desc1,
                                      &desc2);
  const RuntimeShape es = RuntimeShape::ExtendedShape(4, output_shape);
  const int n0 = es.Dims(0), n1 = es.Dims(1), n2 = es.Dims(2),
            n3 = es.Dims(3);
  const int s1c = desc1.strides[3];
  const int s2c = desc2.strides[3];
  int8_t* q = out;
  for (int b = 0; b < n0; ++b) {
    for (int y = 0; y < n1; ++y) {
      for (int x = 0; x < n2; ++x, q += n3) {
        const int8_t* p1 = in1 + b * desc1.strides[0] + y * desc1.strides[1] +
                           x * desc1.strides[2];
        const int8_t* p2 = in2 + b * desc2.strides[0] + y * desc2.strides[1] +
                           x * desc2.strides[2];
        const Op op = op_in;
        if (s1c == 1 && s2c == 1) {
          for (int c = 0; c < n3; ++c) q[c] = op(p1[c], p2[c]);
        } else if (s1c == 1 && s2c == 0) {
          const int8_t bv = *p2;
          for (int c = 0; c < n3; ++c) q[c] = op(p1[c], bv);
        } else if (s1c == 0 && s2c == 1) {
          const int8_t av = *p1;
          for (int c = 0; c < n3; ++c) q[c] = op(av, p2[c]);
        } else {
          for (int c = 0; c < n3; ++c) {
            q[c] = op(*p1, *p2);
            p1 += s1c;
            p2 += s2c;
          }
        }
      }
    }
  }
}

// Calls fn(out_index, in1_index, in2_index) for every output element, in
// row-major output order.
template <typename Fn>
inline void ForEachBroadcast4D(const RuntimeShape& input1_shape,
                               const RuntimeShape& input2_shape,
                               const RuntimeShape& output_shape, Fn fn) {
  NdArrayDesc<4> desc1;
  NdArrayDesc<4> desc2;
  NdArrayDescsForElementwiseBroadcast(input1_shape, input2_shape, &desc1,
                                      &desc2);
  const RuntimeShape es = RuntimeShape::ExtendedShape(4, output_shape);
  const int n0 = es.Dims(0), n1 = es.Dims(1), n2 = es.Dims(2),
            n3 = es.Dims(3);
  const int s1c = desc1.strides[3];
  const int s2c = desc2.strides[3];
  int o = 0;
  for (int b = 0; b < n0; ++b) {
    for (int y = 0; y < n1; ++y) {
      for (int x = 0; x < n2; ++x) {
        int i1 = b * desc1.strides[0] + y * desc1.strides[1] +
                 x * desc1.strides[2];
        int i2 = b * desc2.strides[0] + y * desc2.strides[1] +
                 x * desc2.strides[2];
        for (int c = 0; c < n3; ++c) {
          fn(o, i1, i2);
          ++o;
          i1 += s1c;
          i2 += s2c;
        }
      }
    }
  }
}

}  // namespace reference_integer_ops
}  // namespace tflite

#endif  // TENSORFLOW_LITE_KERNELS_INTERNAL_REFERENCE_INTEGER_OPS_FAST_BROADCAST_H_
