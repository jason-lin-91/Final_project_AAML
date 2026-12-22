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
