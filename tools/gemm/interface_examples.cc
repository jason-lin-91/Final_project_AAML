// Two handoff examples for discussing layout and arithmetic. Not an NPU model.
// Each B row is one output channel after any required transpose.
#include <cassert>
#include <cstdio>

#include "tensorflow/lite/kernels/internal/reference/batch_matmul.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/fully_connected.h"

namespace {
template <typename T, size_t N>
void Print(const char* key, const T (&a)[N], bool last = false) {
  printf("    \"%s\": [", key);
  for (size_t i = 0; i < N; ++i) printf("%s%d", i ? ", " : "", int(a[i]));
  printf("]%s\n", last ? "" : ",");
}

void Example(bool fc) {
  using namespace tflite;
  constexpr int m = 2, n = 3, k = 5;
  const int8_t a[m * k] = {-3, 4, -8, 5, 1, 2, 0, 7, -1, -5};
  const int8_t b[n * k] = {1, 2, 3, 4, 5, -6, 1, 3, -3, 2, 8, -2, 0, 4, -7};
  const int32_t bias[n] = {3, -7, 12};
  int8_t y[m * n] = {};
  FullyConnectedParams p{};
  p.input_offset = 3;
  p.weights_offset = fc ? 0 : -2;
  p.output_multiplier = 1073741824;
  p.output_shift = -1;
  p.output_offset = -2;
  p.quantized_activation_min = -10;
  p.quantized_activation_max = 12;
  const int32_t a_dims[] = {m, k}, b_dims[] = {n, k}, out_dims[] = {m, n};
  if (fc) {
    const int32_t bias_dims[] = {n};
    reference_integer_ops::FullyConnected(
        p, RuntimeShape(2, a_dims), a, RuntimeShape(2, b_dims), b,
        RuntimeShape(1, bias_dims), bias, RuntimeShape(2, out_dims), y);
  } else {
    // The course patch passes B first and describes A as [K,M].
    const int32_t rhs_dims[] = {k, m};
    reference_ops::BatchMatMul<int8_t, int32_t>(
        p, RuntimeShape(2, b_dims), b, RuntimeShape(2, rhs_dims), a,
        RuntimeShape(2, out_dims), y);
  }

  int32_t first[m * n] = {}, dot[m * n] = {}, acc[m * n] = {};
  for (int i = 0; i < m; ++i) {
    for (int j = 0; j < n; ++j) {
      int idx = i * n + j;
      for (int h = 0; h < k; ++h) {
        dot[idx] += (a[i * k + h] + p.input_offset) *
                    (b[j * k + h] + p.weights_offset);
        if (h == 3) first[idx] = dot[idx];
      }
      acc[idx] = dot[idx] + (fc ? bias[j] : 0);
      int32_t q = MultiplyByQuantizedMultiplier(acc[idx], p.output_multiplier,
                                                p.output_shift) + p.output_offset;
      assert(std::clamp(q, p.quantized_activation_min, p.quantized_activation_max) == y[idx]);
    }
  }
  printf("  {\n    \"op\": \"%s\", \"M\": %d, \"N\": %d, \"K\": %d,\n",
         fc ? "FC" : "BMM_single_head", m, n, k);
  Print("A_row_major_MK", a);
  Print("B_row_major_NK", b);
  printf("    \"zA\": %d, \"zB\": %d, \"zY\": %d,\n",
         -p.input_offset, -p.weights_offset, p.output_offset);
  if (fc) Print("bias", bias);
  else puts("    \"bias\": null,");
  printf("    \"multiplier\": %d, \"shift\": %d, \"clamp\": [%d, %d],\n",
         p.output_multiplier, p.output_shift, p.quantized_activation_min, p.quantized_activation_max);
  Print("partial_after_first_4", first);
  Print("dot_before_bias_i32", dot);
  Print("acc_after_bias_i32", acc);
  Print("reference_Y_row_major_MN_i8", y, true);
  printf("  }%s\n", fc ? "," : "");
}
}  // namespace

int main() {
  puts("[");
  Example(true);
  Example(false);
  puts("]");
}
