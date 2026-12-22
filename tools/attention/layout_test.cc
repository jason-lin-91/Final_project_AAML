// Isolate the layout from LUT math. Feed synthetic post-Softmax bytes, and
// compare the packed path with the original v1 dense BMM on all eight heads.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "attention_layout.h"
#include "attention_lut.h"
#include "tensorflow/lite/kernels/internal/reference/batch_matmul.h"
#if USE_NPU || !ATTENTION_AUDIT || !ATTENTION_LAYOUT || !ATTENTION_LUT
#error This diagnostic requires host software BMM, audit, layout and LUT
#endif

namespace attention {
void lut_row(int, const int8_t* scores, int8_t* out) {
  std::memcpy(out, scores, 125);
}
}  // namespace attention

namespace {
void Check(bool ok, const char* reason) {
  if (ok) return;
  std::fprintf(stderr, "LAYOUT_TEST FAIL %s\n", reason);
  std::abort();
}

enum Scenario { AllShared, OneByte, Permuted, Mixed, Dense };
void Run(Scenario scenario) {
  static int8_t weights[8 * 125 * 125], v[125 * 512], vt[512 * 125];
  static int8_t reference[8 * 125 * 64], actual[125 * 512 + 2];
  const int v_zero = scenario == Mixed ? -91 : 23;
  int expected_shared = 0;
  for (int h = 0; h < 8; ++h) {
    const bool same = scenario == AllShared || (scenario == Mixed && h % 2) ||
                      ((scenario == OneByte || scenario == Permuted) && h != 7);
    expected_shared += same;
    for (int r = 0; r < 125; ++r) {
      auto* w = weights + (h * 125 + r) * 125;
      std::memset(w, -128, 125);
      w[123] = -126;
      w[124] = -125;
      if (scenario == Dense) w[r] = -112;
      if (!same && r == 124) {
        if (scenario == OneByte) ++w[124];  // final byte of final row
        else std::swap(w[123], w[124]);     // same counts, different order
      }
    }
  }
  for (int i = 0; i < 512; ++i) {
    for (int r = 0; r < 125; ++r) {
      const int value = r == 123 ? -128 : r == 124 ? 127 : (i * 11 + r) % 256 - 128;
      vt[i * 125 + r] = v[r * 512 + i] = value;
    }
  }

  tflite::FullyConnectedParams p{};
  p.input_offset = 128;
  p.weights_offset = -v_zero;
  p.output_offset = -11;
  p.output_multiplier = 1 << 30;
  p.output_shift = -3;
  p.quantized_activation_min = -128;
  p.quantized_activation_max = 127;
  const int dims_vt[] = {1, 8, 64, 125}, dims_w[] = {1, 8, 125, 125};
  const int dims_y[] = {1, 8, 125, 64};
  tflite::reference_ops::BatchMatMul<int8_t, int32_t>(
      p, tflite::RuntimeShape(4, dims_vt), vt, tflite::RuntimeShape(4, dims_w),
      weights, tflite::RuntimeShape(4, dims_y), reference);
  if (scenario == OneByte || scenario == Permuted)
    Check(reference[7 * 125 * 64] != reference[999 * 64], "ineffective witness");

  attention::layout_scores(1, weights);
  Check(attention::layout_shared_heads() == expected_shared, "sharing decision");
  for (int i = 0; i < 1000; ++i) {
    auto* row = attention::layout_weights(i / 125, i % 125);
    Check(!std::memcmp(row, weights + i * 125, 125), "padded weights");
  }
  std::memset(weights, 0x53, sizeof weights);  // op23 lifetime ends
  Check(attention::layout_context(v, v_zero, p.output_offset, p.output_multiplier,
                                  p.output_shift), "software context");
  std::memset(v, 0x42, sizeof v);  // op28 may be recycled before op33
  std::memset(actual, 0x35, sizeof actual);
  attention::layout_finish(actual + 1);
  Check(actual[0] == 0x35 && actual[sizeof actual - 1] == 0x35, "canaries");
  for (int r = 0; r < 125; ++r) {
    for (int h = 0; h < 8; ++h) {
      Check(!std::memcmp(actual + 1 + 512 * r + 64 * h,
                         reference + (125 * h + r) * 64, 64), "merged result");
    }
  }
}
}  // namespace

int main() {
  Run(AllShared);
  Run(OneByte);
  Run(Permuted);
  Run(Mixed);
  Run(Dense);
  Run(AllShared);  // scratch and share flags must reset
  std::puts("LAYOUT_TEST shared=8,7,7,4,0,8 last_byte=ok permutation=ok "
            "weights=750000 context=384000 PASS");
}
