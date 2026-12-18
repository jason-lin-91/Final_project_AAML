#if TFLM_MODEL_ENABLED && ATTENTION_LAYOUT && ATTENTION_LUT
#include "attention_layout.h"

#include <algorithm>
#include <cstring>
#include "attention_lut.h"
#ifndef USE_NPU
#define USE_NPU 1  // same default as the v1 BMM kernel
#endif
#if USE_NPU
#include "npu_isa.h"
#else
#include "tensorflow/lite/kernels/internal/common.h"
#endif

namespace attention {
namespace {
constexpr int kHeads = 8, kTokens = 125, kCols = 64, kPitch = 128;
constexpr int kWidth = kHeads * kCols;
constexpr int kA = kTokens * kPitch, kC = kTokens * kCols;

// A_h starts at kC + h*kA. C_h ends at (h+1)*kC, before or exactly
// at A_h. A slot is reused only after synchronous completion of its job.
// Tight C rows also avoid cache maintenance across the other seven heads.
static_assert(kC <= kA && kA % 32 == 0 && kC % 32 == 0, "v1 cache ranges");
alignas(32) int8_t scratch[kC + kHeads * kA];
alignas(32) int8_t packed_v[kCols * kPitch];
bool shared[kHeads];

int8_t* Weights(int h) { return scratch + kC + h * kA; }
int8_t* Result(int h) { return scratch + h * kC; }
}  // namespace

void layout_scores(int layer, const int8_t* scores) {
  for (int h = 0; h < kHeads; ++h) {
    auto* first = Weights(h);
    shared[h] = true;
    for (int r = 0; r < kTokens; ++r, scores += kTokens) {
      auto* row = first + r * kPitch;
      lut_row(layer, scores, row);
      // Compare ordered bytes after Softmax, not the score histogram.
      if (r && shared[h] && std::memcmp(row, first, kTokens)) shared[h] = false;
    }
  }
}

bool layout_context(const int8_t* v, int v_zero, int out_zero,
                    int32_t multiplier, int shift) {
  for (int h = 0; h < kHeads; ++h) {
    // One pass combines splitting heads, transposing V and padding.
    // Only K=125 values participate. The three pitch bytes are unused.
    for (int r = 0; r < kTokens; ++r) {
      const int8_t* row = v + r * kWidth + h * kCols;
      for (int j = 0; j < kCols; ++j) packed_v[j * kPitch + r] = row[j];
    }
    const int rows = shared[h] ? 1 : kTokens;
    const int8_t* a = Weights(h);
    int8_t* c = Result(h);
#if USE_NPU
    // v1 stores A in blocks of 8 rows, rounding K to whole words. The
    // usual 64 KiB fits a whole head. Keep each WAIT visible even with a
    // smaller CAP because another START can clear the previous error.
    static_assert(kTokens <= 128 && kPitch == (kTokens + 3) / 4 * 4,
                  "v1 command and A buffer dimensions");
    const int chunk = (npu_cap() / (8 * kPitch)) * 8;
    if (!chunk) return false;
    for (int r = 0; r < rows; r += chunk) {
      npu_gemm_chunk(a + r * kPitch, kPitch, packed_v, kPitch,
                     c + r * kCols, kCols, nullptr, std::min(chunk, rows - r),
                     kCols, kTokens, 128, -v_zero, multiplier, shift,
                     out_zero, -128, 127, NPU_CTRL_BMM);
      // WAIT returns cycles. STATUS gives busy[0], align/dim/AXI[8:10].
      if (npu_status() & 0x701u) return false;
    }
#else
    for (int r = 0; r < rows; ++r) {
      for (int j = 0; j < kCols; ++j) {
        int32_t sum = 0;
        for (int k = 0; k < kTokens; ++k)
          sum += (a[r * kPitch + k] + 128) * (packed_v[j * kPitch + k] - v_zero);
        const int scaled =
            tflite::MultiplyByQuantizedMultiplier(sum, multiplier, shift);
        c[r * kCols + j] = std::max(-128, std::min(127, scaled + out_zero));
      }
    }
#endif
  }
  return true;
}

void layout_finish(int8_t* output) {
  // Write directly to the final op's live output. The source tensors could
  // already have been recycled. No intermediate broadcast or transpose.
  for (int r = 0; r < kTokens; ++r) {
    for (int h = 0; h < kHeads; ++h, output += kCols)
      std::memcpy(output, Result(h) + (shared[h] ? 0 : r * kCols), kCols);
  }
}

int layout_shared_heads() {
  return std::count(shared, shared + kHeads, true);
}

#if ATTENTION_AUDIT
const int8_t* layout_weights(int head, int row) {
  return Weights(head) + row * kPitch;
}
#endif
}  // namespace attention
#endif  // TFLM_MODEL_ENABLED && ATTENTION_LAYOUT && ATTENTION_LUT
