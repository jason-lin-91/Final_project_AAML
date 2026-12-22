#if TFLM_MODEL_ENABLED && ATTENTION_LAYOUT && ATTENTION_LUT
#include "attention_layout.h"

#include <algorithm>
#include <cstring>
#include "attention_lut.h"
#if ATTENTION_QK
#include "attention_bound.h"
#include "tensorflow/lite/kernels/internal/common.h"
#endif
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

#if ATTENTION_QK
namespace {
int8_t score_code(const ScorePlan& p, int32_t dot) {
  const int v = tflite::MultiplyByQuantizedMultiplier(dot, p.multiplier, p.shift)
              + p.out_zero;
  return std::max(-128, std::min(127, v));
}
#if ATTENTION_AUDIT
int8_t raw_scores[kHeads][kTokens][kTokens];
bool raw_valid[kHeads][kTokens];
int current_radius;
#endif
}  // namespace

bool layout_score_plan(int layer, ScorePlan& p) {
  if (!lut_ready(layer) || p.multiplier <= 0 || p.shift > 0 || p.shift < -31 ||
      p.out_zero != int8_t(p.out_zero) || p.q_zero != int8_t(p.q_zero) ||
      p.k_zero != int8_t(p.k_zero)) return false;
  // Verify the LUT class containing the zero dot product is contiguous.
  const auto zero = score_code(p, 0);
  int first = 128, last = -129, count = 0;
  for (int i = -128; i <= 127; ++i) {
    if (!lut_same_class(layer, i, zero)) continue;
    first = std::min(first, i);
    last = i;
    ++count;
  }
  if (last - first + 1 != count) return false;
  p.radius = bound::radius([&](int d) {
    return lut_same_class(layer, score_code(p, d), zero);
  });
  int8_t scores[kTokens], row[kTokens];
  std::fill_n(scores, kTokens, zero);
  lut_row(layer, scores, row);
  p.probability = row[0];
  return std::all_of(row, row+kTokens, [&](int8_t x) { return x == p.probability; });
}

ScoreResult layout_bounded(int layer, const ScorePlan& p,
                           const int8_t* q, const int8_t* k) {
  static_assert(kCols == bound::kDim && kTokens*kCols <= sizeof(packed_v),
                "row packing workspace");
  if (!p.ready || !q || !k) return ScoreResult::Original;
#if USE_NPU
  if ((reinterpret_cast<uintptr_t>(q) | reinterpret_cast<uintptr_t>(k)) & 3u ||
      npu_cap() < 128*kCols) return ScoreResult::Original;
#endif
#if ATTENTION_AUDIT
  current_radius = p.radius;
#endif
  for (int h = 0; h < kHeads; ++h, q += kC, k += kC) {
    uint32_t max_key = 0;
    for (int r = 0; r < kTokens; ++r)
      max_key = std::max(max_key, bound::squared(k + r*kCols, p.k_zero));
    bool omit[kTokens];
    int rows = 0;
    for (int r = 0; r < kTokens; ++r) {
      omit[r] = bound::uniform(bound::squared(q + r*kCols, p.q_zero), max_key, p.radius);
      rows += !omit[r];
#if ATTENTION_AUDIT
      raw_valid[h][r] = !omit[r];
#endif
    }
    auto* first = Weights(h);
    shared[h] = true;
    if (!rows) {
      std::fill_n(first, kTokens, p.probability);
      continue;
    }
    // This workspace is idle until the next V projection.
    const auto* a = q;
    if (rows < kTokens) {
      int i = 0;
      for (int r = 0; r < kTokens; ++r)
        if (!omit[r]) std::memcpy(packed_v + i++*kCols, q + r*kCols, kCols);
      a = packed_v;
    }
    // Store compact scores at the end of this head's slot. During expansion
    // dst <= src, since skipped rows so far <= the number of omitted rows.
    // lut_row permits exact alias. All C destinations are line-aligned.
    int8_t* src = first + (kTokens - rows)*kPitch;
#if USE_NPU
    npu_gemm_chunk(a, kCols, k, kCols, src, kPitch, nullptr, rows, kTokens,
                   kCols, -p.q_zero, -p.k_zero, p.multiplier, p.shift,
                   p.out_zero, -128, 127, NPU_CTRL_BMM);
    if (npu_status() & 0x701u) return ScoreResult::Error;
#else
    for (int i = 0; i < rows; ++i) {
      for (int j = 0; j < kTokens; ++j) {
        int dot = 0;
        for (int c = 0; c < kCols; ++c)
          dot += (a[i*kCols+c]-p.q_zero) * (k[j*kCols+c]-p.k_zero);
        src[i*kPitch+j] = score_code(p, dot);
      }
    }
#endif
    for (int r = 0; r < kTokens; ++r) {
      int8_t* dst = first + r*kPitch;
      if (omit[r]) {
        std::fill_n(dst, kTokens, p.probability);
      } else {
#if ATTENTION_AUDIT
        std::memcpy(raw_scores[h][r], src, kTokens);
#endif
        lut_row(layer, src, dst);
        src += kPitch;
      }
      if (r && shared[h] && std::memcmp(dst, first, kTokens)) shared[h] = false;
    }
  }
  return ScoreResult::Computed;
}

#if ATTENTION_AUDIT
const int8_t* layout_raw_score(int h, int r) {
  return raw_valid[h][r] ? raw_scores[h][r] : nullptr;
}
int layout_radius() { return current_radius; }
#endif
#endif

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
  return Weights(head) + (shared[head] ? 0 : row * kPitch);
}
#endif
}  // namespace attention
#endif  // TFLM_MODEL_ENABLED && ATTENTION_LAYOUT && ATTENTION_LUT
