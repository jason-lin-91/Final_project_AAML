// Exact, opt-in subgraph specializations for the v1 course model. The
// interpreter still owns all tensors and invokes the same registrations.
// Nothing here needs a caller-maintained sample counter or graph hook.
#if TFLM_MODEL_ENABLED
#include "attention.h"

#if ATTENTION_FIXED || ATTENTION_LUT || ATTENTION_TAIL || ATTENTION_NORM
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <cstdio>
#if defined(__riscv)
#include "perf.h"
// The Makefile generates model_data.h as a dependency of the runner only.
// Match the C symbols without introducing a parallel-build header race.
extern "C" {
extern const uint8_t g_model[];
extern const int g_model_len;
}
#else
#include "model_data.h"
#endif
#include "attention_tail.h"
#if ATTENTION_FIXED || ATTENTION_LAYOUT
#include "tensorflow/lite/kernels/internal/common.h"
#include "tensorflow/lite/kernels/internal/quantization_util.h"
#include "tensorflow/lite/kernels/internal/reference/softmax.h"
#include "tensorflow/lite/kernels/kernel_util.h"
#include "tensorflow/lite/micro/kernels/mul.h"
#include "tensorflow/lite/micro/micro_context.h"
#endif
#if ATTENTION_LUT
#include "attention_lut.h"
#endif
#if ATTENTION_LAYOUT
#include "attention_layout.h"
#if ATTENTION_QK
#include "tensorflow/lite/c/builtin_op_data.h"
#endif
#endif
#if ATTENTION_NORM
#include "attention_norm.h"
#endif

namespace attention {
namespace {
constexpr int kTokens = 125, kWidth = 512, kFirstTensor = 150;
using Kernel = TfLiteStatus (*)(TfLiteContext*, TfLiteNode*);
#if defined(__riscv) && (ATTENTION_FIXED || ATTENTION_LUT || ATTENTION_NORM)
// Only the added preparation work, excluding the original kernel callbacks.
// The model check below pins the final registered operation (FC at index 356).
uint64_t prepare_cycles;
constexpr int kLastAdaptedOp = 356;
#endif

#if ATTENTION_AUDIT
bool active;
Path paths[358];
#define VISIT(path) paths[op] = path
#else
#define VISIT(path) ((void)0)
#endif

// Build/tests pin SHA-256. Check the actual embedded bytes at registration
// as well, so selecting another model defaults to the ordinary v1 kernels.
// This CRC detects accidental drift; it is not a security boundary.
bool pinned() {
  if (g_model_len != 42311176) return false;
  uint32_t table[256];
  for (unsigned i = 0; i < 256; ++i) {
    uint32_t x = i;
    for (int j = 0; j < 8; ++j) x = (x >> 1) ^ ((x & 1) ? 0xedb88320u : 0);
    table[i] = x;
  }
  uint32_t crc = ~0u;
  for (int i = 0; i < g_model_len; ++i)
    crc = (crc >> 8) ^ table[(crc ^ g_model[i]) & 255];
  return ~crc == 0x67b053ccu;
}

#if ATTENTION_FIXED || ATTENTION_LUT
bool mask_ok;  // refreshed by the actual mask producer on every Invoke
#endif

#if ATTENTION_FIXED || ATTENTION_LAYOUT
struct Pool {
#if ATTENTION_QK
  ScorePlan score;
  bool bounded;
#endif
  bool ready;
  int v_zero, out_zero, factor, shift;
  int32_t multiplier;
};
Pool pools[8];
bool uniform_layer(int layer) { return layer != 1 && layer != 4; }
#if ATTENTION_FIXED
// Owned storage across kernels. The arena can recycle V as soon as its
// original consumers finish, even if those consumers have become no-ops.
int8_t pooled[kWidth];
int32_t sums[kWidth];

bool constant_score(const tflite::OpDataMul& d) {
  const int rhs = 127 - d.input2_zero_point;  // pinned scalar tensor 138
  for (int x = -128; x <= 127; ++x) {
    int scaled = tflite::MultiplyByQuantizedMultiplier(
        (x - d.input1_zero_point) * rhs, d.output_multiplier, d.output_shift);
    int y = std::max(d.output_activation_min,
        std::min(d.output_activation_max, scaled + d.output_zero_point));
    if (y != 127) return false;
  }
  return true;
}
#endif

void prepare_pool(TfLiteContext* ctx, TfLiteNode* node, int op) {
  if (op < 17 || op > 352) return;
  const int layer = (op - 17) / 42, local = op - 42 * layer;
  Pool& p = pools[layer];
  if (!uniform_layer(layer)) {
#if ATTENTION_LAYOUT
#if ATTENTION_QK
    if (local == 23) {
      // Use BMM1's exact scale product, not BMM2's parameters.
      auto& plan = p.score;
      plan = ScorePlan{};
      auto* m = tflite::GetMicroContext(ctx);
      auto* q = m->AllocateTempInputTensor(node, 0);
      auto* k = m->AllocateTempInputTensor(node, 1);
      auto* y = m->AllocateTempOutputTensor(node, 0);
      double real = 0;
      const auto* bmm = static_cast<const TfLiteBatchMatMulParams*>(node->builtin_data);
      if (q && k && y && bmm && !bmm->adj_x && bmm->adj_y &&
          q->type == kTfLiteInt8 && k->type == kTfLiteInt8 && y->type == kTfLiteInt8 &&
          q->bytes == 64000 && k->bytes == 64000 && y->bytes == 125000 &&
          node->inputs->data[0] == 149+op && node->inputs->data[1] == 146+op &&
          tflite::GetQuantizedConvolutionMultipler(ctx, q, k, y, &real) == kTfLiteOk) {
        plan.q_zero = q->params.zero_point;
        plan.k_zero = k->params.zero_point;
        plan.out_zero = y->params.zero_point;
        tflite::QuantizeMultiplier(real, &plan.multiplier, &plan.shift);
      }
      if (y) m->DeallocateTempTfLiteTensor(y);
      if (k) m->DeallocateTempTfLiteTensor(k);
      if (q) m->DeallocateTempTfLiteTensor(q);
    }
#endif
    if (local == 31) {
      p.ready = lut_ready(layer);
#if ATTENTION_QK
      p.score.ready = p.ready && layout_score_plan(layer, p.score);
#endif
    }
#else
    return;
#endif
  }
#if ATTENTION_FIXED
  else if (local == 24) {
    p.ready = node->user_data && constant_score(
        *static_cast<const tflite::OpDataMul*>(node->user_data));
  } else if (local == 27 && p.ready) {
    // The two adds are constant across a row when mask_ok holds. The
    // integer Softmax only uses differences from the row maximum.
    int8_t in[kTokens] = {}, out[kTokens];
    const tflite::RuntimeShape shape(1, kTokens);
    tflite::reference_ops::Softmax(
        *static_cast<const tflite::SoftmaxParams*>(node->user_data),
        shape, in, shape, out);
    for (int8_t x : out) p.ready &= x == -126;
  }
#endif
  if (local == 31 && p.ready) {
    // Recreate BMM2's exact multiplier (including the float product)
    // through the same TFLM helpers. No private OpData layout dependency.
    auto* m = tflite::GetMicroContext(ctx);
    auto* a = m->AllocateTempInputTensor(node, 0);
    auto* b = m->AllocateTempInputTensor(node, 1);
    auto* y = m->AllocateTempOutputTensor(node, 0);
    double real = 0;
    p.ready = a && b && y && a->params.zero_point == -128 &&
        tflite::GetQuantizedConvolutionMultipler(ctx, a, b, y, &real) == kTfLiteOk;
    if (p.ready) {
      p.factor = -126 - a->params.zero_point;
      p.v_zero = b->params.zero_point;
      p.out_zero = y->params.zero_point;
      tflite::QuantizeMultiplier(real, &p.multiplier, &p.shift);
    }
    if (y) m->DeallocateTempTfLiteTensor(y);
    if (b) m->DeallocateTempTfLiteTensor(b);
    if (a) m->DeallocateTempTfLiteTensor(a);
  }
}

#if ATTENTION_FIXED
void reduce_v(const int8_t* v, const Pool& p) {
  // All heads have the same 125 coefficients, each equal to 2 after
  // subtracting the probability zero point. Keep V's original rounding.
  std::fill_n(sums, kWidth, -kTokens * p.v_zero);
  for (int row = 0; row < kTokens; ++row, v += kWidth)
    for (int j = 0; j < kWidth; ++j) sums[j] += v[j];
  for (int j = 0; j < kWidth; ++j) {
    const int scaled = tflite::MultiplyByQuantizedMultiplier(
        p.factor * sums[j], p.multiplier, p.shift);
    pooled[j] = std::max(-128, std::min(127, scaled + p.out_zero));
  }
}
#endif
#endif

#if ATTENTION_LUT && !ATTENTION_LAYOUT
// Op 23's lifetime ends at op 24. Retain computed weights outside the
// interpreter arena until op 27 owns its output. The two layers share it.
int8_t weights[8 * kTokens * kTokens];
#endif

TfLiteStatus execute(TfLiteContext* ctx, TfLiteNode* node, Kernel original) {
  const int id = node->outputs->data[0];
  const int op = id - kFirstTensor;
  VISIT(Original);
#if ATTENTION_TAIL
  if (op >= 328 && op <= 352) {
    VISIT(FirstRow);
    return first_row(ctx, node, original);
  }
#endif
#if ATTENTION_NORM
  // Both inputs are live at the first ADD. Keep intermediate values private
  // until the final ADD owns its output.
  const int step = norm_step(op);
  if (step >= 0) {
    if (step == 10) {
      VISIT(NormEnd);
      norm_finish(ctx->GetEvalTensor(ctx, id)->data.int8);
    } else {
      VISIT(NormStep);
      if (step == 0) {
        bool shared = false;
#if ATTENTION_FIXED
        // Embedding inputs both vary by row. Only a pooled projection can repeat.
        if (op >= 35 && (op - 35) % 42 == 0) {
          const int l = (op - 35) / 42;
          shared = mask_ok && uniform_layer(l) && pools[l].ready;
        }
#endif
        norm_start(ctx, node, op, shared);
      }
    }
    return kTfLiteOk;
  }
#endif
#if ATTENTION_FIXED || ATTENTION_LUT
  if (op == 4) {
    const auto status = original(ctx, node);
    mask_ok = false;
    if (status != kTfLiteOk) return status;
    const auto* mask = ctx->GetEvalTensor(ctx, id)->data.int8;
    mask_ok = std::all_of(mask, mask + kTokens, [](int8_t x) { return x == 127; });
    return kTfLiteOk;
  }
  if (!mask_ok || op < 17 || op > 352) return original(ctx, node);
  const int layer = (op - 17) / 42, local = op - 42 * layer;
#if ATTENTION_FIXED
  if (uniform_layer(layer) && pools[layer].ready) {
    if ((local >= 17 && local <= 27) || (local >= 29 && local <= 32)) {
      VISIT(Removed);
      return kTfLiteOk;
    }
    if (local == 28) {
      VISIT(ReduceV);
      const auto status = original(ctx, node);  // v1 still projects all V rows
      if (status == kTfLiteOk)
        reduce_v(ctx->GetEvalTensor(ctx, id)->data.int8, pools[layer]);
      return status;
    }
    if (local == 33) {
      VISIT(FirstRow);
      std::memcpy(ctx->GetEvalTensor(ctx, id)->data.int8, pooled, kWidth);
      return kTfLiteOk;
    }
    if (local == 34) {
#if ATTENTION_NORM
      if (norm_step(op + 1) == 0) {
        VISIT(FirstRow);
        return first_row(ctx, node, original);
      }
#endif
      VISIT(Broadcast);
      auto status = first_row(ctx, node, original);
      if (status != kTfLiteOk) return status;
      auto* output = ctx->GetEvalTensor(ctx, id)->data.int8;
      for (int i = 1; i < kTokens; ++i)
        std::memcpy(output + kWidth * i, output, kWidth);
      return kTfLiteOk;  // remaining residuals are position dependent
    }
  }
#endif
#if ATTENTION_LAYOUT
#if ATTENTION_QK
  if (!uniform_layer(layer) && local == 23) {
    Pool& p = pools[layer];
    p.bounded = false;
    if (p.ready && p.score.ready) {
      const auto* q = ctx->GetEvalTensor(ctx, node->inputs->data[0])->data.int8;
      const auto* k = ctx->GetEvalTensor(ctx, node->inputs->data[1])->data.int8;
      const auto result = layout_bounded(layer, p.score, q, k);
      if (result == ScoreResult::Error) return kTfLiteError;
      if (result == ScoreResult::Computed) {
        VISIT(BoundedScores);
        p.bounded = true;
        return kTfLiteOk;
      }
    }
  }
#endif
  if (!uniform_layer(layer) && pools[layer].ready && local >= 24 && local <= 33) {
    if (local == 24) {
      VISIT(Lookup);
#if ATTENTION_QK
      if (pools[layer].bounded) return kTfLiteOk;
#endif
      layout_scores(layer, ctx->GetEvalTensor(ctx, node->inputs->data[0])->data.int8);
    } else if (local == 27) {
      VISIT(PackedWeights);
    } else if (local == 28) {
      VISIT(MixV);
      auto status = original(ctx, node);
      if (status != kTfLiteOk) return status;
      const Pool& p = pools[layer];
      if (!layout_context(ctx->GetEvalTensor(ctx, id)->data.int8,
                          p.v_zero, p.out_zero, p.multiplier, p.shift))
        return kTfLiteError;
    } else if (local == 33) {
      VISIT(MergeHeads);
      layout_finish(ctx->GetEvalTensor(ctx, id)->data.int8);
    } else {
      VISIT(Removed);
    }
    return kTfLiteOk;
  }
#elif ATTENTION_LUT
  if (local >= 24 && local <= 27 && lut_ready(layer)) {
    if (local == 24) {
      VISIT(Lookup);
      const auto* scores = ctx->GetEvalTensor(ctx, node->inputs->data[0])->data.int8;
      for (int row = 0; row < 8 * kTokens; ++row)
        lut_row(layer, scores + row * kTokens, weights + row * kTokens);
    } else if (local == 27) {
      VISIT(CopyWeights);
      std::memcpy(ctx->GetEvalTensor(ctx, id)->data.int8, weights, sizeof weights);
    } else {
      VISIT(Removed);
    }
    return kTfLiteOk;
  }
#endif
#endif
  return original(ctx, node);
}

// The project registers one implementation per builtin. Keep its Init,
// Free and Prepare callbacks, including the original scratch allocation.
template <tflite::BuiltinOperator Code>
struct Adapter {
  static Kernel prepare, invoke;
  static TfLiteStatus setup(TfLiteContext* ctx, TfLiteNode* node) {
    auto status = prepare ? prepare(ctx, node) : kTfLiteOk;
    if (status != kTfLiteOk) return status;
#if ATTENTION_FIXED || ATTENTION_LUT || ATTENTION_NORM
    const int op = node->outputs->data[0] - kFirstTensor;
#if defined(__riscv)
    const uint64_t start = perf_get_mcycle64();
#endif
#endif
#if ATTENTION_NORM
    norm_prepare(ctx, node, op);
#endif
#if ATTENTION_FIXED || ATTENTION_LAYOUT
    prepare_pool(ctx, node, op);
#endif
#if ATTENTION_LUT
    lut_prepare(op, node);
#endif
#if defined(__riscv) && (ATTENTION_FIXED || ATTENTION_LUT || ATTENTION_NORM)
    prepare_cycles += perf_get_mcycle64() - start;
    if (op == kLastAdaptedOp) {
      std::printf("[attention] extra_prepare_cycles=");
      perf_print_cycles(prepare_cycles);
      std::putchar('\n');
    }
#endif
    return kTfLiteOk;
  }
  static TfLiteStatus call(TfLiteContext* ctx, TfLiteNode* node) {
    return execute(ctx, node, invoke);
  }
  static void attach(ProjectOpResolver* r) {
    // FindOp returns a const view of the resolver's mutable local copy.
    auto* entry = const_cast<TfLiteRegistration*>(r->FindOp(Code));
    prepare = entry->prepare;
    invoke = entry->invoke;
#if ATTENTION_FIXED || ATTENTION_LUT || ATTENTION_NORM
    entry->prepare = setup;
#endif
    entry->invoke = call;
  }
};
template <tflite::BuiltinOperator Code> Kernel Adapter<Code>::prepare;
template <tflite::BuiltinOperator Code> Kernel Adapter<Code>::invoke;
}  // namespace

void install(ProjectOpResolver* resolver) {
#if ATTENTION_AUDIT
  active = false;
#endif
#if defined(__riscv)
  const uint64_t start = perf_get_mcycle64();
#endif
  const bool matches = pinned();
#if defined(__riscv)
  const uint64_t check_cycles = perf_get_mcycle64() - start;
  std::printf("[attention] model_check_cycles=");
  perf_print_cycles(check_cycles);
  std::putchar('\n');
#endif
  if (!matches) {
    std::puts("[attention] model mismatch; using ordinary kernels");
    return;
  }
#if defined(__riscv) && (ATTENTION_FIXED || ATTENTION_LUT || ATTENTION_NORM)
  prepare_cycles = 0;
#endif
#if ATTENTION_AUDIT
  active = true;
#endif
#if ATTENTION_FIXED || ATTENTION_LUT
  mask_ok = false;
#endif
#if ATTENTION_FIXED || ATTENTION_LAYOUT
  std::fill_n(pools, 8, Pool{});
#endif
  Adapter<tflite::BuiltinOperator_FULLY_CONNECTED>::attach(resolver);
  Adapter<tflite::BuiltinOperator_RESHAPE>::attach(resolver);
  Adapter<tflite::BuiltinOperator_TRANSPOSE>::attach(resolver);
  Adapter<tflite::BuiltinOperator_BATCH_MATMUL>::attach(resolver);
  Adapter<tflite::BuiltinOperator_MUL>::attach(resolver);
  Adapter<tflite::BuiltinOperator_ADD>::attach(resolver);
  Adapter<tflite::BuiltinOperator_SOFTMAX>::attach(resolver);
  Adapter<tflite::BuiltinOperator_MEAN>::attach(resolver);
  Adapter<tflite::BuiltinOperator_RSQRT>::attach(resolver);
  Adapter<tflite::BuiltinOperator_SUB>::attach(resolver);
  Adapter<tflite::BuiltinOperator_SQUARED_DIFFERENCE>::attach(resolver);
}

#if ATTENTION_AUDIT
bool installed() { return active; }
Path observed(int op) { return active ? paths[op] : Original; }
#endif
}  // namespace attention
#elif ATTENTION_AUDIT
namespace attention {
bool installed() { return false; }
Path observed(int) { return Original; }
}  // namespace attention
#endif
#endif  // TFLM_MODEL_ENABLED
