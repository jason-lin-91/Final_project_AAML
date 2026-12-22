// Fuse each 11-op residual/normalization chain into three scans of each row.
// All original int8 rounding boundaries remain, including the two means.
#if TFLM_MODEL_ENABLED && ATTENTION_NORM
#include "attention_norm.h"
#if ATTENTION_CFU
#if !ATTENTION_TABLE
#error "The packed path requires ATTENTION_TABLE"
#endif
#include "attention_packed.h"
#if ATTENTION_PACK_SUM || ATTENTION_NORM_STATS
#include "attention_sum.h"
#endif
#endif

#include <algorithm>
#if ATTENTION_AUDIT && ATTENTION_CFU && ATTENTION_NORM_STATS
#include <cassert>
#endif
#include <cstring>
#include "tensorflow/lite/kernels/internal/common.h"
#include "tensorflow/lite/kernels/internal/cppmath.h"
#include "tensorflow/lite/micro/kernels/add.h"
#include "tensorflow/lite/micro/kernels/micro_ops.h"
#include "tensorflow/lite/micro/kernels/mul.h"
#include "tensorflow/lite/micro/kernels/reduce.h"
#include "tensorflow/lite/micro/kernels/sub.h"
#include "tensorflow/lite/micro/micro_context.h"

namespace attention {
namespace {
constexpr int kRows = 125, kWidth = 512, kItems = kRows * kWidth;
#if ATTENTION_EMBED
constexpr int kEmbeddingChains = 1;
#else
constexpr int kEmbeddingChains = 0;
#endif
#if ATTENTION_TAIL
constexpr int kChains = 14 + kEmbeddingChains;
#else
constexpr int kChains = 16 + kEmbeddingChains;
#endif
// The pinned embedding adds 137 adjacent-row runs to at most 325.
// The pool is bounded. Prepare declines a chain that doesn't fit.
constexpr int kSquareCapacity = 352 + 160 * kEmbeddingChains;
alignas(4) int8_t squares[kSquareCapacity][256];
int square_count;
#if ATTENTION_CFU
// At most 125 distinct keys for the current chain. A stale slot index is
// never used without a fresh full-key match in the current invocation.
static uint8_t slot_for[65536];
struct alignas(32) Coefficients {
  uint32_t gain[kWidth/4], offset[kWidth/4];
#if ATTENTION_AUDIT
  uint32_t center[kWidth/4];
#endif
};
static Coefficients coefficients[kRows];
#endif
alignas(32) int8_t staged[kItems];  // output isn't live in the arena at step 0

#if ATTENTION_AUDIT
unsigned path_count[3];
unsigned aligned_rows, coefficient_hits;
#if ATTENTION_CFU && ATTENTION_NORM_STATS
unsigned stats_rows, table_loads;
#endif
int8_t observed_rows[10][kItems];
#define SAVE(step, index, byte) observed_rows[step][index] = (byte)
#else
#define SAVE(step, index, byte) ((void)0)
#endif

#if ATTENTION_CFU && ATTENTION_NORM_STATS
// Capture the already requantized residual in the CFU as well as in x.
// The CPU still computes mu before selecting a squared-difference table.
int capture_residual(const int8_t* lhs, const int8_t* rhs, int8_t* x) {
  static_assert(kWidth == 512, "the CFU holds one 512-byte residual row");
  const auto* left = static_cast<const int8_t*>(__builtin_assume_aligned(lhs, 4));
  const auto* right = static_cast<const int8_t*>(__builtin_assume_aligned(rhs, 4));
  auto* out = static_cast<int8_t*>(__builtin_assume_aligned(x, 4));
  packed::issue<7>(0, 0);
  for (int i = 0; i < kWidth; i += 4) {
    const auto w = packed::issue<12>(packed::load(left+i), packed::load(right+i));
    packed::store(out+i, w);
  }
  return int32_t(packed::issue<13>(0, 0));
}

// The hardware holds 16 tables, tagged here with full per-interpreter IDs.
// Each norm_start creates fresh tags, even if the preceding call used
// exactly the same means. A miss always writes the entire selected table.
struct SquareCache {
  int tags[16];
  SquareCache() { std::fill_n(tags, 16, -1); }

  int sum(int id) {
    const int slot = id & 15;
    if (tags[slot] != id) {
      const auto* p = static_cast<const int8_t*>(__builtin_assume_aligned(squares[id], 4));
      packed::issue<5>(slot, 0);
      for (int i = 0; i < 256; i += 8)
        packed::issue<6>(packed::load(p+i), packed::load(p+i+4));
      tags[slot] = id;
#if ATTENTION_AUDIT
      ++table_loads;
#endif
    }
    return int32_t(packed::issue<14>(slot, 0));
  }
};
#endif

// The int8 ADD and SUB kernels rescale each input independently before
// combining them. Cache both contributions, preserving the final requant.
struct Sum {
  int32_t a[256], b[256], multiplier;
  int shift;
  // RV32 GCC defines int32_t as long. Match the kernel accumulator type
  // so std::min/max use the same type on the Mac and the board.
  int32_t zero, lo, hi;

  template<class Data>
  void prepare(const Data& d, int sign = 1) {
    for (int i = 0; i < 256; ++i) {
      const int x = i - 128;
      a[i] = tflite::MultiplyByQuantizedMultiplierSmallerThanOneExp(
          (x + d.input1_offset) * (1 << d.left_shift), d.input1_multiplier,
          d.input1_shift);
      b[i] = sign * tflite::MultiplyByQuantizedMultiplierSmallerThanOneExp(
          (x + d.input2_offset) * (1 << d.left_shift), d.input2_multiplier,
          d.input2_shift);
    }
    multiplier = d.output_multiplier;
    shift = d.output_shift;
    zero = d.output_offset;
    lo = d.output_activation_min;
    hi = d.output_activation_max;
  }

  int8_t operator()(int8_t x, int8_t y) const {
    const int32_t v = tflite::MultiplyByQuantizedMultiplierSmallerThanOneExp(
        a[x + 128] + b[y + 128], multiplier, shift);
    return std::max(lo, std::min(hi, v + zero));
  }
};

struct Mean {
  bool same;
  float scale, bias;
  int zero;

  void prepare(const tflite::OpDataReduce& d) {
    same = d.input_scale == d.output_scale && d.input_zp == d.output_zp;
    scale = d.input_scale / d.output_scale;
    bias = -d.input_zp * scale;
    zero = d.output_zp;
  }

  int8_t operator()(int total) const {
    // Follow EvalIntegerMean's two branches in reduce_common.cc and
    // QuantizedMeanOrSum in reference/reduce.h, including truncation when
    // quantization is unchanged. 512 signed bytes sum safely in int32.
    if (same) return total / kWidth;
    const float mean = static_cast<float>(total) / kWidth;
    // The course reference rounds the product to float before adding bias.
    // Enforce this even if only this file is compiled with FMA contraction.
    const volatile float scaled = mean * scale;
    const float y = tflite::TfLiteRound(scaled + bias) + zero;
    return std::min(127.f, std::max(-128.f, y));
  }
};

inline int8_t multiply(const tflite::OpDataMul& d, int8_t a, int8_t b) {
  const int32_t y = tflite::MultiplyByQuantizedMultiplier(
      (a - d.input1_zero_point) * (b - d.input2_zero_point),
      d.output_multiplier, d.output_shift) + d.output_zero_point;
  return std::max(d.output_activation_min, std::min(d.output_activation_max, y));
}

// SQUARED_DIFFERENCE and RSQRT keep their OpData private. Generate exact
// tables via the unwrapped TFLM kernels, using their real prepared OpData
// with synthetic inputs. No model tensors are written in Prepare.
struct Probe {
  TfLiteContext ctx{};
  TfLiteEvalTensor tensors[3]{};
  int dims[3] = {2, 1, 256};
  int scalar[3] = {2, 1, 1};
  int inputs[3] = {2, 0, 1};
  int outputs[2] = {1, 2};
  int8_t values[256], rhs, result[256];
  TfLiteNode node;

  explicit Probe(const TfLiteNode* prepared) : node(*prepared) {
    ctx.impl_ = tensors;
    ctx.GetEvalTensor = [](const TfLiteContext* c, int id) {
      return static_cast<TfLiteEvalTensor*>(c->impl_) + id;
    };
    for (int i = 0; i < 256; ++i) values[i] = i - 128;
    for (auto& t : tensors) {
      t.type = kTfLiteInt8;
      t.dims = reinterpret_cast<TfLiteIntArray*>(dims);
    }
    tensors[0].data.int8 = values;
    tensors[1].data.int8 = &rhs;
    tensors[1].dims = reinterpret_cast<TfLiteIntArray*>(scalar);
    tensors[2].data.int8 = result;
    inputs[0] = node.inputs->size;
    node.inputs = reinterpret_cast<TfLiteIntArray*>(inputs);
    node.outputs = reinterpret_cast<TfLiteIntArray*>(outputs);
  }
};

struct Chain {
  int next;
  Sum residual, sub, add;
  Mean mean, variance;
  const tflite::OpDataMul* mul[3];
  int8_t gamma[256], beta[kWidth];
  uint8_t group[kWidth];
  int groups;  // int8 has 256 possible values, including both endpoints.

#if ATTENTION_TABLE
  // Build once per interpreter, only from quantization parameters and
  // constant coefficients. The packed variant needs no large binary tables.
  int8_t gains[256][256];
#if ATTENTION_CFU
  bool packed_ok;

  static bool supported(const Sum& s) {
    return s.lo == -128 && s.hi == 127 && s.zero >= -128 && s.zero <= 127 &&
           s.shift >= -31 && s.shift <= 0;
  }
  static void load_sum(unsigned mode, const Sum& s) {
    packed::issue<1>(mode, s.multiplier);
    packed::issue<2>(packed::bytes(s.shift, s.zero, 0, 0), 0);
    for (int i = 0; i < 256; ++i) packed::issue<3>(s.a[i], s.b[i]);
  }
  void load_params() const {
    const auto& d = *mul[1];
    load_sum(0, residual);
    packed::issue<1>(1, d.output_multiplier);
    packed::issue<2>(packed::bytes(d.output_shift, d.output_zero_point,
                                   d.input1_zero_point, d.input2_zero_point), 0);
    load_sum(2, sub);
    load_sum(3, add);
  }
#else
  int8_t plus[256][256], signal[256][256], offset[256][256], finish[256][256];
#endif
  void build_tables() {
    for (int i = 0; i < 256; ++i)
      for (int j = 0; j < groups; ++j)
        gains[i][j] = multiply(*mul[0], i - 128, gamma[j]);
#if ATTENTION_CFU
    const auto& d = *mul[1];
    packed_ok = supported(residual) && supported(sub) && supported(add) &&
        d.output_activation_min == -128 && d.output_activation_max == 127 &&
        d.output_shift >= -31 && d.output_shift <= 15 &&
        d.input1_zero_point == int8_t(d.input1_zero_point) &&
        d.input2_zero_point == int8_t(d.input2_zero_point) &&
        d.output_zero_point == int8_t(d.output_zero_point) &&
        packed::issue<0>(0,0) == 0x4e340001u;
#else
    for (int i = 0; i < 256; ++i) {
      for (int j = 0; j < 256; ++j) {
        const int8_t x = i - 128, y = j - 128;
        plus[i][j] = residual(x, y);
        signal[j][i] = multiply(*mul[1], x, y);
        offset[j][i] = sub(x, y);
        finish[i][j] = add(x, y);
      }
    }
#endif
  }
#endif

  void group_gamma(const int8_t* weights) {
    int16_t ids[256];
    std::fill_n(ids, 256, int16_t{-1});
    groups = 0;
    for (int i = 0; i < kWidth; ++i) {
      int16_t& id = ids[weights[i] + 128];
      if (id < 0) {
        id = groups;
        gamma[groups++] = weights[i];
      }
      group[i] = static_cast<uint8_t>(id);
    }
  }
  // Most adjacent mean bytes collapse after the original rescaling.
  // Bound the storage and fall back on any layer that exceeds it.
  uint16_t square_row[256];
  int8_t epsilon[256], inv[256];

  bool build_square(TfLiteNode* node) {
    Probe p(node);
    auto kernel = tflite::Register_SQUARED_DIFFERENCE();
    for (int i = 0; i < 256; ++i) {
      p.rhs = i - 128;
      if (kernel.invoke(&p.ctx, &p.node) != kTfLiteOk) return false;
      if (!i || std::memcmp(p.result, squares[square_count - 1], 256) != 0) {
        if (square_count == kSquareCapacity) return false;
        std::memcpy(squares[square_count++], p.result, 256);
      }
      square_row[i] = square_count - 1;
    }
    return true;
  }

  bool prepare(TfLiteContext* ctx, TfLiteNode* node, int step) {
    const auto* data = node->user_data;
    switch (step) {
      case 0:
      case 10:
        (step == 0 ? residual : add).prepare(
            *static_cast<const tflite::OpDataAdd*>(data));
        break;
      case 1:
      case 3:
        (step == 1 ? mean : variance).prepare(
            *static_cast<const tflite::OpDataReduce*>(data));
        break;
      case 2:
        return build_square(node);
      case 4:
      case 5: {
        // RSQRT is defined only at and above its input zero point.
        // Probing every signed byte is valid only when that point is -128.
        if (step == 5) {
          auto* m = tflite::GetMicroContext(ctx);
          auto* input = m->AllocateTempInputTensor(node, 0);
          if (!input) return false;
          const bool nonnegative = input->type == kTfLiteInt8 &&
                                   input->params.zero_point == -128;
          m->DeallocateTempTfLiteTensor(input);
          if (!nonnegative) return false;
        }
        Probe p(node);
        p.rhs = 0;  // pinned scalar tensor 145
        auto kernel = step == 4 ? tflite::Register_ADD()
                                : tflite::ops::micro::Register_RSQRT();
        if (kernel.invoke(&p.ctx, &p.node) != kTfLiteOk) return false;
        std::memcpy(step == 4 ? epsilon : inv, p.result, 256);
        break;
      }
      case 6:
      case 7:
      case 8:
      case 9: {
        if (step == 9)
          sub.prepare(*static_cast<const tflite::OpDataSub*>(data), -1);
        else
          mul[step - 6] = static_cast<const tflite::OpDataMul*>(data);
        if (step == 6 || step == 9) {
          auto* m = tflite::GetMicroContext(ctx);
          auto* t = m->AllocateTempInputTensor(node, step == 6 ? 1 : 0);
          if (!t) return false;
          const bool ok = t->type == kTfLiteInt8 && t->bytes == kWidth &&
                          t->data.int8 && t->allocation_type == kTfLiteMmapRo;
          if (ok) {
            if (step == 6) group_gamma(t->data.int8);
            else std::memcpy(beta, t->data.int8, kWidth);
          }
          m->DeallocateTempTfLiteTensor(t);
          if (!ok) return false;
        }
        break;
      }
      default: return false;
    }
    return true;
  }
};
Chain chains[kChains];

// Keep encoder indices stable. The embedding runs first but owns the last slot.
int locate(int op, int& step) {
  if (kEmbeddingChains && op >= 6 && op <= 16) {
    step = op - 6;
    return kChains - 1;
  }
  if (op < 35 || op > 352) return -1;
  const int layer = (op - 35) / 42;
#if ATTENTION_TAIL
  if (layer == 7) return -1;
#endif
  const int local = op - layer * 42;
  const int second = local >= 48;
  step = local - (second ? 48 : 35);
  return step <= 10 ? 2 * layer + second : -1;
}
}  // namespace

void norm_prepare(TfLiteContext* ctx, TfLiteNode* node, int op) {
  int step;
  const int index = locate(op, step);
  if (index < 0) return;
  auto& c = chains[index];
  if (op == (kEmbeddingChains ? 6 : 35)) square_count = 0;
  if (step == 0) c.next = 0;
  if (step != c.next || !node || !node->user_data || !node->inputs ||
      !node->outputs || node->outputs->size != 1 ||
      node->outputs->data[0] != 150 + op ||
      node->inputs->size != (step == 5 ? 1 : 2) || !c.prepare(ctx, node, step)) {
    c.next = -1;
    return;
  }
  ++c.next;
#if ATTENTION_TABLE
  if (c.next == 11) c.build_tables();
#endif
}

int norm_step(int op) {
  int step;
  const int index = locate(op, step);
  return index >= 0 && chains[index].next == 11 ? step : -1;
}

void norm_start(TfLiteContext* ctx, TfLiteNode* node, int op, bool shared) {
  int step;
  const Chain& c = chains[locate(op, step)];
#if ATTENTION_CFU
  if (c.packed_ok) c.load_params();
  uint16_t fresh_keys[kRows];
  int used = 0;
#endif
#if ATTENTION_AUDIT && ATTENTION_TABLE
#if ATTENTION_CFU
  ++path_count[c.packed_ok ? 2 : 0];
#else
  ++path_count[1];
#endif
#endif
  const auto* lhs = ctx->GetEvalTensor(ctx, node->inputs->data[0])->data.int8;
  const auto* rhs = ctx->GetEvalTensor(ctx, node->inputs->data[1])->data.int8;
#if ATTENTION_CFU && ATTENTION_NORM_STATS
  // All row advances are multiples of 512, including the shared-lhs case.
  const bool use_stats = c.packed_ok && row_sum::aligned(lhs, rhs) &&
                         packed::issue<4>(0, 0) == 0x53513601u;
  SquareCache square_cache;
#endif
  for (int row = 0; row < kRows; ++row) {
    const int base = row * kWidth;
    auto* x = staged + base;
    int sum = 0;
#if ATTENTION_CFU
#if ATTENTION_NORM_STATS
    if (use_stats) {
      sum = capture_residual(lhs, rhs + base, x);
#if ATTENTION_AUDIT
      ++stats_rows;
      ++aligned_rows;
      std::memcpy(observed_rows[0] + base, x, kWidth);
      int expected = 0;
      for (int i = 0; i < kWidth; ++i) expected += x[i];
      assert(expected == sum);
#endif
    } else
#endif
#if ATTENTION_PACK_SUM
    if (c.packed_ok && row_sum::aligned(lhs, rhs + base)) {
      static_assert(kWidth == 512, "recheck packed sum width");
      const auto* left = static_cast<const int8_t*>(__builtin_assume_aligned(lhs, 4));
      const auto* right = static_cast<const int8_t*>(__builtin_assume_aligned(rhs + base, 4));
      row_sum::Packed partial;
      for (int i = 0; i < kWidth; i += 4) {
        const uint32_t w = packed::issue<8>(packed::load(left+i), packed::load(right+i));
        packed::store(x+i, w);
        partial.add(w);
#if ATTENTION_AUDIT
        packed::store(observed_rows[0]+base+i, w);
#endif
      }
      sum = partial.finish512();
#if ATTENTION_AUDIT
      ++aligned_rows;
#endif
    } else
#endif
    if (c.packed_ok) {
      for (int i = 0; i < kWidth; i += 4) {
        const uint32_t w = packed::issue<8>(packed::load(lhs+i), packed::load(rhs+base+i));
        packed::store(x+i, w);
        sum += int8_t(w) + int8_t(w>>8) + int8_t(w>>16) + int8_t(w>>24);
#if ATTENTION_AUDIT
        packed::store(observed_rows[0]+base+i, w);
#endif
      }
    } else
#endif
    for (int i = 0; i < kWidth; ++i) {
#if ATTENTION_TABLE && !ATTENTION_CFU
      x[i] = c.plus[lhs[i]+128][rhs[base+i]+128];
#else
      x[i] = c.residual(lhs[i], rhs[base + i]);
#endif
      sum += x[i];
      SAVE(0, base + i, x[i]);
    }
    if (!shared) lhs += kWidth;
    const int8_t mu = c.mean(sum);
    SAVE(1, row, mu);

    const int square_id = c.square_row[mu + 128];
    int sumsq = 0;
#if ATTENTION_CFU && ATTENTION_NORM_STATS
    if (use_stats) {
      sumsq = square_cache.sum(square_id);
#if ATTENTION_AUDIT
      int expected = 0;
      for (int i = 0; i < kWidth; ++i) {
        const int8_t s = squares[square_id][x[i] + 128];
        expected += s;
        SAVE(2, base + i, s);
      }
      assert(expected == sumsq);
#endif
    } else
#endif
    for (int i = 0; i < kWidth; ++i) {
      const int8_t s = squares[square_id][x[i] + 128];
      sumsq += s;
      SAVE(2, base + i, s);
    }
    const int8_t v = c.variance(sumsq);
    const int8_t eps = c.epsilon[v + 128];
    const int8_t inv = c.inv[eps + 128];
    SAVE(3, row, v);
    SAVE(4, row, eps);
    SAVE(5, row, inv);

#if ATTENTION_CFU
    Coefficients* entry = nullptr;
    if (c.packed_ok) {
      const uint16_t key = (uint16_t(uint8_t(mu)) << 8) | uint8_t(inv);
      const int slot = slot_for[key];
      if (slot < used && fresh_keys[slot] == key) {
        entry = &coefficients[slot];
#if ATTENTION_AUDIT
        ++coefficient_hits;
#endif
        for (int i = 0; i < kWidth; i += 4) {
          const uint32_t gains = entry->gain[i/4], offset = entry->offset[i/4];
          const auto signal = packed::issue<9>(packed::load(x+i), gains);
          packed::store(x+i, packed::issue<11>(signal, offset));
#if ATTENTION_AUDIT
          packed::store(observed_rows[6]+base+i, gains);
          packed::store(observed_rows[7]+base+i, signal);
          packed::store(observed_rows[8]+base+i, entry->center[i/4]);
          packed::store(observed_rows[9]+base+i, offset);
#endif
        }
        continue;
      }
      fresh_keys[used] = key;
      slot_for[key] = uint8_t(used);
      entry = &coefficients[used++];
    }
#endif
    // inv and mu are common to a row. Only the gamma byte can distinguish
    // these two requantized products. The signal and beta remain per column.
    struct Products { int8_t gain, center; };
    Products table[256];
    for (int g = 0; g < c.groups; ++g) {
#if ATTENTION_TABLE
      table[g].gain = c.gains[inv + 128][g];
#else
      table[g].gain = multiply(*c.mul[0], inv, c.gamma[g]);
#endif
      table[g].center = multiply(*c.mul[2], mu, table[g].gain);
    }
#if ATTENTION_CFU
    if (c.packed_ok) {
      for (int i = 0; i < kWidth; i += 4) {
        const auto a = table[c.group[i]], b = table[c.group[i+1]];
        const auto d = table[c.group[i+2]], e = table[c.group[i+3]];
        const uint32_t gains = packed::bytes(a.gain,b.gain,d.gain,e.gain);
        const uint32_t centers = packed::bytes(a.center,b.center,d.center,e.center);
        const auto signal = packed::issue<9>(packed::load(x+i),gains);
        const auto offset = packed::issue<10>(packed::load(c.beta+i),centers);
        entry->gain[i/4] = gains;
        entry->offset[i/4] = offset;
#if ATTENTION_AUDIT
        entry->center[i/4] = centers;
#endif
        packed::store(x+i, packed::issue<11>(signal,offset));
#if ATTENTION_AUDIT
        packed::store(observed_rows[6]+base+i, gains);
        packed::store(observed_rows[7]+base+i, signal);
        packed::store(observed_rows[8]+base+i, centers);
        packed::store(observed_rows[9]+base+i, offset);
#endif
      }
      continue;
    }
#endif
    for (int i = 0; i < kWidth; ++i) {
      const auto pair = table[c.group[i]];
      const int8_t gain = pair.gain;
      const int8_t center = pair.center;
#if ATTENTION_TABLE && !ATTENTION_CFU
      const int8_t signal = c.signal[gain+128][x[i]+128];
      const int8_t offset = c.offset[center+128][c.beta[i]+128];
      x[i] = c.finish[signal+128][offset+128];
#else
      const int8_t signal = multiply(*c.mul[1], x[i], gain);
      const int8_t offset = c.sub(c.beta[i], center);
      x[i] = c.add(signal, offset);
#endif
      SAVE(6, base + i, gain);
      SAVE(7, base + i, signal);
      SAVE(8, base + i, center);
      SAVE(9, base + i, offset);
    }
  }
}

void norm_finish(int8_t* out) { std::memcpy(out, staged, sizeof staged); }

#if ATTENTION_AUDIT
unsigned norm_aligned_rows() { return aligned_rows; }
unsigned norm_cache_hits() { return coefficient_hits; }
#if ATTENTION_CFU && ATTENTION_NORM_STATS
unsigned norm_stats_rows() { return stats_rows; }
unsigned norm_table_loads() { return table_loads; }
#endif
unsigned norm_path_calls(int path) { return path_count[path]; }
const int8_t* norm_observe(int step) {
  return step == 10 ? staged : observed_rows[step];
}
#endif
#undef SAVE
}  // namespace attention
#endif  // TFLM_MODEL_ENABLED && ATTENTION_NORM
