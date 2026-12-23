#if TFLM_MODEL_ENABLED && ATTENTION_LUT
#include "attention_lut.h"

#include <cstring>
#include "tensorflow/lite/kernels/internal/reference/integer_ops/add.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/mul.h"
#include "tensorflow/lite/kernels/internal/reference/softmax.h"
#include "tensorflow/lite/micro/kernels/add.h"
#include "tensorflow/lite/micro/kernels/mul.h"

namespace attention {
#if ATTENTION_LUT_TEST
void lut_check(int layer, int stage, const TfLiteNode* node,
               const int8_t* classes, const int8_t* logits);
#endif
namespace {
constexpr int kWidth = 125;
constexpr int kPairs = kWidth + 1;
constexpr int kTriples = kPairs * (kPairs + 1) / 2;

// During Prepare the map holds all 256 actual signed intermediates in order.
// At completion each entry holds the corresponding class index instead.
struct State {
  int8_t map[256];
  int stage;
};
State second, fifth;
int8_t triples[kTriples][3];
int8_t pairs[kPairs][2];

void Multiply(const tflite::OpDataMul& data, State* state) {
  tflite::ArithmeticParams p{};
  p.input1_offset = -data.input1_zero_point;
  p.input2_offset = -data.input2_zero_point;
  p.output_offset = data.output_zero_point;
  p.output_multiplier = data.output_multiplier;
  p.output_shift = data.output_shift;
  p.quantized_activation_min = data.output_activation_min;
  p.quantized_activation_max = data.output_activation_max;
  constexpr int8_t factor = 127;  // scalar tensor 138
  for (int x = -128; x < 128; ++x) {
    const int8_t score = x;
    tflite::reference_integer_ops::MulElementwise(
        1, p, &score, &factor, &state->map[x + 128]);
  }
}

void Add(const tflite::OpDataAdd& data, int8_t rhs, State* state) {
  tflite::ArithmeticParams p{};
  p.left_shift = data.left_shift;
  p.input1_offset = data.input1_offset;
  p.input1_multiplier = data.input1_multiplier;
  p.input1_shift = data.input1_shift;
  p.input2_offset = data.input2_offset;
  p.input2_multiplier = data.input2_multiplier;
  p.input2_shift = data.input2_shift;
  p.output_offset = data.output_offset;
  p.output_multiplier = data.output_multiplier;
  p.output_shift = data.output_shift;
  p.quantized_activation_min = data.output_activation_min;
  p.quantized_activation_max = data.output_activation_max;
  for (auto& x : state->map) {
    x = tflite::reference_integer_ops::AddFunc(x, rhs, p);
  }
}

// The int8 reference Softmax uses the row maximum and an integer sum.
// Every fixed-point exponential contributes <= 2^19, so the sum of 125
// terms fits int32 independent of order. One sorted row covers all its
// permutations. Never use the sorted order in the subsequent V product.
int TripleIndex(int count0, int count1) {
  const int rest = kWidth - count0;
  return rest * (rest + 1) / 2 + count1;
}

bool Build(State* state, const tflite::SoftmaxParams& params,
           int classes, int8_t* logits) {
  int used = 0;
  for (auto& x : state->map) {
    int c = 0;
    while (c < used && logits[c] != x) ++c;
    if (c == used) {
      if (used == classes) return false;
      logits[used++] = x;
    }
    x = c;
  }
  if (used != classes) return false;
  const tflite::RuntimeShape shape(1, kWidth);
  int8_t in[kWidth], out[kWidth];
  for (int a = 0; a <= kWidth; ++a) {
    const int rest = kWidth - a;
    std::memset(in, logits[0], a);
    for (int b = (classes == 3 ? 0 : rest); b <= rest; ++b) {
      std::memset(in + a, logits[1], b);
      if (b != rest) std::memset(in + a + b, logits[2], rest - b);
      tflite::reference_ops::Softmax(params, shape, in, shape, out);
      int8_t* entry = classes == 3 ? triples[TripleIndex(a, b)] : pairs[a];
      if (a) entry[0] = out[0];
      if (b) entry[1] = out[a];
      if (b != rest) entry[2] = out[a + b];
    }
  }
  return true;
}
}  // namespace

void lut_prepare(int op, const TfLiteNode* node) {
  // Reject a changed edge or partial sequence before reading any OpData.
  if (op == 0) second.stage = fifth.stage = 0;
  const int layer = op >= 192 ? 4 : 1;
  const int stage = op - (24 + 42 * layer);
  if (stage < 0 || stage > 3) return;
  State& state = layer == 1 ? second : fifth;
  if (stage == 0) state.stage = 0;
  constexpr int rhs[3] = {138, 154, 137};
  if (state.stage != stage || !node || !node->user_data || !node->inputs ||
      !node->outputs || node->outputs->size != 1 ||
      node->outputs->data[0] != 150 + op ||
      node->inputs->size != (stage == 3 ? 1 : 2) ||
      node->inputs->data[0] != 149 + op ||
      (stage < 3 && node->inputs->data[1] != rhs[stage])) {
    state.stage = -1;
    return;
  }

  int8_t logits[3] = {};
  if (stage == 0) {
    Multiply(*static_cast<const tflite::OpDataMul*>(node->user_data), &state);
  } else if (stage < 3) {
    Add(*static_cast<const tflite::OpDataAdd*>(node->user_data),
        stage == 1 ? 127 : 0, &state);
  } else if (!Build(&state,
                    *static_cast<const tflite::SoftmaxParams*>(node->user_data),
                    layer == 1 ? 3 : 2, logits)) {
    state.stage = -1;
    return;
  }
  ++state.stage;
#if ATTENTION_LUT_TEST
  lut_check(layer, stage, node, state.map, logits);
#endif
}

bool lut_ready(int layer) {
  return (layer == 1 && second.stage == 4) ||
         (layer == 4 && fifth.stage == 4);
}

#if ATTENTION_QK
bool lut_same_class(int layer, int8_t x, int8_t y) {
  const auto* map = layer == 1 ? second.map : fifth.map;
  return map[x+128] == map[y+128];
}
#endif

void lut_row(int layer, const int8_t* scores, int8_t* probabilities) {
  const int8_t* map = (layer == 1 ? second.map : fifth.map) + 128;
  int count[3] = {};
  for (int i = 0; i < kWidth; ++i) ++count[map[scores[i]]];
  const int8_t* entry = layer == 1 ? triples[TripleIndex(count[0], count[1])]
                                  : pairs[count[0]];
  for (int i = 0; i < kWidth; ++i) probabilities[i] = entry[map[scores[i]]];
}
}  // namespace attention
#endif  // TFLM_MODEL_ENABLED && ATTENTION_LUT
