// Host only. Compile this file with the unmodified v1 registrations (all
// flags off), without linking attention_norm.cc separately. The private
// implementation is included to test every intermediate in isolation.
#define ATTENTION_NORM 1
#include "attention_norm.cc"

#include <cstdio>
#include <cstdlib>
#include "menu.h"
#include "model_data.h"
#include "tensorflow/lite/kernels/internal/reference/reduce.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tflm_ops.h"

alignas(16) uint8_t g_model[MODEL_SIZE], arena[TENSOR_ARENA_SIZE];
int g_model_len = MODEL_SIZE;
void menu_run(const Menu*) {}

namespace {
using Kernel = TfLiteStatus (*)(TfLiteContext*, TfLiteNode*);
Kernel prep[tflite::BuiltinOperator_MAX + 1], eval[tflite::BuiltinOperator_MAX + 1];
int tested, group_counts[16 + attention::kEmbeddingChains];

void require(bool ok, int op, int i = 0) {
  if (ok) return;
  std::fprintf(stderr, "NORM_TEST FAIL op=%d input=%d\n", op, i);
  std::exit(2);
}

// Construct a row of signed bytes giving each possible sum in turn. Use
// the two actual TFLM reduction functions, not the fused rounding code.
void check_mean(int op, const attention::Mean& mean, const tflite::OpDataReduce& d) {
  const int in[] = {1, 1, 512}, out[] = {1, 1, 1}, axis = 2;
  int temp[3], resolved[1];
  int32_t sum;
  int8_t row[512], y;
  std::memset(row, -128, sizeof row);
  const bool scaled = d.input_zp != d.output_zp || d.input_scale != d.output_scale;
  for (int i = 0; i <= 255 * 512; ++i) {
    if (i) ++row[(i - 1) % 512];
    const bool ok = scaled
        ? tflite::reference_ops::QuantizedMeanOrSum(
              row, d.input_zp, d.input_scale, in, 3, &y, d.output_zp, d.output_scale,
              out, 3, &axis, 1, true, temp, resolved, &sum, false)
        : tflite::reference_ops::Mean(
              row, in, 3, &y, out, 3, &axis, 1, true, temp, resolved, &sum);
    require(ok && sum == i - 65536 && y == mean(sum), op, i);
  }
}

void check_node(int op, TfLiteNode& node, Kernel original) {
  const bool embed = attention::kEmbeddingChains && op >= 6 && op <= 16;
  const int layer = (op - 17) / 42;
  const int part = op - 42 * layer >= 48;
  const int step = embed ? op - 6 : op - 42 * layer - (part ? 48 : 35);
  if (!embed && (op < 35 || op > 352 || step < 0 || step >= 11)) return;
  const auto& c = attention::chains[embed ? 16 : 2 * layer + part];
  require(c.next == step + 1, op);
  ++tested;
  if (step == 1 || step == 3) {
    check_mean(op, step == 1 ? c.mean : c.variance,
               *static_cast<tflite::OpDataReduce*>(node.user_data));
    return;
  }

  // Invoke the actual stock node with full-size, non-broadcast second
  // arguments, checking every ordered int8 pair, plus both scalar ops.
  TfLiteContext ctx{};
  TfLiteEvalTensor tensors[512]{};
  int shape[] = {3, 1, 1, 256};
  int8_t x[256], y[256], out[256];
  ctx.impl_ = tensors;
  ctx.GetEvalTensor = [](const TfLiteContext* ctx, int id) {
    return static_cast<TfLiteEvalTensor*>(ctx->impl_) + id;
  };
  auto bind = [&](int id, int8_t* data) {
    tensors[id].type = kTfLiteInt8;
    tensors[id].dims = reinterpret_cast<TfLiteIntArray*>(shape);
    tensors[id].data.int8 = data;
  };
  bind(node.inputs->data[0], x);
  if (step != 5) bind(node.inputs->data[1], y);
  bind(node.outputs->data[0], out);
  for (int i = 0; i < 256; ++i) x[i] = i - 128;
  for (int j = 0; j < (step == 4 || step == 5 ? 1 : 256); ++j) {
    std::memset(y, step == 4 ? 0 : j - 128, sizeof y);
    require(original(&ctx, &node) == kTfLiteOk, op, j);
    for (int i = 0; i < 256; ++i) {
      int8_t actual = 0;
      switch (step) {
        case 0: actual = c.residual(x[i], y[i]); break;
        case 2: actual = attention::squares[c.square_row[j]][i]; break;
        case 4: actual = c.epsilon[i]; break;
        case 5: actual = c.inv[i]; break;
        case 6: case 7: case 8:
          actual = attention::multiply(*c.mul[step - 6], x[i], y[i]); break;
        case 9: actual = c.sub(x[i], y[i]); break;
        case 10: actual = c.add(x[i], y[i]); break;
        default: require(false, op);
      }
      require(actual == out[i], op, j * 256 + i);
    }
  }
}

template<int code> TfLiteStatus prepare(TfLiteContext* ctx, TfLiteNode* node) {
  const auto status = prep[code] ? prep[code](ctx, node) : kTfLiteOk;
  if (status != kTfLiteOk) return status;
  const int op = node->outputs->data[0] - 150;
  attention::norm_prepare(ctx, node, op);
  if ((op == 12 && attention::kEmbeddingChains) ||
      (op >= 41 && op <= 348 && ((op-41)%42 == 0 || (op-41)%42 == 13))) {
    const int index = op == 12 ? 16 : 2*((op-41)/42) + ((op-41)%42 == 13);
    const auto& c = attention::chains[index];
    auto* m = tflite::GetMicroContext(ctx);
    auto* t = m->AllocateTempInputTensor(node, 1);
    require(t && t->bytes == 512 && c.groups > 0 && c.groups <= 256, op);
    bool seen[256] = {};
    for (int i = 0; i < 512; ++i) {
      const int id = c.group[i];
      require(id < c.groups && c.gamma[id] == t->data.int8[i], op, i);
      seen[t->data.int8[i] + 128] = true;
    }
    require(std::count(seen, seen + 256, true) == c.groups, op);
    group_counts[index] = c.groups;
    m->DeallocateTempTfLiteTensor(t);
  }
  check_node(op, *node, eval[code]);
  return kTfLiteOk;
}
template<int code> void attach(ProjectOpResolver& resolver) {
  auto* reg = const_cast<TfLiteRegistration*>(resolver.FindOp(tflite::BuiltinOperator(code)));
  if (reg) {
    prep[code] = reg->prepare;
    eval[code] = reg->invoke;
    reg->prepare = prepare<code>;
  }
  attach<code - 1>(resolver);
}
template<> void attach<-1>(ProjectOpResolver&) {}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) return 1;
  FILE* f = std::fopen(argv[1], "rb");
  if (!f || std::fread(g_model, 1, MODEL_SIZE, f) != MODEL_SIZE ||
      std::fgetc(f) != EOF || std::fclose(f)) return 1;
  ProjectOpResolver resolver;
  tflm_register_project_ops(&resolver);
  attach<tflite::BuiltinOperator_MAX>(resolver);
  tflite::MicroInterpreter interpreter(tflite::GetModel(g_model), resolver, arena, sizeof arena);
  require(interpreter.AllocateTensors() == kTfLiteOk &&
          tested == (16 + attention::kEmbeddingChains) * 11, -1);
  int classes = 0;
  for (int i = 0; i < 14; ++i) classes += group_counts[i];
  require(classes == 553 && classes + group_counts[14] + group_counts[15] == 646, -3);
  attention::Chain synthetic{};
  int8_t values[512];
  for (int count : {1, 256, 2, 255}) {
    for (int i = 0; i < 512; ++i) values[i] = i % count - 128;
    synthetic.group_gamma(values);
    require(synthetic.groups == count, -4);
    for (int i = 0; i < 512; ++i)
      require(synthetic.gamma[synthetic.group[i]] == values[i], -5, i);
  }
  std::printf("GAMMA_TEST chains=16 classes=646 active_with_tail=%d "
              "products_per_sample=%d synthetic=1,256,2,255 PASS\n",
              classes, 2 * classes * 125);
  // This model uses scaled means. Cover same-scale truncating division too.
  attention::Mean same{};
  tflite::OpDataReduce d{};
  d.input_scale = d.output_scale = 1.f;
  same.prepare(d);
  check_mean(-2, same, d);
  std::printf("NORM_TEST chains=16 steps=%d pairs_per_binary=65536 "
              "rsqrt_per_chain=256 sums_per_mean=130561 same_scale=PASS "
              "square_rows=%d release_static_bytes=%zu PASS\n",
              tested, attention::square_count, sizeof attention::staged +
                  sizeof attention::squares + sizeof attention::chains +
                  sizeof attention::square_count);
}
