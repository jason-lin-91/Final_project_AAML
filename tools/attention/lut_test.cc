// Mac diagnostic only. Preparation has already computed real model OpData,
// but the tensor arena need not yet be allocated. Invoke the four unwrapped
// project kernels on temporary rows with their real parameters and edge IDs.
#if ATTENTION_LUT_TEST && ATTENTION_LUT
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>

#include "attention_lut.h"
#include "tensorflow/lite/micro/kernels/add.h"
#include "tensorflow/lite/micro/kernels/mul.h"
#include "tensorflow/lite/micro/kernels/softmax.h"

namespace attention {
namespace {
constexpr int kWidth = 125;
using Row = int8_t[kWidth];

void Require(bool ok, int layer, const char* what, int trial = -1) {
  if (ok) return;
  std::fprintf(stderr, "LUT_TEST FAIL layer=%d trial=%d %s\n", layer, trial, what);
  std::abort();
}

struct Original {
  TfLiteNode nodes[4];
  TfLiteRegistration ops[4] = {
      tflite::Register_MUL(), tflite::Register_ADD(),
      tflite::Register_ADD(), tflite::Register_SOFTMAX()};
  TfLiteEvalTensor tensors[512] = {};
  TfLiteContext ctx{};
  int dims[5] = {4, 1, 1, 1, kWidth};
  int scalar[1] = {0};
  int8_t factor = 127, bias = 0;
  Row mask, mid[2], logits, expected;

  void Bind(int id, int8_t* bytes, bool is_scalar = false) {
    auto& tensor = tensors[id];
    tensor.type = kTfLiteInt8;
    tensor.data.int8 = bytes;
    tensor.dims = reinterpret_cast<TfLiteIntArray*>(is_scalar ? scalar : dims);
  }

  void Run(int layer, Row& scores) {
    ctx.impl_ = tensors;
    ctx.GetEvalTensor = [](const TfLiteContext* context, int id) {
      return static_cast<TfLiteEvalTensor*>(context->impl_) + id;
    };
    std::memset(mask, 127, kWidth);
    Bind(138, &factor, true);
    Bind(154, mask);
    Bind(137, &bias, true);
    Bind(nodes[0].inputs->data[0], scores);
    Bind(nodes[0].outputs->data[0], mid[0]);
    Bind(nodes[1].outputs->data[0], mid[1]);
    Bind(nodes[2].outputs->data[0], logits);
    Bind(nodes[3].outputs->data[0], expected);
    for (int i = 0; i < 4; ++i)
      Require(ops[i].invoke(&ctx, &nodes[i]) == kTfLiteOk, layer, "invoke", i);
  }
};
}  // namespace

void lut_check(int layer, int stage, const TfLiteNode* node,
               const int8_t* classes, const int8_t* logits) {
  static Original original;
  original.nodes[stage] = *node;
  if (stage != 3) return;

  Require(lut_ready(layer), layer, "not ready");
  Row scores;
  const int n = layer == 1 ? 3 : 2;
  int8_t example[3] = {};
  bool seen[3] = {};
  for (int start = 0; start < 256; start += kWidth) {
    for (int i = 0; i < kWidth; ++i) scores[i] = ((start + i) % 256) - 128;
    original.Run(layer, scores);
    for (int i = 0; i < kWidth; ++i) {
      const int c = classes[scores[i] + 128];
      Require(c >= 0 && c < n && logits[c] == original.logits[i],
              layer, "classification", scores[i] + 128);
      example[c] = scores[i];
      seen[c] = true;
    }
  }
  for (int c = 0; c < n; ++c) Require(seen[c], layer, "missing class", c);

  std::mt19937 generator(0x1234aabbu + layer);
  int histograms = 0;
  // Enumerate by the count of the last class, independent of runtime indexing.
  for (int last = 0; last <= kWidth; ++last) {
    const int rest = kWidth - last;
    for (int a = rest; a >= (n == 3 ? 0 : rest); --a) {
      std::fill(scores, scores + a, example[0]);
      std::fill(scores + a, scores + rest, example[1]);
      std::fill(scores + rest, scores + kWidth, example[n - 1]);
      for (int order = 0; order < 3; ++order) {
        if (order == 1) std::reverse(scores, scores + kWidth);
        if (order == 2) std::shuffle(scores, scores + kWidth, generator);
        original.Run(layer, scores);
        int8_t guarded[kWidth + 2] = {0x53};
        guarded[kWidth + 1] = 0x35;
        auto* out = guarded + 1;
        std::memcpy(out, scores, kWidth);
        lut_row(layer, order == 2 ? out : scores, out);
        Require(guarded[0] == 0x53 && guarded[kWidth + 1] == 0x35,
                layer, "out of bounds", histograms);
        Require(!std::memcmp(out, original.expected, kWidth),
                layer, "probability bytes", histograms);
      }
      ++histograms;
    }
  }
  Require(histograms == (layer == 1 ? 8001 : 126), layer, "coverage");
  std::printf("LUT_TEST layer=%d inputs=256 classes=%d histograms=%d "
              "orders=3 bytes=%d PASS\n",
              layer, n, histograms, histograms * 3 * kWidth);
}
}  // namespace attention
#endif
