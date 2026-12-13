// Independently recalculate sample 0, op 17, output [0,0] from raw tensors.
// Usage: trace_element MODEL TRACE (pc_suite.py original outputs.bin).
#include <cassert>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <vector>
#include "tensorflow/lite/schema/schema_generated.h"
#include "tensorflow/lite/kernels/internal/common.h"

int main(int argc, char** argv) {
  assert(argc == 3);
  std::ifstream file(argv[1], std::ios::binary), trace(argv[2], std::ios::binary);
  std::vector<uint8_t> model((std::istreambuf_iterator<char>(file)), {});
  flatbuffers::Verifier verifier(model.data(), model.size());
  assert(tflite::VerifyModelBuffer(verifier));
  auto net = tflite::GetModel(model.data());
  auto g = net->subgraphs()->Get(0);
  auto op = g->operators()->Get(17);
  auto x = g->tensors()->Get(op->inputs()->Get(0));
  auto w = g->tensors()->Get(op->inputs()->Get(1));
  auto z = g->tensors()->Get(op->inputs()->Get(2));
  auto y = g->tensors()->Get(op->outputs()->Get(0));
  assert(op->inputs()->Get(0) == 166 && op->outputs()->Get(0) == 167);
  assert(w->shape()->Get(1) == 512 && w->quantization()->zero_point()->Get(0) == 0);
  assert(op->builtin_options_as_FullyConnectedOptions()->fused_activation_function() ==
         tflite::ActivationFunctionType_NONE);
  int8_t a[512], expected = 0;
  trace.seekg(2*125*4);
  for (int i = 0; i <= 17; ++i) {
    int32_t meta[6];
    trace.read(reinterpret_cast<char*>(meta), sizeof(meta));
    assert(trace && meta[0] == 0 && meta[1] == i && meta[4] >= 0 && meta[4] <= 8);
    trace.seekg(4*meta[4], std::ios::cur);
    std::vector<char> buffer(meta[5]);
    trace.read(buffer.data(), meta[5]);
    assert(trace);
    if (i >= 16) {
      assert(meta[2] == 150+i && meta[5] == 125*512);
      if (i == 16) memcpy(a, buffer.data(), sizeof(a));
      else memcpy(&expected, buffer.data(), 1);
    }
  }
  const auto* weights = net->buffers()->Get(w->buffer())->data();
  const auto* bias = net->buffers()->Get(z->buffer())->data();
  int b = flatbuffers::ReadScalar<int32_t>(bias->data());
  int za = x->quantization()->zero_point()->Get(0);
  int zy = y->quantization()->zero_point()->Get(0);
  int dot = 0, sum = 0, centered = 0;
  std::cout << "sample=0 op=17 tensor=167 row=0 column=0 za=" << za << " zy=" << zy
            << " bias=" << b << "\nk,A,W,raw_product,centered_product,centered_sum\n";
  for (int k = 0; k < 512; ++k) {
    int wt = weights->Get(k);
    if (wt > 127) wt -= 256;
    dot += a[k]*wt;
    sum += wt;
    centered += (a[k]-za)*wt;
    std::cout << k << ',' << int(a[k]) << ',' << wt << ',' << a[k]*wt << ','
              << (a[k]-za)*wt << ',' << centered << '\n';
  }
  // Match kernel_util.cc: input * filter scales multiply as float before widening.
  const double ratio = double(x->quantization()->scale()->Get(0) *
                              w->quantization()->scale()->Get(0)) /
                       y->quantization()->scale()->Get(0);
  int shift;
  const int64_t unit = int64_t(1) << 31;
  int64_t multiplier = std::llround(std::frexp(ratio, &shift)*unit);
  if (multiplier == unit) { multiplier /= 2; ++shift; }
  assert(shift < 0 && shift >= -31 && dot + b-za*sum == centered+b);
  int acc = centered+b;
  int64_t prod = int64_t(acc)*multiplier;
  int high = (prod + (prod >= 0 ? unit/2 : 1-unit/2))/unit;
  int v = (std::abs(high) + (1 << (-shift-1))) >> (-shift);
  if (high < 0) v = -v;
  assert(v == tflite::MultiplyByQuantizedMultiplier(acc, int32_t(multiplier), shift));
  const int out = std::min(127, std::max(-128, v+zy));
  assert(out == expected);
  std::cout.precision(17);
  std::cout << "dot=" << dot << " sum_w=" << sum << " folded_bias=" << b-za*sum
            << " acc=" << acc << " ratio=" << ratio << " multiplier=" << multiplier
            << " shift=" << shift << " product=" << prod << " high=" << high
            << " rounded=" << v << " int8=" << out << " reference=" << int(expected)
            << " PASS\n";
}
