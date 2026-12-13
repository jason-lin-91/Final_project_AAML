// Offline FFN1 diagnostic only. Run from repository root after pc_suite.py.
// c++ -std=c++11 -O3 -Itflite-micro -Itflite-micro/third_party/flatbuffers/include tools/gemm/ffn1_bound.cc -o Platform/build/ffn1_bound && Platform/build/ffn1_bound >Platform/build/bound.csv
//
// A = anchor + 2*H + R, with R in {0,1}. Since the output zero point and
// ReLU minimum both equal -128, only an upper bound on the accumulator is
// needed to certify that an output must be -128. This diagnostic computes
// every full dot independently to verify certificates against original bytes.
// It assumes neither a sparse instruction nor a bit-serial accelerator.
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>
#include "tensorflow/lite/schema/schema_generated.h"

#ifdef NDEBUG
#error "Run the offline diagnostic with assertions enabled"
#endif

namespace {
constexpr int M = 125, N = 2048, K = 512;
int8_t hi[M][K];

struct Stats {
  int zeros = 0, certified = 0, grouped = 0;
  int64_t dense_hi = 0, dense_lo = 0, anchor_products = 0;
  int64_t range_planes = 0, variable_planes = 0;
};

int bits(unsigned x) {
  int n = 0;
  while (x) { ++n; x >>= 1; }
  return n;
}

int dot(const int8_t* a, const int8_t* b) {
  int s = 0;
  for (int k = 0; k < K; ++k) s += a[k]*b[k];
  return s;
}

// kernel_util.cc multiplies the two input scales in float, then widens.
// For positive accumulators the two integer rounding steps give a strictly
// positive output iff ((acc * multiplier + 2^30) >> 31) >= 2^(-shift-1).
struct Quant {
  int multiplier, right;
  int threshold() const {
    return ((int64_t(1) << (right+30)) - (int64_t(1) << 30) - 1) / multiplier;
  }
  int output(int acc) const {
    if (acc <= 0) return -128;
    int64_t high = (int64_t(acc)*multiplier + (int64_t(1)<<30)) >> 31;
    int q = (high + (int64_t(1)<<(right-1))) >> right;
    return std::min(255, q)-128;
  }
};

void evaluate(int sample, int layer, const int8_t* a, const int8_t* w,
              const uint8_t* bias, int za, const int8_t* y, Quant q, bool dynamic) {
  const int group = dynamic ? 32 : M;
  const int threshold = q.threshold();
  assert(q.output(threshold) == -128 && q.output(threshold+1) > -128);
  Stats stats;
  std::vector<int> passed;
  for (int start = 0; start < M; start += group) {
    int rows = std::min(group,M-start);
    passed.push_back(0);
    int anchors[K], has_low[K], active_hi = 0, active_lo = 0;
    int widths = 0, high_widths = 0;
    for (int k = 0; k < K; ++k) {
      // Static mode shifts signed int8 by 128. Both modes then use 7
      // unsigned high bits. The minimum has a zero residual in dynamic mode.
      int lo = -128, top = 127;
      if (dynamic) {
        lo = 127; top = -128;
        for (int r = start; r < start+rows; ++r) {
          lo = std::min(lo,int(a[r*K+k]));
          top = std::max(top,int(a[r*K+k]));
        }
      }
      anchors[k] = lo-za;
      has_low[k] = dynamic ? 0 : 1;
      for (int r = start; r < start+rows; ++r) {
        const int delta = a[r*K+k]-lo;
        hi[r][k] = delta >> 1;
        has_low[k] |= delta & 1;
      }
      active_hi += top-lo >= 2;
      active_lo += has_low[k];
      widths += bits(top-lo);
      high_widths += bits((top-lo)>>1);
    }
    if (dynamic) stats.anchor_products += K*N;
    stats.dense_hi += int64_t(rows)*N*active_hi;
    stats.range_planes += int64_t(rows)*N*widths;
    stats.variable_planes += int64_t(rows)*N*high_widths;
    for (int j = 0; j < N; ++j) {
      const auto* v = w+j*K;
      int b = flatbuffers::ReadScalar<int32_t>(bias+4*j);
      int64_t high_base = b, raw_base = b;
      int upper = 0;
      for (int k = 0; k < K; ++k) {
        high_base += anchors[k]*v[k];
        raw_base -= za*v[k];
        if (has_low[k] && v[k] > 0) upper += v[k];
      }
      bool all = true;
      for (int r = start; r < start+rows; ++r) {
        int64_t bound = high_base + 2*dot(hi[r],v) + upper;
        int64_t acc = raw_base + dot(a+r*K,v);
        assert(acc >= INT32_MIN && acc <= INT32_MAX && acc <= bound);
        int ref = y[r*N+j];
        assert(q.output(static_cast<int>(acc)) == ref);
        bool skip = bound <= threshold;
        assert(!skip || ref == -128);
        stats.zeros += ref == -128;
        stats.certified += skip;
        all &= skip;
      }
      if (all) {
        ++passed.back();
        stats.grouped += rows;
      }
      else {
        stats.dense_lo += rows*active_lo;
        stats.variable_planes += rows*active_lo;
      }
    }
  }
  constexpr int64_t macs = int64_t(M)*K*N;
  // Each "plane" counts a 1-bit activation times one int8 weight. The
  // 7+1 estimate excludes zero-column removal, unlike packed and variable.
  // All plane estimates exclude anchor setup, packing, control and memory.
  std::cout << sample << ',' << layer << ',' << 46+42*layer << ','
            << (dynamic ? "min32" : "static") << ',' << threshold << ','
            << M*N << ',' << stats.zeros << ',' << stats.certified << ','
            << stats.grouped << ',' << macs << ',' << stats.dense_hi << ','
            << stats.dense_lo << ',' << stats.anchor_products << ','
            << 8*macs << ',' << 8*macs-int64_t(stats.certified)*K << ','
            << 8*macs-int64_t(stats.grouped)*K << ','
            << 7*stats.dense_hi+stats.dense_lo << ','
            << stats.range_planes << ',' << stats.variable_planes;
  for (size_t i = 0; i < passed.size(); ++i)
    std::cout << (i == 0 ? ',' : '|') << passed[i];
  std::cout << '\n';
}
}  // namespace

int main(int argc, char** argv) {
  std::ifstream model("Platform/sw/models/bert_medium_int8.tflite",std::ios::binary);
  std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(model)),{});
  flatbuffers::Verifier verifier(bytes.data(),bytes.size());
  assert(tflite::VerifyModelBuffer(verifier));
  auto net = tflite::GetModel(bytes.data());
  auto g = net->subgraphs()->Get(0);
  std::string tag;
  std::ifstream("tools/gemm/evidence/mock-pc/trace_id.txt") >> tag;
  std::ifstream trace(argc > 1 ? std::string(argv[1]) :
                      "Platform/build/gemm-suite/traces/"+tag+"/outputs.bin",std::ios::binary);
  assert(trace && g->operators()->size() == 358);
  std::cout << "sample,layer,op,mode,threshold,outputs,zeros,certified,group_certified,"
               "dense_macs,high_macs,low_group_macs,anchor_macs,base_planes,"
               "individual_planes,group_planes,packed_group_planes,range_planes,"
               "range_split_group_planes,certified_columns_by_group\n";
  std::vector<int8_t> a,y;
  int seen = 0;
  for (int sample = 0; sample < 25; ++sample) {
    trace.seekg(2*M*4,std::ios::cur);
    for (int i = 0; i < 358; ++i) {
      int32_t h[6];
      trace.read(reinterpret_cast<char*>(h),sizeof(h));
      assert(trace && h[0]==sample && h[1]==i && h[4]>=0 && h[4]<=8 && h[5]>0);
      trace.seekg(4*h[4],std::ios::cur);
      if (i<45 || i>340 || (i-45)%42>1) {
        trace.seekg(h[5],std::ios::cur);
        continue;
      }
      bool input = (i-45)%42==0;
      auto op = g->operators()->Get(input ? i+1 : i);
      auto tensor = [&](int id){return g->tensors()->Get(id);};
      auto x = tensor(op->inputs()->Get(0));
      auto w = tensor(op->inputs()->Get(1));
      auto b = tensor(op->inputs()->Get(2));
      auto out = tensor(op->outputs()->Get(0));
      assert(h[2] == (input ? op->inputs()->Get(0) : op->outputs()->Get(0)));
      assert(h[5] == M*(input ? K : N) && h[3] == 9);
      auto& data = input ? a : y;
      data.resize(h[5]);
      trace.read(reinterpret_cast<char*>(data.data()),h[5]);
      assert(trace);
      if (input) continue;
      assert(w->shape()->Get(0)==N && w->shape()->Get(1)==K);
      assert(op->builtin_options_as_FullyConnectedOptions()->fused_activation_function()
             == tflite::ActivationFunctionType_RELU);
      auto weights = net->buffers()->Get(w->buffer())->data();
      auto bias = net->buffers()->Get(b->buffer())->data();
      assert(weights->size()==N*K && bias->size()==N*4);
      for (auto v : *w->quantization()->zero_point()) assert(v==0);
      assert(out->quantization()->zero_point()->Get(0)==-128);
      const double ratio = double(x->quantization()->scale()->Get(0)*
                                  w->quantization()->scale()->Get(0)) /
                           out->quantization()->scale()->Get(0);
      int shift;
      auto mult = std::llround(std::frexp(ratio,&shift)*(int64_t(1)<<31));
      if (mult==(int64_t(1)<<31)) { mult/=2; ++shift; }
      assert(shift<0 && shift>=-31 && mult>0 && mult<=INT32_MAX);
      for (bool dynamic : {false,true}) {
        evaluate(sample,(i-46)/42,a.data(),reinterpret_cast<const int8_t*>(weights->data()),
                 bias->data(),x->quantization()->zero_point()->Get(0),y.data(),
                 {int(mult),-shift},dynamic);
      }
      ++seen;
    }
  }
  assert(seen==200 && trace.peek()==EOF);
}
