// Standalone host diagnostic. No candidate code, public samples or traces.
// For the pinned graph, prove which outputs can be elided and which only
// require row 0. Exercise all byte values through the actual registered
// kernels in one synthetic invocation. Build via proof.py.
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <numeric>
#include <vector>

#include "tensorflow/lite/kernels/internal/reference/strided_slice.h"
#include "tensorflow/lite/micro/kernels/mul.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tflm_ops.h"

// QuantizationOpData is private in the course patch.
#include "tensorflow/lite/micro/kernels/batch_matmul.cc"

#if defined(NDEBUG) || USE_NPU
#error "Requires a checked, host-only reference build"
#endif

namespace {
using namespace tflite;
using Dims = std::vector<int>;
constexpr int kLen = 125;
constexpr int kOps = 358;
const Model* model;
const SubGraph* graph;
std::vector<Dims> users;
alignas(16) uint8_t arena[TENSOR_ARENA_SIZE];
bool fixed(int l) { return l != 1 && l != 4; }

const Operator* op(int i) { return graph->operators()->Get(i); }
int in(int i, int n = 0) { return op(i)->inputs()->Get(n); }
int out(int i) { return op(i)->outputs()->Get(0); }
const Tensor* tensor(int id) { return graph->tensors()->Get(id); }
const flatbuffers::Vector<uint8_t>* bytes(int id) {
  return model->buffers()->Get(tensor(id)->buffer())->data();
}
BuiltinOperator kind(int i) {
  const auto* code = model->operator_codes()->Get(op(i)->opcode_index());
  return BuiltinOperator(std::max(int(code->builtin_code()), int(code->deprecated_builtin_code())));
}
Dims shape(int id) {
  auto d = tensor(id)->shape();
  return Dims(d->begin(), d->end());
}
int zp(int id) {
  const auto* q = tensor(id)->quantization();
  assert(tensor(id)->type() == TensorType_INT8 && q && q->zero_point()->size() == 1);
  return q->zero_point()->Get(0);
}
int c32(int id, int j) {
  assert(tensor(id)->type() == TensorType_INT32 && bytes(id) && !tensor(id)->is_variable());
  assert(4*(j+1) <= int(bytes(id)->size()));
  return flatbuffers::ReadScalar<int32_t>(bytes(id)->data()+4*j);
}
void scalar(int id, int value) {
  assert(shape(id).empty() && bytes(id) && bytes(id)->size() == 1);
  assert(!tensor(id)->is_variable() && int8_t(bytes(id)->Get(0)) == value);
}

void attention_graph(int l) {
  const int b = 42*l;
  const Dims seq{1,125,512}, split{1,125,8,64}, heads{1,8,125,64};
  const Dims scores{1,8,125,125}, flat{125,512};
  // Exact consumer sets, including every edge crossing a fused region.
  const auto edge = [&](int i, BuiltinOperator code, int src, int dst, const Dims& dims) {
    assert(kind(i+b) == code && in(i+b) == out(src+b));
    const int id = out(i+b);
    assert(shape(id) == dims && tensor(id)->type() == TensorType_INT8);
    assert(users[id] == Dims({dst+b}));
  };
  for (int i : {17, 20, 28}) {
    edge(i, BuiltinOperator_FULLY_CONNECTED, 16, i+1, seq);
    edge(i+1, BuiltinOperator_RESHAPE, i, i+2, split);
    edge(i+2, BuiltinOperator_TRANSPOSE, i+1, i == 28 ? 31 : 23, heads);
    assert(in(i+1+b, 1) == 4 && in(i+2+b, 1) == 5);
  }
  edge(23, BuiltinOperator_BATCH_MATMUL, 22, 24, scores);
  edge(24, BuiltinOperator_MUL, 23, 25, scores);
  edge(25, BuiltinOperator_ADD, 24, 26, scores);
  edge(26, BuiltinOperator_ADD, 25, 27, scores);
  edge(27, BuiltinOperator_SOFTMAX, 26, 31, scores);
  edge(31, BuiltinOperator_BATCH_MATMUL, 27, 32, heads);
  edge(32, BuiltinOperator_TRANSPOSE, 31, 33, split);
  edge(33, BuiltinOperator_RESHAPE, 32, 34, flat);
  edge(34, BuiltinOperator_FULLY_CONNECTED, 33, 35, flat);
  assert(in(23+b,1) == out(19+b) && in(31+b,1) == out(30+b));
  assert(in(24+b,1) == 138 && in(25+b,1) == out(4) && in(26+b,1) == 137);
  assert(in(32+b,1) == 5 && in(33+b,1) == 6);
  assert(shape(in(34+b,1)) == Dims({512,512}) && shape(in(34+b,2)) == Dims({512}));
  assert(bytes(in(34+b,1)) && bytes(in(34+b,2)));
  const auto* qk = op(23+b)->builtin_options_as_BatchMatMulOptions();
  const auto* pv = op(31+b)->builtin_options_as_BatchMatMulOptions();
  assert(qk && !qk->adj_x() && qk->adj_y() && pv && !pv->adj_x() && !pv->adj_y());
  // RESHAPE and TRANSPOSE only rearrange bytes. V is not requantized.
  for (int i : {28,29,31,32}) assert(zp(out(i+b)) == zp(out(i+1+b)));
}

void tail_graph() {
  assert(kind(353) == BuiltinOperator_STRIDED_SLICE && in(353) == out(352));
  assert(shape(in(353)) == Dims({1,125,512}) && shape(out(353)) == Dims({1,512}));
  int saved_cpu = 0;
  for (int i=328; i<=352; ++i) {
    const int id = out(i);
    assert(!users[id].empty() && tensor(id)->type() == TensorType_INT8);
    for (int u : users[id]) assert(u > i && u <= 353);
    const Dims y = shape(id);
    assert(y == Dims({125,512}) || y == Dims({1,125,512}) ||
           y == Dims({1,125,1}) || y == Dims({1,125,2048}));
    const int width = y.back();
    if (kind(i) != BuiltinOperator_FULLY_CONNECTED) saved_cpu += 124*width;
    switch (kind(i)) {
      case BuiltinOperator_MEAN:
        assert(shape(in(i)) == Dims({1,125,512}) && width == 1);
        assert(c32(in(i,1),0) == 2 && bytes(in(i,1))->size() == 4);
        break;
      case BuiltinOperator_FULLY_CONNECTED:
        assert((i == 328 || i == 340 || i == 341) && bytes(in(i,1)) && bytes(in(i,2)));
        assert(shape(in(i,1)) == Dims({width,shape(in(i)).back()}));
        assert(shape(in(i,2)) == Dims({width}));
        break;
      case BuiltinOperator_MUL: case BuiltinOperator_RSQRT: case BuiltinOperator_ADD:
      case BuiltinOperator_SUB: case BuiltinOperator_SQUARED_DIFFERENCE:
        for (int src : *op(i)->inputs()) {
          const auto d = shape(src);
          if (src < 150) {
            assert(bytes(src) && (d.empty() || d == Dims({width}) || d == Dims({1})));
          } else {
            assert(d.size() >= 2 && d[d.size()-2] == 125 && (d.back()==1 || d.back()==width));
          }
        }
        break;
      default: assert(false);
    }
  }
  assert(saved_cpu == 889824);
  std::printf("TAIL op328..352 users closed to slice353, all row-local, CPU outputs removed=%d\n", saved_cpu);
}

// Potential custom model only. Count data payloads whose only user is
// one eliminated Q or K projection and whose buffer is not shared.
void model_budget() {
  size_t weights = 0, biases = 0;
  for (int l : {0, 2, 3, 5, 6, 7}) {
    for (int i : {17 + 42*l, 20 + 42*l}) {
      for (int k : {1, 2}) {
        int id = in(i, k);
        assert(users.at(id) == Dims({i}) && bytes(id));
        const auto* param = tensor(id);
        for (auto* other : *graph->tensors())
          assert(other == param || other->buffer() != param->buffer());
        if (k == 1) {
          assert(param->type() == TensorType_INT8 && bytes(id)->size() == 512*512);
          weights += bytes(id)->size();
        } else {
          assert(param->type() == TensorType_INT32 && bytes(id)->size() == 4*512);
          biases += bytes(id)->size();
        }
      }
    }
  }
  std::printf("CUSTOM_MODEL_CANDIDATE unique Q/K weight_bytes=%zu bias_bytes=%zu "
              "payload=%zu (unchanged file)\n", weights, biases, weights+biases);
}

void check_graph() {
  assert(model->subgraphs()->size() == 1 && graph->operators()->size() == kOps);
  assert(graph->inputs()->size() == 2 && graph->inputs()->Get(0)==0 && graph->inputs()->Get(1)==1);
  assert(graph->outputs()->size() == 1 && graph->outputs()->Get(0) == out(357));
  users.resize(graph->tensors()->size());
  for (int i=0; i<kOps; ++i) {
    assert(op(i)->outputs()->size()==1 && out(i)==i+150);
    assert(!bytes(out(i)) && !tensor(out(i))->is_variable());
    for (int id : *op(i)->inputs()) if (id >= 0) users.at(id).push_back(i);
  }
  // Both legal mask bits follow one common scalar map, independent of position.
  assert(kind(0)==BuiltinOperator_RESHAPE && in(0)==0);
  assert(kind(1)==BuiltinOperator_CAST && in(1)==out(0));
  assert(kind(2)==BuiltinOperator_QUANTIZE && in(2)==out(1));
  assert(kind(3)==BuiltinOperator_SUB && in(3,0)==149 && in(3,1)==out(2));
  assert(kind(4)==BuiltinOperator_MUL && in(4,0)==out(3) && in(4,1)==148);
  assert(shape(out(4))==Dims({1,1,1,125}));
  scalar(149,127); scalar(148,-128); scalar(138,127); scalar(137,0);
  const int perm[] = {0,2,1,3};
  for (int j=0; j<4; ++j) assert(c32(5,j)==perm[j]);
  for (int l=0; l<8; ++l) attention_graph(l);
  model_budget();
  std::puts("GRAPH all 8 layers op17..34+42L consumers closed, permutation=0,2,1,3");
  tail_graph();
}

// All possible sums of 125 signed bytes. For each sum construct one column
// attaining it, and compare the unmodified dot product with the reduced form.
// All products have the same factor 2 and the partial sums fit int32.
void sums(const QuantizationOpData& q) {
  constexpr int n = 255*kLen+1;
  std::vector<int8_t> v(n*kLen), p(kLen,-126), y(n);
  for (int i=0; i<n; ++i)
    for (int j=0; j<kLen; ++j)
      v[kLen*i+j] = std::min(255, std::max(0, i-255*j))-128;
  FullyConnectedParams a = {};
  a.input_offset = -q.lhs_zero_point;
  a.weights_offset = -q.rhs_zero_point;
  a.output_offset = q.output_zero_point;
  a.output_multiplier = q.output_multiplier;
  a.output_shift = q.output_shift;
  a.quantized_activation_min = q.output_activation_min;
  a.quantized_activation_max = q.output_activation_max;
  const int vd[] = {1,1,n,kLen}, pd[] = {1,1,kLen,1}, yd[] = {1,1,1,n};
  reference_ops::BatchMatMul<int8_t,int32_t>(a, RuntimeShape(4,vd), v.data(),
      RuntimeShape(4,pd), p.data(), RuntimeShape(4,yd), y.data());
  for (int i=0; i<n; ++i) {
    const int acc = 2*(i-128*kLen-kLen*q.rhs_zero_point);
    const int raw = MultiplyByQuantizedMultiplier(acc,q.output_multiplier,q.output_shift)
                    + q.output_zero_point;
    assert(y[i] == std::max(-128, std::min(127,raw)));
  }
}

void bmm2(int i, int l, const TfLiteNode* node) {
  const auto& q = *static_cast<const OpData*>(node->user_data)->quantization;
  assert(q.lhs_zero_point == -128 && q.lhs_zero_point == zp(in(i)) &&
         q.rhs_zero_point == zp(in(i,1)) && q.output_zero_point == zp(out(i)));
  assert(q.output_activation_min == -128 && q.output_activation_max == 127);
  // Compare with archived independently extracted v1 constants, not outputs.
  const int expected[][4] = {
    {-13,-14,1804214531,-7}, {4,23,1443500273,-7}, {19,37,1916280665,-7},
    {-4,-25,2111919624,-7}, {-14,-3,1328061720,-6}, {30,1,1487727553,-5},
    {9,3,1156589196,-4}, {2,-6,1705712829,-6}
  };
  assert(q.rhs_zero_point==expected[l][0] && q.output_zero_point==expected[l][1] &&
         q.output_multiplier==expected[l][2] && q.output_shift==expected[l][3]);
  if (fixed(l)) sums(q);
  std::printf(" L=%d BMM2=%d za=%d zb=%d zy=%d multiplier=%d shift=%d exact_sums=%d\n",
      l, i, q.lhs_zero_point, q.rhs_zero_point, q.output_zero_point,
      q.output_multiplier, q.output_shift, fixed(l) ? 255*kLen+1 : 0);
}

void slice(const TfLiteNode* node) {
  const auto& s = *static_cast<const StridedSliceParams*>(node->user_data);
  assert(s.start_indices_count == 3 && s.stop_indices_count == 3 && s.strides_count == 3);
  for (int j=0; j<3; ++j)
    assert(s.start_indices[j] == c32(in(353,1),j) && s.stop_indices[j] == c32(in(353,2),j)
           && s.strides[j] == c32(in(353,3),j));
  // Trace exact source indices, using the actual prepared slice options.
  std::vector<int32_t> index(kLen*512), picked(512);
  std::iota(index.begin(),index.end(),0);
  const int xd[]={1,125,512}, yd[]={1,512};
  reference_ops::StridedSlice(s,RuntimeShape(3,xd),index.data(),RuntimeShape(2,yd),picked.data());
  assert(std::equal(picked.begin(),picked.end(),index.begin()));
  std::puts("SLICE op353 source indices 0..511 only");
}

using Eval = TfLiteStatus (*)(TfLiteContext*, TfLiteNode*);
Eval stock[BuiltinOperator_MAX+1];
int count;

TfLiteStatus probe(TfLiteContext* ctx, TfLiteNode* node) {
  const int i = count++;
  assert(node->outputs->size == 1 && node->outputs->data[0] == out(i));
  const auto status = stock[kind(i)](ctx,node);
  if (status != kTfLiteOk) return status;
  auto* y = ctx->GetEvalTensor(ctx,out(i))->data.int8;
  if (i==4) {
    for (int j=0; j<kLen; ++j) assert(y[j] == 127);
    std::puts("MASK op0..4 both input bits 0,1 -> signed byte 127");
  }
  if (i==353) slice(node);
  if (i<17 || i>328) return kTfLiteOk;
  const int l=(i-17)/42, rel=i-l*42;
  if (rel == 23) {
    // Cover all possible inputs to the elementwise score transform.
    for (int j=0; j<8*kLen*kLen; ++j) y[j] = (j%256)-128;
  }
  if (rel >= 24 && rel <= 26) {
    const auto range = std::minmax_element(y,y+256);
    for (int j=0; j<8*kLen*kLen; ++j) assert(y[j] == y[j%256]);
    if (rel == 24) {
      const auto& q = *static_cast<const OpDataMul*>(node->user_data);
      assert(q.input1_zero_point == zp(in(i)) && q.input2_zero_point == zp(in(i,1))
             && q.output_zero_point == zp(out(i)));
      std::printf("L=%d op=%d MUL[all 256] mul=%d shift=%d runs=",l,i,q.output_multiplier,q.output_shift);
      for (int j=0; j<256;) {
        int end = j+1;
        while (end<256 && y[end]==y[j]) ++end;
        std::printf("[%d..%d]=%d ",j-128,end-129,int(y[j]));
        j=end;
      }
      assert(*range.first == (l==1 ? 125 : l==4 ? 126 : 127) && *range.second == 127);
    } else {
      std::printf("ADD%d=[%d..%d] ",rel-24,int(*range.first),int(*range.second));
    }
    if (fixed(l)) assert(*range.first == *range.second);
  }
  if (rel==27 && fixed(l)) {
    for (int j=0; j<8*kLen*kLen; ++j) assert(y[j] == -126);
    std::printf("p=-126");
  }
  if (rel==31) bmm2(i,l,node);
  if ((rel==33 || rel==34) && fixed(l))
    for (int j=512; j<kLen*512; ++j) assert(y[j] == y[j%512]);
  return kTfLiteOk;
}

void register_probe(ProjectOpResolver& r) {
  r.AddAdd(); r.AddBatchMatMul(); r.AddCast(); r.AddDequantize(); r.AddFullyConnected();
  r.AddGather(); r.AddMean(); r.AddMul(); r.AddQuantize(); r.AddReshape(); r.AddRsqrt();
  r.AddSoftmax(); r.AddSquaredDifference(); r.AddStridedSlice(); r.AddSub(); r.AddTanh();
  r.AddTranspose(); r.AddRelu();
  for (int i=0; i<kOps; ++i) {
    const auto code = kind(i);
    if (stock[code]) continue;
    auto* reg = const_cast<TfLiteRegistration*>(r.FindOp(code));
    assert(reg && reg->invoke);
    stock[code] = reg->invoke;
    reg->invoke = probe;
  }
}
}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout,nullptr,_IOLBF,0);
  assert(argc==2);
  std::ifstream file(argv[1],std::ios::binary);
  std::vector<uint8_t> data((std::istreambuf_iterator<char>(file)), {});
  flatbuffers::Verifier verifier(data.data(),data.size());
  assert(VerifyModelBuffer(verifier));
  model = GetModel(data.data());
  graph = model->subgraphs()->Get(0);
  check_graph();
  ProjectOpResolver resolver;
  register_probe(resolver);
  tflite::MicroInterpreter interpreter(model,resolver,arena,sizeof(arena));
  assert(interpreter.AllocateTensors()==kTfLiteOk);
  for (int k=0; k<2; ++k) {
    auto* input = interpreter.input(k);
    assert(input->type == kTfLiteInt32 && input->bytes == sizeof(int32_t)*kLen);
    for (int j=0; j<kLen; ++j) input->data.i32[j] = k==0 ? int(j<61) : j+1;
  }
  assert(interpreter.Invoke()==kTfLiteOk && count==kOps);
  std::puts("PASS graph + 8x256 score inputs + 6x31876 V sums + first-row closure");
}
