// Static shapes only. No model execution, board access or timing.
#include <algorithm>
#include <cassert>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <array>
#include <sstream>
#include <vector>

#include "public_testbench.h"
#include "tensorflow/lite/schema/schema_generated.h"

using namespace tflite;
using std::cout;
using std::string;

string shape(const Tensor* t) {
  std::ostringstream s;
  s << EnumNameTensorType(t->type());
  for (auto d : *t->shape()) s << 'x' << d;
  return s.str();
}

int dim(const Tensor* t, unsigned from_end) {
  return t->shape()->Get(t->shape()->size() - from_end);
}

int64_t elements(const Tensor* t) {
  int64_t n = 1;
  for (auto d : *t->shape()) {
    assert(d > 0);
    n *= d;
  }
  return n;
}

// Analytical schedule: no reuse across output tiles, full K held on chip.
// Count valid elements only, and no bus overhead, bias, or metadata.
struct Schedule {
  int64_t tile;
  int64_t starts = 0, chunks = 0, reads_a = 0, reads_b = 0, outputs = 0, spills = 0;
  void add(int64_t batch, int64_t m, int64_t n, int64_t k) {
    const auto mt = (m + tile - 1) / tile;
    const auto nt = (n + tile - 1) / tile;
    const auto kt = (k + 63) / 64;
    starts += batch * mt * nt;
    chunks += batch * mt * nt * kt;
    reads_a += batch * nt * m * k;
    reads_b += batch * mt * n * k;
    outputs += batch * m * n;
    spills += batch * m * n * (kt - 1) * 8;
  }
  void print() const {
    cout << "T=" << tile << " C_tiles=" << starts << " K_chunks=" << chunks
         << " A_bytes=" << reads_a << " B_bytes=" << reads_b
         << " A+B+Y_bytes=" << reads_a + reads_b + outputs
         << " buffer_bytes=" << 4 * tile * tile + 4 * tile * 64
         << " extra_if_spill_bytes=" << spills << "\n";
  }
};

int main() {
  std::ifstream file("Platform/sw/models/bert_medium_int8.tflite", std::ios::binary);
  std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(file)), {});
  flatbuffers::Verifier verifier(bytes.data(), bytes.size());
  assert(VerifyModelBuffer(verifier));
  auto model = GetModel(bytes.data());
  assert(model->subgraphs()->size() == 1);
  auto g = model->subgraphs()->Get(0);
  cout << "Static graph only. Op and tensor IDs start at 0. Ops=" << g->operators()->size() << "\n";
  cout << "Public mask ones:";
  for (const auto& mask : public_attention_mask) {
    int n = 0;
    for (int x : mask) {
      assert(x == 0 || x == 1);
      n += x;
    }
    cout << ' ' << n;
  }
  cout << "\n";
  std::map<string, std::vector<int>> groups;
  std::map<string, int64_t> macs, outputs;
  std::array<Schedule, 4> schedules = {{{8}, {16}, {32}, {64}}};
  int64_t total = 0, output_count = 0;
  int64_t max_folded = 0, max_bound = 0, channels = 0;
  for (unsigned i = 0; i < g->operators()->size(); ++i) {
    auto op = g->operators()->Get(i);
    auto code = model->operator_codes()->Get(op->opcode_index());
    auto kind = static_cast<BuiltinOperator>(std::max(int(code->builtin_code()),
                                                      int(code->deprecated_builtin_code())));
    auto tensor = [&](int id) { return g->tensors()->Get(id); };
    auto out = tensor(op->outputs()->Get(0));
    cout << i << " " << EnumNameBuiltinOperator(kind) << " in";
    for (int id : *op->inputs()) cout << " " << id;
    cout << " ->";
    for (int id : *op->outputs()) cout << " " << id << "=" << shape(tensor(id));
    if (kind == BuiltinOperator_FULLY_CONNECTED || kind == BuiltinOperator_BATCH_MATMUL) {
      auto x = tensor(op->inputs()->Get(0)), w = tensor(op->inputs()->Get(1));
      assert(x->type() == TensorType_INT8 && w->type() == TensorType_INT8 &&
             out->type() == TensorType_INT8);
      int k = dim(x, 1), n = dim(out, 1);
      int64_t m = elements(out) / n, batch = 1;
      std::ostringstream group;
      if (kind == BuiltinOperator_FULLY_CONNECTED) {
        assert(dim(w, 1) == k && dim(w, 2) == n && elements(x) == m * k);
        assert(w->quantization()->zero_point()->size() > 0);
        for (auto z : *w->quantization()->zero_point()) assert(z == 0);
        // Prove a conservative accumulator bound for this exact model.
        // FC weights are signed int8 [N,K]. BMM operands are dynamic.
        auto weights = model->buffers()->Get(w->buffer())->data();
        assert(weights && weights->size() == n * k);
        int id = op->inputs()->Get(2);
        auto bias = id < 0 ? nullptr : model->buffers()->Get(tensor(id)->buffer())->data();
        assert(id < 0 || (tensor(id)->type() == TensorType_INT32 &&
                          bias && bias->size() == 4 * n));
        int64_t za = x->quantization()->zero_point()->Get(0);
        for (int j = 0; j < n; ++j) {
          int64_t b = bias ? flatbuffers::ReadScalar<int32_t>(bias->data() + 4 * j) : 0;
          int64_t sum = 0, l1 = 0;
          for (int h = 0; h < k; ++h) {
            int v = weights->Get(j * k + h);
            if (v >= 128) v -= 256;
            sum += v;
            l1 += std::abs(v);
          }
          int64_t folded = b - za * sum;
          max_folded = std::max(max_folded, std::abs(folded));
          max_bound = std::max(max_bound, std::abs(folded) + 128 * l1);
          max_bound = std::max(max_bound, std::abs(b) + (128 + std::abs(za)) * l1);
          ++channels;
        }
        group << "FC";
        cout << " weight_zp=0 activation="
             << EnumNameActivationFunctionType(op->builtin_options_as_FullyConnectedOptions()->fused_activation_function());
      } else {
        auto opts = op->builtin_options_as_BatchMatMulOptions();
        assert(opts && !opts->adj_x());
        assert(dim(w, opts->adj_y() ? 1 : 2) == k && dim(w, opts->adj_y() ? 2 : 1) == n);
        m = dim(out, 2);
        batch = elements(out) / (m * n);
        assert(elements(x) == batch * m * k && elements(w) == batch * n * k);
        group << "BMM";
        cout << " adj_x=0 adj_y=" << opts->adj_y();
      }
      group << " batch=" << batch << " M=" << m << " N=" << n << " K=" << k;
      for (auto& schedule : schedules) schedule.add(batch, m, n, k);
      int64_t count = elements(out) * k;
      groups[group.str()].push_back(i);
      macs[group.str()] += count;
      outputs[group.str()] += elements(out);
      total += count;
      output_count += elements(out);
      cout << " A=" << shape(x) << " B=" << shape(w) << " " << group.str()
           << " MAC=" << count << " zero_points(A,B,Y)="
           << x->quantization()->zero_point()->Get(0) << ','
           << w->quantization()->zero_point()->Get(0) << ','
           << out->quantization()->zero_point()->Get(0);
    }
    cout << "\n";
  }
  for (const auto& [key, ids] : groups) {
    cout << key << " count=" << ids.size() << " MAC=" << macs[key]
         << " outputs=" << outputs[key] << " ops";
    for (auto id : ids) cout << " " << id;
    cout << "\n";
  }
  assert(max_bound <= INT32_MAX);
  cout << "FC channels=" << channels << " max_abs_folded_bias=" << max_folded
       << " max_abs_acc_bound_before_requant=" << max_bound << "\n";
  cout << "FC+BMM MAC=" << total << " outputs=" << output_count << "\n";
  cout << "Estimates only: T x T output tile, K chunk 64, double-buffer A/B, one int32 C, int8 Y.\n";
  for (const auto& schedule : schedules) schedule.print();
}
