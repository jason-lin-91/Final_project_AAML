// Static complement to norm_test.cc. Check every edge that the fused code
// relies upon, including the last consumers of the eliminated tensors.
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <vector>
#include "tensorflow/lite/schema/schema_generated.h"

#ifdef NDEBUG
#error "Checks must be enabled"
#endif

int main(int argc, char** argv) {
  using namespace tflite;
  using Ids = std::vector<int>;
  assert(argc == 2);
  std::ifstream file(argv[1], std::ios::binary);
  std::vector<uint8_t> data((std::istreambuf_iterator<char>(file)), {});
  flatbuffers::Verifier verifier(data.data(), data.size());
  assert(VerifyModelBuffer(verifier));
  const auto* model = GetModel(data.data());
  const auto* g = model->subgraphs()->Get(0);
  const auto* ops = g->operators();
  const auto* tensors = g->tensors();
  assert(ops->size() == 358 && g->outputs()->size() == 1 && g->outputs()->Get(0) == 507);
  std::vector<Ids> users(tensors->size());
  for (unsigned i = 0; i < ops->size(); ++i) {
    auto* op = ops->Get(i);
    assert(op->outputs()->size()==1 && int(i)+150 == op->outputs()->Get(0));
    for (int id : *op->inputs()) if (id >= 0) users.at(id).push_back(i);
  }
  auto constant = [&](int id) {
    auto* t = tensors->Get(id);
    assert(id < 150 && !t->is_variable());
    const auto* bytes = model->buffers()->Get(t->buffer())->data();
    assert(bytes && bytes->size());
    return bytes;
  };
  auto* axis = constant(3);
  assert(axis->size() == 4 && flatbuffers::ReadScalar<int32_t>(axis->data()) == 2);
  assert(constant(145)->size()==1 && constant(145)->Get(0)==0);
  const BuiltinOperator kinds[] = {BuiltinOperator_ADD, BuiltinOperator_MEAN,
      BuiltinOperator_SQUARED_DIFFERENCE, BuiltinOperator_MEAN, BuiltinOperator_ADD,
      BuiltinOperator_RSQRT, BuiltinOperator_MUL, BuiltinOperator_MUL,
      BuiltinOperator_MUL, BuiltinOperator_SUB, BuiltinOperator_ADD};
  for (int l=0; l<8; ++l) {
    for (int base : {35,48}) {
      const int start = base + 42*l, y = 150 + start;
      const int gamma = ops->Get(start + 6)->inputs()->Get(1);
      const int beta = ops->Get(start + 9)->inputs()->Get(0);
      for (int id : {gamma, beta})
        assert(constant(id)->size()==512 && tensors->Get(id)->type()==TensorType_INT8);
      const Ids inputs[] = {{y-1, 150 + 42*l + (base==35 ? 16 : 45)}, {y,3},
          {y,y+1}, {y+2,3}, {y+3,145}, {y+4}, {y+5,gamma}, {y,y+6},
          {y+1,y+6}, {beta,y+8}, {y+7,y+9}};
      for (int i=0; i<11; ++i) {
        auto* op = ops->Get(start+i);
        auto* c = model->operator_codes()->Get(op->opcode_index());
        assert(std::max(int(c->builtin_code()),int(c->deprecated_builtin_code())) == kinds[i]);
        assert(Ids(op->inputs()->begin(), op->inputs()->end()) == inputs[i]);
        auto* t = tensors->Get(y+i);
        assert(t->type()==TensorType_INT8);
        const int width = i==1 || (i>=3 && i<=5) ? 1 : 512;
        assert(Ids(t->shape()->begin(),t->shape()->end()) == Ids({1,125,width}));
        if (i < 10) for (int user : users[y+i]) assert(user > start+i && user <= start+10);
      }
    }
  }
  std::puts("PASS 16 residual/norm chains, 176 nodes, 160 internal lifetimes, "
            "input order, constants, axis and shape");
}
