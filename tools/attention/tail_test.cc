// Standalone test for the one-row Eval adapter. No interpreter or model required.
#include <cassert>
#include <cstdio>

#include "attention_tail.h"

namespace {
TfLiteEvalTensor tensors[4];
int calls;
TfLiteStatus result;

TfLiteEvalTensor* lookup(const TfLiteContext*, int id) {
  // Constant tensor 22 must never be rebound or even requested.
  assert(id >= 150 && id < 154);
  return &tensors[id - 150];
}

TfLiteStatus inspect(TfLiteContext* ctx, TfLiteNode* node) {
  ++calls;
  assert(tensors[1].dims != tensors[2].dims);
  for (int i = 0; i < 3; ++i) {
    auto* t = lookup(ctx, 150 + i);
    assert(t->dims->size == (i == 0 ? 2 : 3));
    assert(t->dims->data[0] == 1);
    if (i) assert(t->dims->data[1] == 1);
    assert(t->dims->data[t->dims->size - 1] == 512);
  }
  assert(node->inputs->data[2] == 22);
  return result;
}

TfLiteStatus alias(TfLiteContext* ctx, TfLiteNode*) {
  ++calls;
  auto* d = lookup(ctx, 150)->dims;
  assert(d->size == 3 && d->data[0] == 1 && d->data[1] == 1);
  assert(d->data[2] == 1 || d->data[2] == 2048);
  return kTfLiteOk;
}
}  // namespace

int main() {
  TfLiteContext ctx = {};
  ctx.GetEvalTensor = lookup;
  TfLiteNode node = {};
  int in[] = {3, 150, 151, 22}, out[] = {1, 152};
  node.inputs = reinterpret_cast<TfLiteIntArray*>(in);
  node.outputs = reinterpret_cast<TfLiteIntArray*>(out);

  // The output and second input share immutable shape storage. They must
  // receive separate temporary pointers even when their data is aliased.
  static const int a[] = {2, 125, 512}, b[] = {3, 1, 125, 512};
  auto* da = reinterpret_cast<TfLiteIntArray*>(const_cast<int*>(a));
  auto* db = reinterpret_cast<TfLiteIntArray*>(const_cast<int*>(b));
  int8_t data[512] = {};
  for (auto& t : tensors) {
    t.type = kTfLiteInt8;
    t.dims = db;
    t.data.int8 = data;
  }
  tensors[0].dims = da;
  const TfLiteStatus outcomes[] = {kTfLiteOk, kTfLiteError};
  for (auto expected : outcomes) {
    result = expected;
    assert(attention::first_row(&ctx, &node, inspect) == expected);
    assert(tensors[0].dims == da && tensors[1].dims == db && tensors[2].dims == db);
    for (auto& t : tensors) assert(t.data.int8 == data);
  }
  // Reject after input views were installed, without invoking the operator.
  tensors[2].type = kTfLiteInt32;
  assert(attention::first_row(&ctx, &node, inspect) == kTfLiteError);
  assert(calls == 2 && tensors[0].dims == da && tensors[1].dims == db);
  // Repeated tensor descriptors must be restored exactly once.
  in[2] = out[1] = 150;
  int dims[] = {3, 1, 125, 1};
  auto* d = reinterpret_cast<TfLiteIntArray*>(dims);
  tensors[0].dims = d;
  const int widths[] = {1, 2048};
  for (int width : widths) {
    dims[3] = width;
    assert(attention::first_row(&ctx, &node, alias) == kTfLiteOk);
    assert(tensors[0].dims == d && dims[2] == 125 && dims[3] == width);
  }
  dims[2] = 124;
  assert(attention::first_row(&ctx, &node, alias) == kTfLiteError);
  assert(calls == 4 && tensors[0].dims == d);
  std::puts("PASS first_row: mixed rank, shared dims, alias, rollback, kernel error");
}
