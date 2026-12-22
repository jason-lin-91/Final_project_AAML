#ifndef PLATFORM_SW_PROJECT_ATTENTION_TAIL_H_
#define PLATFORM_SW_PROJECT_ATTENTION_TAIL_H_

#include <new>

#include "tensorflow/lite/c/common.h"

namespace attention {
namespace row_detail {

// Only used after the caller has matched the pinned, single-subgraph model.
// IDs below 150 are constants or graph inputs. In the selected operators
// every other tensor is a sequence activation [125,D] or [1,125,D].
// Tensor shapes may point into shared read-only FlatBuffer storage.
struct RowView {
  RowView() = default;
  RowView(const RowView&) = delete;
  RowView& operator=(const RowView&) = delete;

  TfLiteEvalTensor* tensor = nullptr;
  TfLiteIntArray* saved;
  alignas(TfLiteIntArray) unsigned char storage[sizeof(TfLiteIntArray) +
                                               3 * sizeof(int)];

  bool bind(TfLiteEvalTensor* t) {
    if (!t || !t->dims || t->type != kTfLiteInt8) return false;
    const int rank = t->dims->size;
    const int* shape = t->dims->data;
    if (rank != 2 && !(rank == 3 && shape[0] == 1)) return false;
    const int width = shape[rank - 1];
    if (shape[rank - 2] != 125 ||
        (width != 1 && width != 512 && width != 2048)) return false;

    auto* row = new (storage) TfLiteIntArray;
    row->size = rank;
    for (int i = 0; i < rank - 1; ++i) row->data[i] = 1;
    row->data[rank - 1] = width;
    tensor = t;
    saved = t->dims;
    t->dims = row;
    return true;
  }

  ~RowView() {
    if (tensor) tensor->dims = saved;
  }
};

}  // namespace row_detail

// Nodes 328..352 only feed row 0 of slice 353. MEAN still reduces the
// entire last dimension and SQUARED_DIFFERENCE still broadcasts its mean.
// Reuse the prepared kernels and their original rounding. The caller can
// also use this for one projection and replicate its result after return.
inline TfLiteStatus first_row(
    TfLiteContext* ctx, TfLiteNode* node,
    TfLiteStatus (*original)(TfLiteContext*, TfLiteNode*)) {
  if (!ctx || !ctx->GetEvalTensor || !node || !original || !node->inputs ||
      !node->outputs || node->inputs->size < 1 || node->inputs->size > 3 ||
      node->outputs->size != 1 || node->outputs->data[0] < 150) {
    return kTfLiteError;
  }
  row_detail::RowView views[4];  // At most three inputs and one output.
  int used = 0;
  const int count = node->inputs->size;
  for (int i = 0; i <= count; ++i) {
    const int id = i < count ? node->inputs->data[i] : node->outputs->data[0];
    if (id < 0) return kTfLiteError;
    if (id < 150) continue;
    auto* t = ctx->GetEvalTensor(ctx, id);
    int j = 0;
    while (j < used && views[j].tensor != t) ++j;
    if (j == used) {
      if (!views[used].bind(t)) return kTfLiteError;
      ++used;
    }
  }
  return original(ctx, node);  // All original dims pointers restored on exit.
}

}  // namespace attention

#endif  // PLATFORM_SW_PROJECT_ATTENTION_TAIL_H_
