#ifndef PLATFORM_SW_APP_GEMM_NODE_H_
#define PLATFORM_SW_APP_GEMM_NODE_H_
#include "tensorflow/lite/micro/micro_context.h"
#include "tensorflow/lite/micro/micro_allocator.h"

namespace gemm {
// TFLM passes the address of the node member of NodeAndRegistration[i].
// Resolve this once during Prepare. No changes to MicroGraph or the runner.
inline int node_index(TfLiteContext* context, const TfLiteNode* node) {
  auto& graph = tflite::GetMicroContext(context)->graph();
  if (graph.NumSubgraphs() != 1 || graph.GetCurrentSubgraphIndex() != 0) return -1;
  const auto* first = graph.GetAllocations()[0].node_and_registrations;
  const uintptr_t start = reinterpret_cast<uintptr_t>(&first[0].node);
  const uintptr_t addr = reinterpret_cast<uintptr_t>(node);
  if (addr < start || (addr-start) % sizeof(*first)) return -1;
  const size_t idx = (addr-start) / sizeof(*first);
  return idx < 358 && &first[idx].node == node ? int(idx) : -1;
}
}  // namespace gemm
#endif
