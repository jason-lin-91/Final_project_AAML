// Host startup for the unchanged course runner. Both builds call it twice in
// one process. Only the observed link wraps the resolver's invoke callbacks.
#include <cstdio>
#include <cstdlib>
#if GEMM_MOCK
#include "gemm_mock.h"
#endif
#include "menu.h"
#include "model_data.h"
#include "tflm_runner.h"

alignas(16) unsigned char g_model[MODEL_SIZE];
int g_model_len = MODEL_SIZE;
void menu_run(const Menu*) {}

#if NATIVE_OBSERVE
#include <cstdint>
#include <cstring>
#include <vector>
#include "tensorflow/lite/micro/memory_helpers.h"
#include "tflm_ops.h"

// Only project/tflm_ops.cc receives this symbol rename in the observed link.
void native_register_original(ProjectOpResolver*);
namespace {
FILE* trace;
int sample, op;
using Invoke = TfLiteStatus (*)(TfLiteContext*, TfLiteNode*);
Invoke original[tflite::BuiltinOperator_MAX + 1];

void require(bool ok, const char* message) {
  if (ok) return;
  std::fprintf(stderr, "NATIVE_ERROR sample=%d op=%d %s\n", sample, op, message);
  std::exit(2);
}

void compare(int id, const char* field, const void* actual, size_t bytes) {
  static std::vector<uint8_t> expected;
  expected.resize(bytes);
  require(std::fread(expected.data(), 1, bytes, trace) == bytes, "truncated reference");
  const auto* data = static_cast<const uint8_t*>(actual);
  if (!std::memcmp(data, expected.data(), bytes)) return;
  size_t i = 0;
  while (i < bytes && data[i] == expected[i]) ++i;
  std::fprintf(stderr, "FIRST_DIFF sample=%d op=%d tensor=%d field=%s byte=%zu "
               "reference=0x%02x candidate=0x%02x\n",
               sample, op, id, field, i, expected[i], data[i]);
  std::exit(3);
}

void inspect(TfLiteContext* ctx, int id, bool input) {
  const auto* tensor = ctx->GetEvalTensor(ctx, id);
  size_t bytes = 0;
  require(tensor && tensor->data.raw &&
          tflite::TfLiteEvalTensorByteLength(tensor, &bytes) == kTfLiteOk &&
          bytes > 0 && bytes <= TENSOR_ARENA_SIZE, "invalid tensor");
  if (input) {
    require(tensor->type == kTfLiteInt32 && bytes == 500, "unexpected public input");
    compare(id, "input", tensor->data.raw, bytes);
    return;
  }
  // Binary format written by suite_main.cc on the original PC reference.
  const int rank = tensor->dims ? tensor->dims->size : 0;
  const int32_t header[] = {sample, op, id, int(tensor->type), rank, int(bytes)};
  compare(id, "header", header, sizeof(header));
  if (rank) compare(id, "shape", tensor->dims->data, sizeof(int) * rank);
  compare(id, "output", tensor->data.raw, bytes);
}

template<int code>
TfLiteStatus observe(TfLiteContext* ctx, TfLiteNode* node) {
  require(sample < 5, "too many operators");
  if (!op) {
    inspect(ctx, 0, true);
    inspect(ctx, 1, true);
  }
  const auto status = original[code](ctx, node);
  if (status != kTfLiteOk) return status;
  require(node->outputs && node->outputs->size == 1, "expected one output");
  inspect(ctx, node->outputs->data[0], false);
  if (++op == 358) {
    std::printf("TRACE_OK sample=%d ops=%d\n", sample, op);
    op = 0;
    ++sample;
  }
  return status;
}

template<int code>
void wrap(ProjectOpResolver* resolver) {
  // FindOp exposes a const view into this mutable resolver's own copies.
  auto* reg = const_cast<TfLiteRegistration*>(resolver->FindOp(tflite::BuiltinOperator(code)));
  if (reg) {
    require(reg->invoke && reg->invoke != observe<code>, "bad registration");
    original[code] = reg->invoke;
    reg->invoke = observe<code>;
  }
  wrap<code - 1>(resolver);
}
template<> void wrap<-1>(ProjectOpResolver*) {}
}  // namespace

void tflm_register_project_ops(ProjectOpResolver* resolver) {
  native_register_original(resolver);
  wrap<tflite::BuiltinOperator_MAX>(resolver);
}
#endif

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  if (argc != 2 + NATIVE_OBSERVE) return 1;
  FILE* model = std::fopen(argv[1], "rb");
  if (!model || std::fread(g_model, 1, MODEL_SIZE, model) != MODEL_SIZE ||
      std::fgetc(model) != EOF || std::fclose(model)) return 1;
#if NATIVE_OBSERVE
  trace = std::fopen(argv[2], "rb");
  require(trace, "cannot open PC trace");
#endif
  for (int round = 1; round <= 2; ++round) {
    std::printf("NATIVE_ROUND %d\n", round);
#if NATIVE_OBSERVE
    sample = op = 0;
    require(!std::fseek(trace, 0, SEEK_SET), "cannot rewind PC trace");
#endif
    tflm_run_inference();
#if GEMM_MOCK
    // Read-only observation after the entire runner returns. No driver calls.
    const auto& s = gm::stats();
    std::printf("NATIVE_LAST_MOCK commands=%llu tile_commands=%llu\n",
                (unsigned long long)s.commands, (unsigned long long)s.tile_commands);
#endif
#if NATIVE_OBSERVE
    require(sample == 5 && op == 0, "incomplete operator coverage");
#endif
  }
  return 0;
}
