// Isolated host observer. Only this diagnostic link reads or writes a trace.
// The unobserved runner link and the candidate never read reference data.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "attention.h"
#if ATTENTION_LAYOUT
#include "attention_layout.h"
#if ATTENTION_QK
#include "attention_lut.h"
#endif
#endif
#if ATTENTION_NORM
#include "attention_norm.h"
#endif
#include "menu.h"
#include "model_data.h"
#include "model_io.h"
#include "public_testbench.h"
#include "tensorflow/lite/micro/memory_helpers.h"
#include "tensorflow/lite/micro/micro_interpreter.h"

alignas(16) uint8_t g_model[MODEL_SIZE];
int g_model_len = MODEL_SIZE;
void menu_run(const Menu*) {}
void reset_profile_state();
void print_profile_summary();

namespace {
using Clock = std::chrono::steady_clock;
using Kernel = TfLiteStatus (*)(TfLiteContext*, TfLiteNode*);
using namespace attention;
alignas(16) uint8_t arena[TENSOR_ARENA_SIZE];
constexpr int lengths[] = {1, 2, 3, 7, 8, 9, 15, 16, 17, 31,
                           32, 33, 63, 64, 65, 95, 96, 123, 124, 125};
constexpr bool enabled = ATTENTION_FIXED || ATTENTION_LUT || ATTENTION_TAIL || ATTENTION_NORM;
Kernel original[tflite::BuiltinOperator_MAX + 1];
FILE* trace;
int sample, op, ignored, partial, poison;
bool record, drift;
size_t checked, total;
size_t internal;
int shared_heads;

void require(bool ok, const char* msg) {
  if (ok) return;
  std::fprintf(stderr, "ERROR sample=%d op=%d %s\n", sample, op, msg);
  std::exit(2);
}

void check(const void* ptr, size_t bytes, size_t keep, const char* field) {
  if (record) {
    require(keep == bytes && std::fwrite(ptr, 1, bytes, trace) == bytes, "write");
    return;
  }
  static std::vector<uint8_t> ref;
  ref.resize(bytes);
  require(std::fread(ref.data(), 1, bytes, trace) == bytes, "short trace");
  const auto* data = static_cast<const uint8_t*>(ptr);
  if (!keep || !std::memcmp(data, ref.data(), keep)) return;
  size_t i = 0;
  while (i < keep && data[i] == ref[i]) ++i;
  std::fprintf(stderr, "FIRST_DIFF sample=%d op=%d field=%s byte=%zu "
               "expected=%02x got=%02x\n", sample, op, field, i, ref[i], data[i]);
  std::exit(3);
}

// Independent allowlist. A candidate cannot expand the mask by reporting
// different paths, and every op's metadata must still agree.
Path expected(int i) {
  if (drift) return Original;
  if (ATTENTION_TAIL && i >= 328 && i <= 352) return FirstRow;
  if (ATTENTION_NORM) {
#if ATTENTION_EMBED
    if (i >= 6 && i <= 16) return i == 16 ? NormEnd : NormStep;
#endif
    for (int j = 0; j < 8; ++j) {
      for (int base : {35,48}) {
        const int step = i - 42*j - base;
        if (step >= 0 && step < 10) return NormStep;
        if (step == 10) return NormEnd;
      }
    }
  }
  if (ATTENTION_FIXED) {
    for (int start : {17, 101, 143, 227, 269, 311}) {
      int k = i - start;
      if ((k >= 0 && k <= 10) || (k >= 12 && k <= 15)) return Removed;
      if (k == 11) return ReduceV;
      if (k == 16) return FirstRow;
      if (k == 17) return ATTENTION_NORM ? FirstRow : Broadcast;
    }
  }
  if (ATTENTION_LUT) {
    for (int start : {66, 192}) {
#if ATTENTION_QK
      if (i == start - 1) return BoundedScores;
#endif
      if (i == start) return Lookup;
      if (i == start + 1 || i == start + 2) return Removed;
      if (i == start + 3) return ATTENTION_LAYOUT ? PackedWeights : CopyWeights;
      if (ATTENTION_LAYOUT) {
        if (i == start + 4) return MixV;
        if (i >= start + 5 && i <= start + 8) return Removed;
        if (i == start + 9) return MergeHeads;
      }
    }
  }
  return Original;
}

template<int code>
TfLiteStatus inspect(TfLiteContext* ctx, TfLiteNode* node) {
  require(node->outputs && node->outputs->size == 1 && op < 358, "output count");
  int id = node->outputs->data[0];
  require(id == 150 + op, "order");
  auto* t = ctx->GetEvalTensor(ctx, id);
  auto* dims = t->dims;
  size_t bytes = 0;
  require(t->data.raw && tflite::TfLiteEvalTensorByteLength(t, &bytes) == kTfLiteOk
          && bytes && bytes <= sizeof arena, "tensor");
  const Path path = expected(op);
  size_t keep = bytes;
  if (path == Removed || path == Lookup || path == NormStep ||
      path == PackedWeights)
    keep = 0;
#if ATTENTION_QK
  if (path == BoundedScores) keep = 0;
#endif
  if (path == FirstRow) {
    require(bytes % 125 == 0 && t->type == kTfLiteInt8, "row size");
    keep = bytes / 125;
  }
  // This group has no in-place alias with live inputs (also verified by
  // successful execution with and without poisoning). Check no tail writes.
  if (poison >= 0 && keep < bytes)
    std::memset(t->data.raw + keep, poison, bytes - keep);
  auto result = original[code](ctx, node);
  if (result != kTfLiteOk) return result;
  require(observed(op) == path, "unexpected dispatch or silent fallback");
  require(t->dims == dims, "changed shape pointer");
  if (poison >= 0 && keep < bytes)
    for (size_t i = keep; i < bytes; ++i)
      require(uint8_t(t->data.raw[i]) == poison, "write into discarded region");
  const int32_t meta[] = {sample, op, id, int(t->type), dims->size, int(bytes)};
  check(meta, sizeof meta, sizeof meta, "metadata");
  check(dims->data, dims->size * sizeof(int), dims->size * sizeof(int), "shape");
#if ATTENTION_QK
  if (path == BoundedScores) {
    // Only the raw BMM scores of certified rows are dead. Every kept
    // score is exact. Independently evaluate all 125 probabilities of
    // each omitted row from the original score trace, before the next op.
    require(!record && bytes == 125000, "score shape");
    const int layer = (op-23)/42;
    int skipped = 0;
    char decisions[1001];
    std::printf("QK sample=%d layer=%d radius=%d rows=", sample, layer+1, layout_radius());
    for (int h = 0; h < 8; ++h) {
      int kept = 0;
      for (int r = 0; r < 125; ++r) {
        const auto* row = layout_raw_score(h, r);
        decisions[125*h+r] = row ? '1' : '0';
        if (row) {
          check(row, 125, 125, "retained score");
          ++kept;
        } else {
          int8_t raw[125], weights[125];
          require(std::fread(raw, 1, 125, trace) == 125, "short score trace");
          lut_row(layer, raw, weights);
          require(!std::memcmp(layout_weights(h, r), weights, 125), "wrong bounded row");
          ++skipped;
        }
      }
      std::printf("%s%d", h ? "," : "", kept);
    }
    decisions[1000] = 0;
    std::printf(" omitted=%d\nQK_ROWS %s\n", skipped, decisions);
    // Count only actual raw bytes. Probabilities are checked again at
    // op 27 against the original Softmax, outside of this score test.
    checked += bytes - 125*skipped;
    total += bytes;
    ++op;
    return kTfLiteOk;
  }
#endif
  const void* source = t->data.raw;
#if ATTENTION_LAYOUT
  static int8_t probabilities[125000];
  if (path == PackedWeights) {
    require(bytes == sizeof probabilities, "packed weights size");
    for (int i = 0; i < 1000; ++i)
      std::memcpy(probabilities + 125*i, layout_weights(i / 125, i % 125), 125);
    source = probabilities;
    shared_heads += layout_shared_heads();
  }
#endif
#if ATTENTION_NORM
  if (path == NormStep) {
    const int step = op < 17 ? op - 6 : (op - 35) % 42;
    source = norm_observe(step < 11 ? step : step - 13);
    require(source != nullptr, "missing normalizer intermediate");
  }
#endif
  if (path == NormStep || path == PackedWeights) {
    internal += bytes;
    keep = bytes;  // compare the fused intermediate, never a dead arena slot
  }
  check(source, bytes, keep, "output");
  ignored += keep == 0;
  partial += keep && keep < bytes;
  checked += keep;
  total += bytes;
  ++op;
  return kTfLiteOk;
}

template<int code> void observe(ProjectOpResolver* r) {
  auto* reg = const_cast<TfLiteRegistration*>(r->FindOp(tflite::BuiltinOperator(code)));
  if (reg) {
    original[code] = reg->invoke;
    reg->invoke = inspect<code>;
  }
  observe<code - 1>(r);
}
template<> void observe<-1>(ProjectOpResolver*) {}

uint32_t next_token(uint32_t* s) {
  *s ^= *s << 13;
  *s ^= *s >> 17;
  *s ^= *s << 5;
  return *s;
}
}  // namespace

int main(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  require(argc == 6, "audit MODEL TRACE record|compare|drift CASES POISON");
  FILE* f = std::fopen(argv[1], "rb");
  require(f && std::fread(g_model, 1, MODEL_SIZE, f) == MODEL_SIZE &&
          std::fgetc(f) == EOF && !std::fclose(f), "model");
  record = !std::strcmp(argv[3], "record");
  drift = !std::strcmp(argv[3], "drift");
  int cases = std::atoi(argv[4]);
  poison = std::atoi(argv[5]);
  require(cases > 0 && cases <= 25 && (!record || !enabled), "config");
  trace = std::fopen(argv[2], record ? "wb" : "rb");
  require(trace, "trace");
  flatbuffers::Verifier verifier(g_model, MODEL_SIZE);
  require(tflite::VerifyModelBuffer(verifier), "invalid model");
  const auto* model = tflite::GetModel(g_model);
  ProjectOpResolver resolver;
  // Change one byte only in RAM while registering. Restore it before the
  // interpreter sees it. An unrecognized model must use ordinary kernels.
  if (drift) g_model[MODEL_SIZE - 1] ^= 1;
  const auto start = Clock::now();
  tflm_register_project_ops(&resolver);
  if (drift) g_model[MODEL_SIZE - 1] ^= 1;
  require(installed() == (enabled && !drift), "model guard");
  observe<tflite::BuiltinOperator_MAX>(&resolver);
  tflite::MicroInterpreter interpreter(model, resolver, arena, sizeof arena);
  require(interpreter.AllocateTensors() == kTfLiteOk, "allocation");
  auto* mask = interpreter.input(0);
  auto* ids = interpreter.input(1);
  auto* output = interpreter.output(0);
  require(mask && ids && output && mask->bytes == 500 && ids->bytes == 500 &&
          output->type == kTfLiteFloat32 && output->bytes == 8, "IO");
  std::printf("SETUP_US %lld\n", (long long)std::chrono::duration_cast<
              std::chrono::microseconds>(Clock::now() - start).count());
  reset_profile_state();
  uint32_t state = 0x41414d4c;
  int exact = 0;
  for (sample = 0; sample < cases; ++sample) {
    op = partial = ignored = 0;
    checked = total = internal = 0;
    shared_heads = 0;
    if (sample < 5) {
      model_io_prepare_input(mask, sample);
      model_io_prepare_input(ids, sample);
    } else {
      for (int j = 0; j < 125; ++j) {
        mask->data.i32[j] = j < lengths[sample - 5];
        ids->data.i32[j] = mask->data.i32[j] ? 1u + next_token(&state) % 30521 : 0;
      }
    }
    check(mask->data.raw, 500, 500, "mask");
    check(ids->data.raw, 500, 500, "ids");
    require(interpreter.Invoke() == kTfLiteOk, "invoke");
    if (sample < 5) {
      model_io_verify_output(output, sample);
      exact += !std::memcmp(output->data.raw, public_golden_output[sample], 8);
    }
    require(op == 358, "coverage");
#if ATTENTION_CFU && ATTENTION_NORM
    std::printf("REUSE sample=%d hits=%u aligned=%u\n", sample,
                norm_cache_hits(), norm_aligned_rows());
#endif
    if (internal)
      std::printf("INTERNAL sample=%d bytes=%zu shared_heads=%d\n",
                  sample, internal, shared_heads);
    std::printf("TRACE_OK sample=%d ops=358 ignored=%d partial=%d live=%zu "
                "total=%zu poison=%d\n", sample, ignored, partial, checked, total, poison);
  }
  print_profile_summary();
  std::printf("ROUNDED_FLOAT_BYTE_MATCH %d/%d (separate diagnostic)\n",
              exact, std::min(cases, 5));
  if (!record && cases == 25) require(std::fgetc(trace) == EOF, "extra trace data");
  require(std::fclose(trace) == 0, "closing trace");
  return 0;
}
