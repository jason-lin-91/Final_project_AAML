// Host-side test harness. The graph hook is compiled in a build-directory copy.
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <vector>

#include "model_io.h"
#include "public_testbench.h"
#include "tensorflow/lite/micro/memory_helpers.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "tflm_ops.h"
#ifdef GEMM_SUITE
#include "gemm_driver.h"
#include "gemm_plan.h"
#endif

void reset_profile_state();
void print_profile_summary();

namespace {
using Clock = std::chrono::steady_clock;
alignas(16) uint8_t arena[8000000];
constexpr int kOps = 358;
constexpr int kTokens = 125;
constexpr uint32_t kSeed = 0x41414d4c;
constexpr int kLengths[] = {1, 2, 3, 7, 8, 9, 15, 16, 17, 31,
                            32, 33, 63, 64, 65, 95, 96, 123, 124, 125};
FILE *trace, *profile;
bool record;
int sample, next_op;
#ifdef GEMM_SUITE
bool queried[kOps][8];
int queries;
enum TestPlan { Full, Exact, Poison, Discard };
TestPlan mode;
bool skip_qk, only_cls;
size_t compared, payload;
int ignored, partial, selected;
std::vector<int8_t> original[kOps];
int8_t poison[125*2048];
bool affected(int op) { return op < 328 ? skip_qk : only_cls; }

// Oracle-only positive control. No other variant loads original activations.
// Read a whole sample ahead to allow a fused producer to query its consumer.
bool read_preserved() {
  const long pos = std::ftell(trace);
  if (pos < 0) return false;
  for (int i = 0; i < kOps; ++i) {
    int32_t h[6];
    if (std::fread(h, sizeof(h), 1, trace) != 1 || h[0] != sample ||
        h[1] != i || h[4] < 0 || h[4] > 8 || h[5] <= 0 ||
        std::fseek(trace, h[4]*sizeof(int), SEEK_CUR)) return false;
    if (gemm::live::keep_rows(i) >= 0) {
      if (h[5] != 125*gemm::live::cols(i)*(gemm::live::bmm(i) ? 8 : 1)) return false;
      original[i].resize(h[5]);
      if (std::fread(original[i].data(), 1, h[5], trace) != size_t(h[5])) return false;
    } else if (std::fseek(trace, h[5], SEEK_CUR)) return false;
  }
  return !std::fseek(trace, pos, SEEK_SET);
}
bool full_schedule(int current, int op, int head, gemm::Plan* out) {
  if (current != sample || op < 0 || op >= kOps || head < 0 || head >= 8 ||
      queried[op][head]) std::abort();
  queried[op][head] = true;
  ++queries;
  if (!affected(op) || !gemm::discard_dead_rows(current, op, head, out)) return false;
  ++selected;
  if (mode == Discard) return true;
  out->discard = false;
  out->bytes = 125*gemm::live::cols(op);
  out->preserved = mode == Exact ? original[op].data()+head*out->bytes : poison;
  return true;
}
#endif
Clock::time_point start;

void require(bool ok, const char* reason) {
  if (!ok) {
    std::fprintf(stderr, "HARNESS_ERROR sample=%d op=%d %s\n", sample, next_op, reason);
    std::exit(2);
  }
}

// Header and payload are both compared so dtype, tensor id and shape cannot
// silently change even if the flattened output bytes happen to coincide.
void check(const void* data, size_t size, int op, int tensor, const char* field) {
  if (record) {
    require(std::fwrite(data, 1, size, trace) == size, "writing baseline");
    return;
  }
  static std::vector<uint8_t> reference;
  reference.resize(size);
  require(std::fread(reference.data(), 1, size, trace) == size, "truncated baseline");
  const auto* bytes = static_cast<const uint8_t*>(data);
#ifdef GEMM_SUITE
  if (!std::strcmp(field, "output")) {
    payload += size;
    if (mode >= Poison && affected(op)) {
      const int keep = gemm::live::prefix(op, int(size));
      require(keep >= 0 && size_t(keep) <= size, "invalid live extent");
      ignored += keep == 0;
      partial += keep > 0 && size_t(keep) < size;
      if (mode == Poison && gemm::live::keep_rows(op) >= 0) {
        for (size_t i = keep; i < size; ++i)
          require(bytes[i] == 0x33, "missing poison in skipped output");
      }
      size = keep;
    }
    compared += size;
  }
#endif
  if (!size || std::memcmp(reference.data(), bytes, size) == 0) return;
  size_t first = 0;
  while (first < size && reference[first] == bytes[first]) ++first;
  std::fprintf(stderr,
               "FIRST_DIFF sample=%d op=%d tensor=%d field=%s byte=%zu "
               "reference=0x%02x candidate=0x%02x\n",
               sample, op, tensor, field, first, reference[first], bytes[first]);
  std::exit(3);
}

uint32_t next_token(uint32_t* seed) {
  *seed ^= *seed << 13;
  *seed ^= *seed >> 17;
  *seed ^= *seed << 5;
  return *seed;
}
}  // namespace

void suite_before(int op) {
  require(op == next_op && op < kOps, "unexpected operator order");
  start = Clock::now();
}

void suite_after(int op, const char* name, const TfLiteNode* node, TfLiteContext* ctx) {
  const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
      Clock::now() - start).count();
  require(node->outputs && node->outputs->size == 1, "expected one output");
  const int id = node->outputs->data[0];
  const TfLiteEvalTensor* y = ctx->GetEvalTensor(ctx, id);
  size_t size = 0;
  require(y && y->data.raw && tflite::TfLiteEvalTensorByteLength(y, &size) == kTfLiteOk &&
              size > 0 && size < sizeof(arena), "invalid output");
  const int rank = y->dims ? y->dims->size : 0;
  const int32_t meta[] = {sample, op, id, int(y->type), rank, int(size)};
  check(meta, sizeof(meta), op, id, "header");
  if (rank) check(y->dims->data, rank * sizeof(int), op, id, "shape");
  check(y->data.raw, size, op, id, "output");
  uint32_t fnv = 2166136261u;
  if (record) {
    for (size_t j = 0; j < size; ++j)
      fnv = (fnv ^ static_cast<uint8_t>(y->data.raw[j])) * 16777619u;
    std::fprintf(profile, "%d,%d,%s,%d,%d,%zu,%08x,%lld\n",
                 sample, op, name, id, int(y->type), size, fnv, (long long)ns);
  } else {
    std::fprintf(profile, "%d,%d,%s,%lld\n", sample, op, name, (long long)ns);
  }
  ++next_op;
}

int main(int argc, char** argv) {
  require(argc == 6, "usage: suite MODEL RAW PROFILE CONFIG CASES");
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  record = std::strcmp(argv[4], "reference") == 0;
  const int cases = std::atoi(argv[5]);
  require(cases >= 1 && cases <= 25, "cases out of range");
#ifdef GEMM_SUITE
  const char* suffix = std::strchr(argv[4], '_');
  char base[48] = {};
  if (suffix) {
    if (!std::strcmp(suffix, "_exact")) mode = Exact;
    else if (!std::strcmp(suffix, "_poison")) mode = Poison;
    else if (!std::strcmp(suffix, "_dead") || !std::strcmp(suffix, "_qk") ||
             !std::strcmp(suffix, "_cls")) mode = Discard;
    else if (std::strncmp(argv[4], "fault_", 6) == 0) suffix = nullptr;
    else require(!std::strcmp(suffix, "_planner"), "unknown planner");
  }
  if (suffix) {
    skip_qk = mode != Full && std::strcmp(suffix, "_cls");
    only_cls = mode != Full && std::strcmp(suffix, "_qk");
    if (mode == Poison) std::memset(poison, 0x33, sizeof(poison));
    require(size_t(suffix-argv[4]) < sizeof(base),
            "planner suffix");
    std::memcpy(base, argv[4], suffix-argv[4]);
  }
  require(!record && gemm::configure(suffix ? base : argv[4]), "unknown config");
  if (suffix) gemm::set_planner(full_schedule);
#else
  require(record || std::strcmp(argv[4], "pure") == 0, "missing driver");
#endif
  trace = std::fopen(argv[2], record ? "wb" : "rb");
  profile = std::fopen(argv[3], "w");
  require(trace && profile, "cannot open trace/profile");
  std::fputs(record ? "sample,op,kind,tensor,type,bytes,fnv1a32,host_ns\n"
                    : "sample,op,kind,host_ns\n", profile);
  std::ifstream file(argv[1], std::ios::binary);
  const std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(file)), {});
  flatbuffers::Verifier verifier(bytes.data(), bytes.size());
  require(!bytes.empty() && tflite::VerifyModelBuffer(verifier), "invalid model");
  auto model = tflite::GetModel(bytes.data());
  require(model->version() == TFLITE_SCHEMA_VERSION && model->subgraphs()->size() == 1,
          "wrong graph");
  auto g = model->subgraphs()->Get(0);
  require(g->operators()->size() == kOps && g->inputs()->size() == 2 &&
              g->inputs()->Get(0) == 0 && g->inputs()->Get(1) == 1, "unexpected layout");
  auto gather = g->operators()->Get(5);
  require(gather->inputs()->Get(1) == 1, "expected token input 1");
  const int vocab = g->tensors()->Get(gather->inputs()->Get(0))->shape()->Get(0);
  require(vocab > 102, "invalid vocabulary");
  ProjectOpResolver resolver;
  tflm_register_project_ops(&resolver);
  tflite::MicroInterpreter interpreter(model, resolver, arena, sizeof(arena));
  require(interpreter.AllocateTensors() == kTfLiteOk, "allocation failed");
  TfLiteTensor* mask = interpreter.input(0);
  TfLiteTensor* ids = interpreter.input(1);
  auto output = interpreter.output(0);
  require(mask && ids && output && mask->type == kTfLiteInt32 && ids->type == kTfLiteInt32 &&
              mask->bytes == kTokens * sizeof(int32_t) && ids->bytes == mask->bytes &&
              output->type == kTfLiteFloat32 && output->bytes == sizeof(public_golden_output[0]) &&
              model_io_sample_count() == 5, "unexpected model IO");
  reset_profile_state();
  model_io_print_profile();
  uint32_t state = kSeed;
  std::printf("config=%s cases=%d xorshift32_seed=0x%08x vocab=%d\n",
              argv[4], cases, kSeed, vocab);
  for (sample = 0; sample < cases; ++sample) {
    next_op = 0;
    if (sample < 5) {
      model_io_prepare_input(mask, sample);
      model_io_prepare_input(ids, sample);
      require(std::memcmp(mask->data.raw, public_attention_mask[sample], mask->bytes) == 0 &&
              std::memcmp(ids->data.raw, public_input_ids[sample], ids->bytes) == 0,
              "public input mapping");
    } else {
      const int length = kLengths[sample - 5];
      for (int j = 0; j < kTokens; ++j) {
        mask->data.i32[j] = j < length;
        ids->data.i32[j] = j < length ? 1u + next_token(&state) % (vocab - 1) : 0;
      }
      std::printf("synthetic=%d valid_tokens=%d\n", sample - 5, length);
    }
    check(mask->data.raw, mask->bytes, -1, 0, "input");
    check(ids->data.raw, ids->bytes, -1, 1, "input");
#ifdef GEMM_SUITE
    if (mode == Exact) require(read_preserved(), "oracle control");
    queries = selected = ignored = partial = 0;
    compared = payload = 0;
    std::memset(queried, 0, sizeof(queried));
    if (!gemm::enabled()) gemm::begin_sample(sample);
#endif
    require(interpreter.Invoke() == kTfLiteOk && next_op == kOps, "invoke failed");
#ifdef GEMM_SUITE
    if (suffix) require(queries == 50+16*8, "planner coverage");
    require(gemm::end_sample(), "driver validation failed");
    if (mode != Full) {
      const bool masked = mode >= Poison;
      require(selected == skip_qk*60+only_cls*3 && ignored == masked*skip_qk*42 &&
              partial == masked*only_cls*25, "plan scope");
      std::printf("LIVE sample=%d decisions=%d ignored=%d partial=%d compared=%zu total=%zu\n",
                  sample, selected, ignored, partial, compared, payload);
    }
#endif
    if (sample < 5) model_io_verify_output(output, sample);
    std::printf("TRACE_OK sample=%d ops=%d\n", sample, next_op);
    require(std::fflush(profile) == 0, "profile write error");
  }
  print_profile_summary();
  require(std::fclose(trace) == 0 && std::fclose(profile) == 0, "output close failed");
  return 0;
}
