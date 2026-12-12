#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <vector>

#include "model_io.h"
#include "public_testbench.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "tflm_ops.h"

void reset_profile_state();
void print_profile_summary();

namespace {
alignas(16) uint8_t arena[8000000];

uint32_t FloatBits(float value) {
  uint32_t bits;
  static_assert(sizeof(bits) == sizeof(value), "Expected 32-bit float");
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "Usage: %s MODEL.tflite\n", argv[0]);
    return 2;
  }
  std::ifstream model_file(argv[1], std::ios::binary);
  const std::vector<char> model_bytes((std::istreambuf_iterator<char>(model_file)),
                                      std::istreambuf_iterator<char>());
  flatbuffers::Verifier verifier(
      reinterpret_cast<const uint8_t*>(model_bytes.data()), model_bytes.size());
  if (model_bytes.empty() || !tflite::VerifyModelBuffer(verifier)) {
    std::fprintf(stderr, "Cannot read or verify model: %s\n", argv[1]);
    return 2;
  }
  const tflite::Model* model = tflite::GetModel(model_bytes.data());
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    std::fprintf(stderr, "Unsupported model schema: %d\n", model->version());
    return 2;
  }

  ProjectOpResolver resolver;
  tflm_register_project_ops(&resolver);
  tflite::MicroInterpreter interpreter(model, resolver, arena, sizeof(arena));
  if (interpreter.AllocateTensors() != kTfLiteOk) {
    std::fprintf(stderr, "AllocateTensors failed\n");
    return 2;
  }
  TfLiteTensor* input0 = interpreter.input(0);
  TfLiteTensor* input1 = interpreter.input(1);
  const TfLiteTensor* output = interpreter.output(0);
  if (!input0 || !input1 || !output || output->type != kTfLiteFloat32 ||
      output->bytes != sizeof(public_golden_output[0]) ||
      model_io_sample_count() != sizeof(public_golden_output) /
                                     sizeof(public_golden_output[0])) {
    std::fprintf(stderr, "Unexpected input, output or public fixture layout\n");
    return 2;
  }

  reset_profile_state();
  model_io_print_profile();
  size_t exact_cases = 0;
  for (size_t sample = 0; sample < model_io_sample_count(); ++sample) {
    model_io_prepare_input(input0, sample);
    model_io_prepare_input(input1, sample);
    if (interpreter.Invoke() != kTfLiteOk) {
      std::fprintf(stderr, "Invoke failed for public_test_%zu\n", sample);
      return 2;
    }
    model_io_verify_output(output, sample);
    const auto& golden = public_golden_output[sample];
    const bool exact = std::memcmp(output->data.raw, golden, sizeof(golden)) == 0;
    exact_cases += exact;
    for (size_t i = 0; i < sizeof(golden) / sizeof(golden[0]); ++i) {
      float actual;
      std::memcpy(&actual, output->data.raw + i * sizeof(actual), sizeof(actual));
      std::printf("public_test_%zu output[%zu] actual=%.9g (0x%08x) "
                  "golden=%.9g (0x%08x) abs_error=%.9g exact=%s\n",
                  sample, i, static_cast<double>(actual), FloatBits(actual),
                  static_cast<double>(golden[i]), FloatBits(golden[i]),
                  std::fabs(static_cast<double>(actual) - golden[i]),
                  FloatBits(actual) == FloatBits(golden[i]) ? "PASS" : "FAIL");
    }
    std::printf("Public fixture byte check %zu: %s\n", sample,
                exact ? "PASS" : "FAIL");
  }
  print_profile_summary();
  std::printf("Public fixture byte check: %zu/%zu cases pass\n", exact_cases,
              model_io_sample_count());
  return exact_cases == model_io_sample_count() ? 0 : 1;
}
