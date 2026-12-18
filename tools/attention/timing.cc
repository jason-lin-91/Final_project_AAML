// Time only Invoke(). No trace, instrumentation, sanitizer or path markers.
#include <chrono>
#include <cstdio>
#include "menu.h"
#include "model_data.h"
#include "model_io.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tflm_ops.h"

alignas(16) uint8_t g_model[MODEL_SIZE], arena[TENSOR_ARENA_SIZE];
int g_model_len = MODEL_SIZE;
void menu_run(const Menu*) {}
void reset_profile_state();
void print_profile_summary();

using Clock = std::chrono::steady_clock;
static long long elapsed(Clock::time_point start) {
  return std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - start).count();
}

int main(int argc, char** argv) {
  if (argc != 2) return 1;
  FILE* f = std::fopen(argv[1], "rb");
  if (!f || std::fread(g_model, 1, MODEL_SIZE, f) != MODEL_SIZE ||
      std::fgetc(f) != EOF || std::fclose(f)) return 1;
  reset_profile_state();
  const auto start = Clock::now();
  ProjectOpResolver resolver;
  tflm_register_project_ops(&resolver);
  tflite::MicroInterpreter interpreter(tflite::GetModel(g_model), resolver, arena, sizeof arena);
  if (interpreter.AllocateTensors() != kTfLiteOk) return 2;
  std::printf("SETUP_US %lld\n", elapsed(start));
  for (int i = 0; i < 5; ++i) {
    model_io_prepare_input(interpreter.input(0), i);
    model_io_prepare_input(interpreter.input(1), i);
    const auto before = Clock::now();
    auto status = interpreter.Invoke();
    const auto us = elapsed(before);
    if (status != kTfLiteOk) return 3;
    std::printf("HOST_INVOKE_US %d %lld\n", i, us);
    model_io_verify_output(interpreter.output(0), i);
  }
  print_profile_summary();
  return 0;
}
