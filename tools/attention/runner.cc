// Host startup only. Use the official runner, project resolver, graph and checker.
#include <cstdint>
#include <cstdio>
#include "menu.h"
#include "model_data.h"
#include "tflm_runner.h"

alignas(16) uint8_t g_model[MODEL_SIZE];
int g_model_len = MODEL_SIZE;
void menu_run(const Menu*) {}

int main(int argc, char** argv) {
  if (argc != 2) return 1;
  std::setvbuf(stdout, nullptr, _IOLBF, 0);
  FILE* f = std::fopen(argv[1], "rb");
  if (!f || std::fread(g_model, 1, MODEL_SIZE, f) != MODEL_SIZE ||
      std::fgetc(f) != EOF || std::fclose(f)) return 1;
  for (int i = 0; i < 2; ++i) {
    std::printf("ROUND %d\n", i + 1);
    tflm_run_inference();
  }
}
