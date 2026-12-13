// Synthetic plans only. No model, golden, or real sample output is read here.
#include "gemm_driver.h"
#include "gemm_mock.h"
#include <cassert>
#include <cstdio>
#include <cstring>

namespace {
const int8_t a[] = {-3, 4, -8, 5, 1, 2, 0, 7, -1, -5};
const int8_t b[] = {1,2,3,4,5, -6,1,3,-3,2, 8,-2,0,4,-7};
const int32_t bias[] = {3,-7,12};
const int8_t expected[] = {12,-10,-1,9,-6,12};
const gemm::Quant q = {-3,0,-2,1073741824,-1,-10,12};
int8_t output[7], saved[6];
gemm::Plan plan;
bool provide(int sample, int op, int head, gemm::Plan* out) {
  assert(sample == 9 && op == 17 && head == 0);
  *out = plan;
  return true;
}
void run(int macs) {
  gemm::begin_sample(9);
  gemm::begin_op(17);
  memset(output, 99, sizeof(output));
  gemm::fc(1, 2, a, b, output, 2, 3, 5);
  assert(!memcmp(output, expected, sizeof(expected)) && output[6] == 99);
  assert(gm::stats().macs == unsigned(macs) && !gm::error());
}

void plans(int level) {
  gemm::Config cfg = {};
  cfg.level = level;
  cfg.tile = 2;
  cfg.plan = true;
  cfg.fold = true;
  assert(gemm::configure(cfg));
  gemm::prepare_fc(1, 2, b, bias, 3, 5, q);
  run(30);
  memcpy(saved, output, 6);
  gemm::set_planner(provide);
  plan = {9, 17, 0, 0, 0, saved, 6};
  run(0);
  assert(gm::stats().commands == 0);
  plan.count = 1;
  saved[0] = 99;  // Recomputed row must override poison.
  run(15);
  saved[0] = expected[0];
  plan.first = 1;
  run(15);
  plan.count = 2;
  run(30);
  plan.first = 0;
  plan.count = 1;
  plan.sample = 8;
  run(30);
  plan.sample = 9;
  plan.head = 1;
  run(30);
  plan.head = 0;
  plan.bytes = 5;
  run(30);
  plan.bytes = 6;
  plan.preserved = output+1;
  run(30);
  plan.preserved = nullptr;
  run(30);
  std::printf("PASS L%d planner full, skip, row 0, row 1, invalid fallback\n", level);
}
}  // namespace

int main() {
  const auto initial = gemm::build_config();
  assert(gemm::configure(initial) && !gemm::enabled());
  gemm::Config invalid = {};
  invalid.level = 3;
  invalid.tile = gm::kMaxM+1;
  assert(!gemm::configure(invalid));
  for (int i = 1; i <= 3; ++i) plans(i);
}
