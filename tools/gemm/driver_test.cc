// Synthetic plans only. No model, golden, or real sample output is read here.
#include "gemm_driver.h"
#include "gemm_mock.h"
#include <cassert>
#include <cstdio>
#include <cstring>
#include <initializer_list>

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

// Poison unsampled bytes so every input row has the same fingerprint.
// A full byte check must still distinguish first, last and repeated rows.
void collision_cases() {
  constexpr int m = 125, k = 512;
  static int8_t input[m*k], weights[k*k], dense[m*k], y[m*k];
  static int32_t biases[k];
  for (int i = 0; i < k*k; ++i) weights[i] = i%19-9;
  for (int i = 0; i < k; ++i) biases[i] = i*3-100;
  for (int distinct : {1, 7, 125}) {
    for (int r = 0; r < m; ++r) {
      input[r*k+3] = r%distinct-64;
      input[r*k+k-1] = 63-r%distinct;
    }
    for (int mode = 0; mode < 5; ++mode) {
      gemm::Config cfg = {};
      cfg.level = 3;
      cfg.tile = 64;
      cfg.unique = mode == 1 || mode >= 3;
      cfg.constant = mode >= 2;
      cfg.fold = mode == 4;
      assert(gemm::configure(cfg));
      gemm::begin_sample(0);
      for (int t = 0; t < 3; ++t) {
        gemm::prepare_fc(1, 2, b, bias, 3, 5, q);
        gemm::fc(1, 2, a, b, output, 2, 3, 5);
      }
      gemm::begin_op(34);
      gemm::prepare_fc(10, 11, weights, biases, k, k, {-6,0,-3,1073741824,-6,-128,127});
      memset(y, 0x6a, sizeof(y));
      gemm::fc(10, 11, input, weights, y, m, k, k);
      if (!mode) memcpy(dense, y, sizeof(y));
      else assert(!memcmp(y, dense, sizeof(y)));
      const int u = cfg.unique ? distinct : m;
      const int kept = cfg.constant && u > 1 ? (distinct == 1 ? 1 : 2) : k;
      assert(gm::stats().macs == uint64_t(90+u*k*kept));
    }
  }
  std::puts("PASS FC all constant, collision, nonconsecutive duplicate, all unique, folded and raw bias");
}

void per_head() {
  constexpr int m = 125, n = 64;
  static int8_t a2[2*m*m], rhs[2*m*n], dense[2*m*n], y[2*m*n];
  for (int h = 0; h < 2; ++h) {
    for (int i = 0; i < m*n; ++i) rhs[h*m*n+i] = i%13-6+h;
    for (int r = 0; r < m; ++r) a2[(h*m+r)*m+1] = r%11;
  }
  for (int mode = 0; mode < 2; ++mode) {
    gemm::Config cfg = {};
    cfg.level = 3;
    cfg.tile = 32;
    cfg.unique = mode;
    assert(gemm::configure(cfg));
    gemm::begin_sample(1);
    gemm::begin_op(31);
    gemm::bmm(a2, rhs, y, 2, m, n, m, true, {-2,1,0,1073741824,-2,-128,127});
    if (!mode) memcpy(dense,y,sizeof(y));
    else assert(!memcmp(dense,y,sizeof(y)));
    assert(memcmp(y, y+m*n, m*n) && gm::stats().macs == uint64_t(2*(mode?11:m)*m*n));
  }
  std::puts("PASS BMM equal input rows use separate RHS and separate maps for each head");
}
// The first 30 tiny FCs place the synthetic expansion in the late-layer
// range. Cover signed ties and pivots clipped on both ends as well as
// columns whose full int8 range only permits pivot zero.
void center_cases() {
  constexpr int m = 125, n = 2048, k = 512;
  static int8_t x[m*k], w[n*k], dense[m*n], y[m*n];
  static int32_t z[n];
  for (int i = 0; i < n*k; ++i) w[i] = (i*5+i/k)%19-9;
  for (int t = 0; t < n; ++t) z[t] = t*5-5200;
  for (int r = 0; r < m; ++r) {
    for (int h = 0; h < k; h += 4) {
      x[r*k+h] = r ? -100 : 120;
      x[r*k+h+1] = r ? 100 : -120;
      x[r*k+h+2] = r ? 127 : -128;
      x[r*k+h+3] = r < 62 ? -7 : r < 124 ? 7 : 10;
    }
  }
  for (int mode : {0, 1, 2}) {
    gemm::Config cfg = {};
    cfg.level = 3;
    cfg.tile = 64;
    cfg.fold = mode == 2;
    cfg.skip_zero = cfg.center = mode > 0;
    assert(gemm::configure(cfg));
    for (int i = 0; i < 30; ++i) gemm::prepare_fc(1, 2, b, bias, 3, 5, q);
    gemm::prepare_fc(3, 4, w, z, n, k, {-37, 0, -4, 1649841118, -10, -128, 127});
    gemm::begin_sample(0);
    for (int i = 0; i < 30; ++i) gemm::fc(1, 2, a, b, output, 2, 3, 5);
    gemm::fc(3, 4, x, w, y, m, n, k);
    if (!mode) memcpy(dense, y, sizeof(y));
    else assert(!memcmp(y, dense, sizeof(y)));
    assert(gm::stats().skipped_macs == (mode ? uint64_t(62)*(k/4)*n : 0));
  }
  std::puts("PASS FFN1 signed mode ties, both clipping directions, full int8 range, folded and raw bias");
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
  collision_cases();
  per_head();
  center_cases();
}
