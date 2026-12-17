#include "npu_v1_test.h"

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "npu_isa.h"
#include "perf.h"

namespace {

static int32_t ref_srdhm(int32_t a, int32_t b) {
  if (a == (-2147483647 - 1) && b == (-2147483647 - 1)) return 2147483647;
  int64_t ab = (int64_t)a * (int64_t)b;
  int64_t nudge = (ab >= 0) ? (1LL << 30) : (1LL - (1LL << 30));
  return (int32_t)((ab + nudge) / (1LL << 31));
}

static int32_t ref_rdbpot(int32_t x, int exponent) {
  int32_t mask = (int32_t)((1ULL << exponent) - 1ULL);
  int32_t remainder = x & mask;
  int32_t threshold = (mask >> 1) + (x < 0 ? 1 : 0);
  return (x >> exponent) + (remainder > threshold ? 1 : 0);
}

static int8_t ref_requant(int32_t acc, int32_t mul, int32_t shift,
                          int32_t out_off, int32_t amin, int32_t amax) {
  int left = shift > 0 ? shift : 0;
  int right = shift > 0 ? 0 : -shift;
  int32_t x = (int32_t)((uint32_t)acc << left);
  int32_t y = ref_srdhm(x, mul);
  int32_t z = ref_rdbpot(y, right);
  int64_t zo = (int64_t)z + (int64_t)out_off;
  if (zo < amin) zo = amin;
  if (zo > amax) zo = amax;
  return (int8_t)zo;
}

static void cpu_gemm_ref(const int8_t* A, int lda, const int8_t* B, int ldb,
                         int8_t* C, int ldc, const int32_t* bias,
                         int M, int N, int K,
                         int32_t offA, int32_t offB,
                         int32_t mul, int32_t shift,
                         int32_t out_off, int32_t amin, int32_t amax) {
  for (int m = 0; m < M; m++) {
    for (int n = 0; n < N; n++) {
      int32_t acc = 0;
      const int8_t* ar = A + m * lda;
      const int8_t* br = B + n * ldb;
      for (int k = 0; k < K; k++) {
        acc += ((int32_t)ar[k] + offA) * ((int32_t)br[k] + offB);
      }
      if (bias) acc += bias[n];
      C[m * ldc + n] = ref_requant(acc, mul, shift, out_off, amin, amax);
    }
  }
}

// Static buffers (no malloc/new), 32-byte aligned
static int8_t  bufA[64 * 2048]  __attribute__((aligned(32)));
static int8_t  bufB[64 * 2048]  __attribute__((aligned(32)));
static int32_t bufBias[256]     __attribute__((aligned(32)));
static int8_t  bufC_npu[128 * 128] __attribute__((aligned(32)));
static int8_t  bufC_cpu[128 * 128] __attribute__((aligned(32)));

static uint32_t rng = 0xCAFEBABEu;
static uint32_t next_rng(void) {
  rng ^= rng << 13;
  rng ^= rng >> 17;
  rng ^= rng << 5;
  return rng;
}

static bool test_case(const char* name, int M, int N, int K,
                      int lda, int ldb, int ldc, bool has_bias,
                      int32_t offA, int32_t offB,
                      int32_t mul, int32_t shift,
                      int32_t out_off, int32_t amin, int32_t amax) {
  // Fill A, B, Bias on CPU (intentionally leaves lines dirty in D-Cache!)
  for (int m = 0; m < M; m++)
    for (int k = 0; k < lda; k++)
      bufA[m * lda + k] = (k < K) ? (int8_t)(next_rng() & 0xFF) : (int8_t)0xA5;

  for (int n = 0; n < N; n++)
    for (int k = 0; k < ldb; k++)
      bufB[n * ldb + k] = (k < K) ? (int8_t)(next_rng() & 0xFF) : (int8_t)0x5A;

  if (has_bias) {
    for (int n = 0; n < N; n++)
      bufBias[n] = (int32_t)(next_rng() % 20001u) - 10000;
  }

  // Dirty C with sentinel 0x55 (tests HW CMO invalidate/flush + WSTRB guard!)
  memset(bufC_npu, 0x55, (size_t)M * (size_t)ldc);
  memset(bufC_cpu, 0x55, (size_t)M * (size_t)ldc);

  uint64_t t0 = perf_get_mcycle64();
  cpu_gemm_ref(bufA, lda, bufB, ldb, bufC_cpu, ldc, has_bias ? bufBias : nullptr,
               M, N, K, offA, offB, mul, shift, out_off, amin, amax);
  uint64_t cpu_cyc = perf_get_mcycle64() - t0;

  uint64_t t1 = perf_get_mcycle64();
  uint32_t npu_hw_cyc = npu_gemm(bufA, lda, bufB, ldb, bufC_npu, ldc,
                                 has_bias ? bufBias : nullptr,
                                 M, N, K, offA, offB, mul, shift,
                                 out_off, amin, amax, NPU_CTRL_BMM);
  uint64_t npu_total_cyc = perf_get_mcycle64() - t1;

  int errs = 0, guard_errs = 0;
  for (int m = 0; m < M; m++) {
    for (int n = 0; n < ldc; n++) {
      int idx = m * ldc + n;
      if (n < N) {
        if (bufC_npu[idx] != bufC_cpu[idx]) {
          if (errs < 5)
            printf("  MISMATCH (%d,%d): cpu=%d npu=%d\n", m, n,
                   (int)bufC_cpu[idx], (int)bufC_npu[idx]);
          errs++;
        }
      } else {
        if ((uint8_t)bufC_npu[idx] != 0x55u) {
          guard_errs++;
        }
      }
    }
  }

  uint32_t st = npu_status();
  bool ok = (errs == 0 && guard_errs == 0 && ((st >> 8) == 0));
  printf("[%s] %-22s M=%3d K=%4d N=%3d | CPU=%llu NPU_tot=%llu (hw=%lu) st=0x%lx\n",
         ok ? "PASS" : "FAIL", name, M, K, N,
         (unsigned long long)cpu_cyc, (unsigned long long)npu_total_cyc,
         (unsigned long)npu_hw_cyc, (unsigned long)st);
  return ok;
}

}  // namespace

void run_npu_v1_test(void) {
  printf("\n==== NPU v1 Bare-Metal GEMM Self-Test ====\n");
  uint32_t id  = npu_id();
  uint32_t cap = npu_cap();
  printf("NPU ID  = 0x%08lx (expected 0x%08lx)\n",
         (unsigned long)id, (unsigned long)NPU_EXPECTED_ID);
  printf("NPU CAP = %lu bytes\n", (unsigned long)cap);
  if (id != NPU_EXPECTED_ID) {
    printf("ERROR: NPU ID mismatch! Check bitstream.\n");
    return;
  }

  int pass = 0, total = 0;

  // 1. interface_examples.json FC (M=2, N=3, K=5, lda=8, ldb=8, ldc=4)
  {
    total++;
    static const int8_t exA[10] = {-3, 4, -8, 5, 1, 2, 0, 7, -1, -5};
    static const int8_t exB[15] = {1, 2, 3, 4, 5, -6, 1, 3, -3, 2, 8, -2, 0, 4, -7};
    static const int32_t exBias[3] = {3, -7, 12};
    static const int8_t exY[6] = {12, -10, -1, 9, -6, 12};
    memset(bufA, 0xAA, 32); memset(bufB, 0xBB, 32); memset(bufC_npu, 0x55, 32);
    for (int i = 0; i < 5; i++) {
      bufA[0*8+i] = exA[0*5+i]; bufA[1*8+i] = exA[1*5+i];
      bufB[0*8+i] = exB[0*5+i]; bufB[1*8+i] = exB[1*5+i]; bufB[2*8+i] = exB[2*5+i];
    }
    for (int i = 0; i < 3; i++) bufBias[i] = exBias[i];
    uint32_t cyc = npu_gemm(bufA, 8, bufB, 8, bufC_npu, 4, bufBias,
                            2, 3, 5, 3, 0, 1073741824, -1, -2, -10, 12, NPU_CTRL_BMM);
    bool ok = (bufC_npu[0]==exY[0] && bufC_npu[1]==exY[1] && bufC_npu[2]==exY[2] &&
               bufC_npu[4]==exY[3] && bufC_npu[5]==exY[4] && bufC_npu[6]==exY[5] &&
               (uint8_t)bufC_npu[3]==0x55u && (uint8_t)bufC_npu[7]==0x55u);
    printf("[%s] interface_examples FC  (hw=%lu)\n", ok ? "PASS" : "FAIL", (unsigned long)cyc);
    if (ok) pass++;
  }

  // 2. interface_examples.json BMM
  {
    total++;
    static const int8_t exY[6] = {4, -10, -10, -1, -10, 3};
    memset(bufC_npu, 0x55, 32);
    uint32_t cyc = npu_gemm(bufA, 8, bufB, 8, bufC_npu, 4, nullptr,
                            2, 3, 5, 3, -2, 1073741824, -1, -2, -10, 12, NPU_CTRL_BMM);
    bool ok = (bufC_npu[0]==exY[0] && bufC_npu[1]==exY[1] && bufC_npu[2]==exY[2] &&
               bufC_npu[4]==exY[3] && bufC_npu[5]==exY[4] && bufC_npu[6]==exY[5] &&
               (uint8_t)bufC_npu[3]==0x55u && (uint8_t)bufC_npu[7]==0x55u);
    printf("[%s] interface_examples BMM (hw=%lu)\n", ok ? "PASS" : "FAIL", (unsigned long)cyc);
    if (ok) pass++;
  }

  // 3..6. CPU vs NPU byte-by-byte tests
  total++; if (test_case("Small 16x64x16",   16, 16,   64,   64,   64,  16, true,   17, -11, 1500000000, -8,  -3, -128, 127)) pass++;
  total++; if (test_case("BMM 125x125x64",  125, 64,  125,  128,  128,  64, false, 128, -19, 1234567890, -9,  12, -128, 127)) pass++;
  total++; if (test_case("FC 125x512x64",   125, 64,  512,  512,  512,  64, true,  -41,   0, 1610612736, -11, -5, -128, 127)) pass++;
  total++; if (test_case("FFN2 64x2048x16",  64, 16, 2048, 2048, 2048,  16, true,  128,   0, 1342177280, -12,  7, -128, 127)) pass++;

  printf("==== Result: Pass %d / %d ====\n", pass, total);
}
