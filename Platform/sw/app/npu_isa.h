#ifndef PLATFORM_SW_APP_NPU_ISA_H_
#define PLATFORM_SW_APP_NPU_ISA_H_

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include "cfu.h"

// NPU v1 GEMM ISA (docs/INTERFACE.md v0.2, funct3 = 6)
#define NPU_GEMM_FUNCT3       6

#define NPU_OP_RESET          0x00
#define NPU_OP_SET_DIM        0x01
#define NPU_OP_SET_A          0x02
#define NPU_OP_SET_B          0x03
#define NPU_OP_SET_C          0x04
#define NPU_OP_SET_BIAS       0x05
#define NPU_OP_SET_OFFSET     0x06
#define NPU_OP_SET_QMUL       0x07
#define NPU_OP_SET_QOUT       0x08
#define NPU_OP_SET_CTRL       0x09
#define NPU_OP_START          0x10
#define NPU_OP_STATUS         0x11
#define NPU_OP_WAIT           0x12
#define NPU_OP_CAP            0x1E
#define NPU_OP_ID             0x1F

#define NPU_CTRL_CMO_A        (1u << 0)
#define NPU_CTRL_CMO_B        (1u << 1)
#define NPU_CTRL_CMO_C        (1u << 2)

// Bit 4 is latched on START. Bit 3 stays reserved for B layout.
#define NPU_CTRL_OVERLAP      (1u << 4)

#define NPU_CTRL_FC           (NPU_CTRL_CMO_A | NPU_CTRL_CMO_C)
#define NPU_CTRL_BMM          (NPU_CTRL_CMO_A | NPU_CTRL_CMO_B | NPU_CTRL_CMO_C)

#define NPU_EXPECTED_ID       0x4E505531u  // "NPU1"

static inline uint32_t npu_id(void)     { return cfu_raw_op_hw(NPU_GEMM_FUNCT3, NPU_OP_ID, 0, 0); }
static inline uint32_t npu_cap(void)    { return cfu_raw_op_hw(NPU_GEMM_FUNCT3, NPU_OP_CAP, 0, 0); }
static inline uint32_t npu_status(void) { return cfu_raw_op_hw(NPU_GEMM_FUNCT3, NPU_OP_STATUS, 0, 0); }
static inline uint32_t npu_reset(void)  { return cfu_raw_op_hw(NPU_GEMM_FUNCT3, NPU_OP_RESET, 0, 0); }

static inline uint32_t npu_gemm_chunk(
    const int8_t* A, uint32_t lda,
    const int8_t* B, uint32_t ldb,
    int8_t* C,       uint32_t ldc,
    const int32_t* bias,
    uint32_t M, uint32_t N, uint32_t K,
    int32_t offA, int32_t offB,
    int32_t mul, int32_t shift,
    int32_t out_off, int32_t act_min, int32_t act_max,
    uint32_t ctrl) {
  cfu_raw_op_hw(NPU_GEMM_FUNCT3, NPU_OP_SET_DIM, (N << 16) | (M & 0xFFFFu), K);
  cfu_raw_op_hw(NPU_GEMM_FUNCT3, NPU_OP_SET_A, (uint32_t)(uintptr_t)A, lda);
  cfu_raw_op_hw(NPU_GEMM_FUNCT3, NPU_OP_SET_B, (uint32_t)(uintptr_t)B, ldb);
  cfu_raw_op_hw(NPU_GEMM_FUNCT3, NPU_OP_SET_C, (uint32_t)(uintptr_t)C, ldc);
  cfu_raw_op_hw(NPU_GEMM_FUNCT3, NPU_OP_SET_BIAS, (uint32_t)(uintptr_t)bias, 0);
  cfu_raw_op_hw(NPU_GEMM_FUNCT3, NPU_OP_SET_OFFSET, (uint32_t)offA, (uint32_t)offB);
  cfu_raw_op_hw(NPU_GEMM_FUNCT3, NPU_OP_SET_QMUL, (uint32_t)mul, (uint32_t)shift);
  cfu_raw_op_hw(NPU_GEMM_FUNCT3, NPU_OP_SET_QOUT, (uint32_t)out_off,
                (((uint32_t)act_max & 0xFFFFu) << 16) | ((uint32_t)act_min & 0xFFFFu));
#if ATTENTION_OVERLAP
  ctrl |= NPU_CTRL_OVERLAP;
#endif
  cfu_raw_op_hw(NPU_GEMM_FUNCT3, NPU_OP_SET_CTRL, ctrl, 0);
  cfu_raw_op_hw(NPU_GEMM_FUNCT3, NPU_OP_START, 0, 0);
  return cfu_raw_op_hw(NPU_GEMM_FUNCT3, NPU_OP_WAIT, 0, 0);
}

typedef struct {
  uint32_t cycles;
  int ok;
} NpuGemmResult;

// WAIT returns cycles, not success. Check STATUS before the next START
// can clear a chunk's errors. A failed result leaves C unfit for use.
static inline NpuGemmResult npu_gemm_checked(
    const int8_t* A, uint32_t lda,
    const int8_t* B, uint32_t ldb,
    int8_t* C,       uint32_t ldc,
    const int32_t* bias,
    uint32_t M, uint32_t N, uint32_t K,
    int32_t offA, int32_t offB,
    int32_t mul, int32_t shift,
    int32_t out_off, int32_t act_min, int32_t act_max,
    uint32_t ctrl) {
  NpuGemmResult result = {0, 0};
  if (!M || !N || N > 4096u || !K || K > 2048u) return result;
  const uint32_t cap = npu_cap();
  const uint32_t k_words = (K + 3u) >> 2;
  uint32_t max_mb = (cap >> 5) / k_words;
  if (!max_mb) return result;  // cannot fit even one block of 8 rows
  if (max_mb > 16u) max_mb = 16u;
  const uint32_t m_chunk = max_mb << 3;

  for (uint32_t m0 = 0; m0 < M; m0 += m_chunk) {
    uint32_t mc = (M - m0 < m_chunk) ? (M - m0) : m_chunk;
    result.cycles += npu_gemm_chunk(
        A + m0 * lda, lda, B, ldb, C + m0 * ldc, ldc, bias,
        mc, N, K, offA, offB, mul, shift, out_off, act_min, act_max, ctrl);
    const uint32_t status = npu_status();
    // WAIT must retire all writes. A still-busy DMA would race a CPU
    // retry, and the void reference kernels cannot report that safely.
    if (status & 1u) {
      puts("NPU ERROR: BUSY after WAIT, unsafe to reuse output");
      abort();
    }
    if (status & 0x700u) return result;  // idle, alignment/dimension/AXI error
  }
  result.ok = 1;
  return result;
}

// Preserve the cycle-count interface for the standalone NPU self-test.
static inline uint32_t npu_gemm(
    const int8_t* A, uint32_t lda,
    const int8_t* B, uint32_t ldb,
    int8_t* C,       uint32_t ldc,
    const int32_t* bias,
    uint32_t M, uint32_t N, uint32_t K,
    int32_t offA, int32_t offB,
    int32_t mul, int32_t shift,
    int32_t out_off, int32_t act_min, int32_t act_max,
    uint32_t ctrl) {
  return npu_gemm_checked(A, lda, B, ldb, C, ldc, bias,
                          M, N, K, offA, offB, mul, shift,
                          out_off, act_min, act_max, ctrl).cycles;
}

#endif  // PLATFORM_SW_APP_NPU_ISA_H_
