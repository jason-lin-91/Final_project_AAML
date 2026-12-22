#ifndef PLATFORM_SW_APP_VEC_ISA_H_
#define PLATFORM_SW_APP_VEC_ISA_H_

// Driver for the 4-lane int8 vector unit (hw/srcs/npu_vec.v, CFU funct3 = 7).
// On a non-RISC-V host the instructions are replaced by a C model with the same
// behaviour, used to test the kernels and to generate the RTL test vectors.

#include <stdint.h>
#include <string.h>

#include "cfu.h"

#define VEC_FUNCT3 7
#define VEC_EXPECTED_ID 0x56454331u  // "VEC1"

#define VEC_OP_ID 0x00
#define VEC_OP_SET_QMUL 0x01
#define VEC_OP_SET_QOUT 0x02
#define VEC_OP_SET_LUT_A 0x03
#define VEC_OP_SET_LUT_B 0x04
#define VEC_OP_SET_MODE 0x05
#define VEC_OP_SET_MAX 0x06
#define VEC_OP_ACC_CLR 0x07
#define VEC_OP_ACC_GET 0x08
#define VEC_OP_EW4 0x10
#define VEC_OP_MAX4 0x11
#define VEC_OP_SMSUM4 0x12
#define VEC_OP_SMOUT4 0x13
#define VEC_OP_SUM4 0x14
#define VEC_OP_TR_PUT0 0x20
#define VEC_OP_TR_PUT1 0x21
#define VEC_OP_TR_GET 0x22

#define VEC_MODE_ADD 0
#define VEC_MODE_SUB 1
#define VEC_MODE_MUL 2
#define VEC_MODE_SQDIFF 3

typedef uint32_t __attribute__((may_alias)) vec_word_t;

#if defined(__riscv)
// No "memory" clobber: these instructions only touch registers, and volatile
// already keeps them in program order.
#define VEC_CMD(funct7, rs1, rs2)                                          \
  ({                                                                       \
    uint32_t vec_r;                                                        \
    __asm__ volatile(".insn r 0x0B, 7, " CFU_STRINGIFY(funct7)             \
                     ", %0, %1, %2"                                        \
                     : "=r"(vec_r)                                         \
                     : "r"((uint32_t)(rs1)), "r"((uint32_t)(rs2)));        \
    vec_r;                                                                 \
  })
#else
struct VecModel {
  int32_t qmul, qshift, qoff, qmin, qmax, mode, row_max, acc;
  uint32_t lut_a[256], lut_b[256], tr[4];
};
inline VecModel& vec_model() {
  static VecModel m;
  return m;
}
// Same math as npu_requant.v (gemmlowp double rounding).
inline int8_t vec_model_requant(int32_t x, const VecModel& m) {
  const int left = m.qshift > 0 ? (m.qshift & 31) : 0;
  const int right = m.qshift > 0 ? 0 : ((-m.qshift) & 31);
  x = static_cast<int32_t>(static_cast<uint32_t>(x) << left);
  int32_t y;
  if (x == INT32_MIN && m.qmul == INT32_MIN) {
    y = INT32_MAX;
  } else {
    const int64_t ab = static_cast<int64_t>(x) * m.qmul;
    y = static_cast<int32_t>((ab + (1ll << 30)) >> 31);
  }
  const uint32_t mask = (1u << right) - 1u;
  const uint32_t rem = static_cast<uint32_t>(y) & mask;
  const uint32_t thr = (mask >> 1) + (y < 0 ? 1u : 0u);
  int64_t z = static_cast<int64_t>(y >> right) + (rem > thr ? 1 : 0);
  z = static_cast<int32_t>(z);
  z += m.qoff;
  z = z < m.qmin ? m.qmin : (z > m.qmax ? m.qmax : z);
  return static_cast<int8_t>(z);
}
inline uint32_t vec_model_cmd(int funct7, uint32_t rs1, uint32_t rs2) {
  VecModel& m = vec_model();
  uint32_t out = 0;
  switch (funct7) {
    case VEC_OP_ID: return VEC_EXPECTED_ID;
    case VEC_OP_SET_QMUL: m.qmul = rs1; m.qshift = rs2; break;
    case VEC_OP_SET_QOUT:
      m.qoff = rs1;
      m.qmin = static_cast<int16_t>(rs2 & 0xFFFF);
      m.qmax = static_cast<int16_t>(rs2 >> 16);
      break;
    case VEC_OP_SET_LUT_A: m.lut_a[rs1 & 255] = rs2; break;
    case VEC_OP_SET_LUT_B: m.lut_b[rs1 & 255] = rs2; break;
    case VEC_OP_SET_MODE: m.mode = rs1 & 7; break;
    case VEC_OP_SET_MAX: m.row_max = static_cast<int8_t>(rs1); break;
    case VEC_OP_ACC_CLR: m.acc = 0; break;
    case VEC_OP_ACC_GET: return m.acc;
    case VEC_OP_MAX4:
      for (int i = 0; i < 4; ++i) {
        const int32_t x = static_cast<int8_t>(rs1 >> (8 * i));
        if (x > m.row_max) m.row_max = x;
      }
      return m.row_max;
    case VEC_OP_SUM4:
      for (int i = 0; i < 4; ++i)
        m.acc += static_cast<int8_t>(rs1 >> (8 * i));
      return m.acc;
    case VEC_OP_EW4:
    case VEC_OP_SMSUM4:
    case VEC_OP_SMOUT4:
      for (int i = 0; i < 4; ++i) {
        const uint8_t ba = rs1 >> (8 * i), bb = rs2 >> (8 * i);
        const uint8_t d = m.row_max - static_cast<int8_t>(ba);
        const uint8_t ia = funct7 == VEC_OP_EW4 ? (ba ^ 0x80) : d;
        const uint8_t ib = funct7 == VEC_OP_EW4 ? (bb ^ 0x80) : d;
        const uint32_t va = m.lut_a[ia], vb = m.lut_b[ib];
        if (funct7 == VEC_OP_SMSUM4) {
          m.acc = static_cast<uint32_t>(m.acc) + va;
          continue;
        }
        int32_t x;
        if (funct7 == VEC_OP_SMOUT4) {
          x = vb;
        } else {
          const uint32_t s = m.mode == VEC_MODE_ADD ? va + vb : va - vb;
          x = s;
          if (m.mode == VEC_MODE_MUL || m.mode == VEC_MODE_SQDIFF) {
            const uint32_t oa = m.mode == VEC_MODE_SQDIFF ? s : va;
            const uint32_t ob = m.mode == VEC_MODE_SQDIFF ? s : vb;
            const int32_t sa = static_cast<int32_t>(oa << 14) >> 14;  // 18 bit
            const int32_t sb = static_cast<int32_t>(ob << 14) >> 14;
            x = static_cast<int32_t>(
                static_cast<uint32_t>(static_cast<int64_t>(sa) * sb));
          }
        }
        out |= static_cast<uint32_t>(
                   static_cast<uint8_t>(vec_model_requant(x, m)))
               << (8 * i);
      }
      return funct7 == VEC_OP_SMSUM4 ? static_cast<uint32_t>(m.acc) : out;
    case VEC_OP_TR_PUT0: m.tr[0] = rs1; m.tr[1] = rs2; break;
    case VEC_OP_TR_PUT1: m.tr[2] = rs1; m.tr[3] = rs2; break;
    case VEC_OP_TR_GET:
      for (int i = 0; i < 4; ++i)
        out |= ((m.tr[i] >> (8 * (rs1 & 3))) & 0xFF) << (8 * i);
      return out;
    default: break;
  }
  return out;
}
#define VEC_CMD(funct7, rs1, rs2) \
  vec_model_cmd(funct7, (uint32_t)(rs1), (uint32_t)(rs2))
#endif

// False on a bitstream without the unit (it answers 0), so kernels fall back.
static inline bool vec_present(void) {
  static int state = 0;
  if (state == 0) state = VEC_CMD(VEC_OP_ID, 0, 0) == VEC_EXPECTED_ID ? 1 : -1;
  return state > 0;
}

// The requant unit takes shifts in [-31, 30] and a non-negative multiplier.
static inline bool vec_requant_ok(int32_t multiplier, int shift) {
  return multiplier >= 0 && shift >= -31 && shift <= 30;
}

static inline void vec_set_output(int32_t multiplier, int shift, int32_t offset,
                                  int32_t act_min, int32_t act_max) {
  (void)VEC_CMD(VEC_OP_SET_QMUL, multiplier, shift);
  (void)VEC_CMD(VEC_OP_SET_QOUT, offset,
                (((uint32_t)act_max & 0xFFFFu) << 16) |
                    ((uint32_t)act_min & 0xFFFFu));
}

// table[i] is the value for int8 input (i - 128) in elementwise mode.
static inline void vec_load_lut_a(const int32_t* table) {
  for (int i = 0; i < 256; ++i) (void)VEC_CMD(VEC_OP_SET_LUT_A, i, table[i]);
}
static inline void vec_load_lut_b(const int32_t* table) {
  for (int i = 0; i < 256; ++i) (void)VEC_CMD(VEC_OP_SET_LUT_B, i, table[i]);
}

// Reads consecutive 4-byte groups from a pointer of any alignment using only
// aligned word loads.
struct VecStream {
  const vec_word_t* p;
  uint32_t cur;
  unsigned sh;
  explicit VecStream(const int8_t* src) {
    const uintptr_t a = reinterpret_cast<uintptr_t>(src);
    sh = static_cast<unsigned>(a & 3) * 8;
    p = reinterpret_cast<const vec_word_t*>(a & ~static_cast<uintptr_t>(3));
    cur = 0;
    if (sh) cur = *p++;
  }
  inline uint32_t next() {
    const uint32_t n = *p++;
    if (!sh) return n;
    const uint32_t r = (cur >> sh) | (n << (32 - sh));
    cur = n;
    return r;
  }
};

static inline uint32_t vec_splat(int8_t v) {
  return static_cast<uint8_t>(v) * 0x01010101u;
}

// One run of q[i] = EW(a[i * sa], b[i * sb]), sa and sb being 0 or 1. The unit
// must already be configured (LUTs, mode, output stage).
static inline void vec_ew_run(const int8_t* a, int sa, const int8_t* b, int sb,
                              int8_t* q, int n) {
  while (n > 0 && (reinterpret_cast<uintptr_t>(q) & 3)) {
    *q++ = static_cast<int8_t>(VEC_CMD(VEC_OP_EW4, vec_splat(*a), vec_splat(*b)));
    a += sa;
    b += sb;
    --n;
  }
  const int words = n >> 2;
  vec_word_t* qw = reinterpret_cast<vec_word_t*>(q);
  if (words > 0) {
    if (sa && sb) {
      if (!((reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(b)) & 3)) {
        const vec_word_t* aw = reinterpret_cast<const vec_word_t*>(a);
        const vec_word_t* bw = reinterpret_cast<const vec_word_t*>(b);
        for (int i = 0; i < words; ++i) qw[i] = VEC_CMD(VEC_OP_EW4, aw[i], bw[i]);
      } else {
        VecStream as(a), bs(b);
        for (int i = 0; i < words; ++i) {
          const uint32_t x = as.next();
          const uint32_t y = bs.next();
          qw[i] = VEC_CMD(VEC_OP_EW4, x, y);
        }
      }
    } else if (sa) {
      const uint32_t y = vec_splat(*b);
      VecStream as(a);
      for (int i = 0; i < words; ++i) qw[i] = VEC_CMD(VEC_OP_EW4, as.next(), y);
    } else {
      const uint32_t x = vec_splat(*a);
      VecStream bs(b);
      for (int i = 0; i < words; ++i) qw[i] = VEC_CMD(VEC_OP_EW4, x, bs.next());
    }
    a += sa * (words << 2);
    b += sb * (words << 2);
    q += words << 2;
    n &= 3;
  }
  while (n > 0) {
    *q++ = static_cast<int8_t>(VEC_CMD(VEC_OP_EW4, vec_splat(*a), vec_splat(*b)));
    a += sa;
    b += sb;
    --n;
  }
}

// Sum of n int8 values.
static inline int32_t vec_sum(const int8_t* p, int n) {
  int32_t sw = 0;
  while (n > 0 && (reinterpret_cast<uintptr_t>(p) & 3)) {
    sw += *p++;
    --n;
  }
  (void)VEC_CMD(VEC_OP_ACC_CLR, 0, 0);
  const vec_word_t* w = reinterpret_cast<const vec_word_t*>(p);
  for (int i = 0; i < (n >> 2); ++i) (void)VEC_CMD(VEC_OP_SUM4, w[i], 0);
  p += n & ~3;
  for (int i = 0; i < (n & 3); ++i) sw += p[i];
  return sw + static_cast<int32_t>(VEC_CMD(VEC_OP_ACC_GET, 0, 0));
}

// Transposes a rows x cols int8 matrix (row stride = cols, out stride = rows).
static inline void vec_transpose(const int8_t* in, int8_t* out, int rows,
                                 int cols) {
  int r = 0;
  for (; r + 4 <= rows; r += 4) {
    VecStream s0(in + r * cols), s1(in + (r + 1) * cols),
        s2(in + (r + 2) * cols), s3(in + (r + 3) * cols);
    int c = 0;
    for (; c + 4 <= cols; c += 4) {
      const uint32_t w0 = s0.next(), w1 = s1.next();
      (void)VEC_CMD(VEC_OP_TR_PUT0, w0, w1);
      const uint32_t w2 = s2.next(), w3 = s3.next();
      (void)VEC_CMD(VEC_OP_TR_PUT1, w2, w3);
      int8_t* q = out + c * rows + r;
      const uint32_t t0 = VEC_CMD(VEC_OP_TR_GET, 0, 0);
      const uint32_t t1 = VEC_CMD(VEC_OP_TR_GET, 1, 0);
      const uint32_t t2 = VEC_CMD(VEC_OP_TR_GET, 2, 0);
      const uint32_t t3 = VEC_CMD(VEC_OP_TR_GET, 3, 0);
      if (!(reinterpret_cast<uintptr_t>(q) & 3) && !(rows & 3)) {
        *reinterpret_cast<vec_word_t*>(q) = t0;
        *reinterpret_cast<vec_word_t*>(q + rows) = t1;
        *reinterpret_cast<vec_word_t*>(q + 2 * rows) = t2;
        *reinterpret_cast<vec_word_t*>(q + 3 * rows) = t3;
      } else {
        const uint32_t t[4] = {t0, t1, t2, t3};
        for (int k = 0; k < 4; ++k, q += rows) {
          q[0] = static_cast<int8_t>(t[k]);
          q[1] = static_cast<int8_t>(t[k] >> 8);
          q[2] = static_cast<int8_t>(t[k] >> 16);
          q[3] = static_cast<int8_t>(t[k] >> 24);
        }
      }
    }
    for (; c < cols; ++c)
      for (int k = 0; k < 4; ++k) out[c * rows + r + k] = in[(r + k) * cols + c];
  }
  for (; r < rows; ++r)
    for (int c = 0; c < cols; ++c) out[c * rows + r] = in[r * cols + c];
}

#endif  // PLATFORM_SW_APP_VEC_ISA_H_
