#pragma once

#include <stdint.h>
#include <cstring>
#if defined(__riscv)
#include "cfu.h"
#else
#include <cassert>
#include "tensorflow/lite/kernels/internal/common.h"
#endif

namespace attention {
namespace packed {
// The command immediates are template-specialized so the RISC-V assembler
// always receives an integer literal. The host uses the same register stream.
#if !defined(__riscv)
struct Model {
  int32_t a[4][256], b[4][256], mul[4];
  uint32_t param[4];
  unsigned mode, slot;
  uint32_t command(unsigned op, uint32_t x, uint32_t y) {
    switch (op) {
      case 0: return 0x4e340001u;
      case 1: assert(x<4); mode=x; mul[x]=int32_t(y); slot=0; return 0;
      case 2: param[mode]=x; return 0;
      case 3:
        assert(slot<256);
        a[mode][slot]=int32_t(x);
        b[mode][slot++]=int32_t(y);
        return 0;
      default: break;
    }
    assert(op>=8 && op<=11);
    const unsigned m=op-8;
    const uint32_t p=param[m];
    uint32_t result=0;
    for (int k=0; k<32; k+=8) {
      const int l=int8_t(x>>k), r=int8_t(y>>k);
      const int32_t v=m==1 ? (l-int8_t(p>>16))*(r-int8_t(p>>24))
                           : a[m][l+128]+b[m][r+128];
      const int z=tflite::MultiplyByQuantizedMultiplier(v,mul[m],int8_t(p))+int8_t(p>>8);
      result |= uint32_t(uint8_t(z>127 ? 127 : z < -128 ? -128 : z)) << k;
    }
    return result;
  }
};
static Model model;
#endif

#if ATTENTION_VECTOR_TEST
void trace(unsigned op, uint32_t a, uint32_t b, uint32_t result);
#endif
template<unsigned op>
inline uint32_t issue(uint32_t a, uint32_t b) {
#if defined(__riscv)
  uint32_t result;
  __asm__ volatile(".insn r 0x0B, 5, %3, %0, %1, %2"
                   : "=r"(result) : "r"(a), "r"(b), "i"(op) : "memory");
#else
  const uint32_t result=model.command(op,a,b);
#if ATTENTION_VECTOR_TEST
  trace(op,a,b,result);
#endif
#endif
  return result;
}

inline uint32_t bytes(int a,int b,int c,int d) {
  return uint32_t(uint8_t(a)) | (uint32_t(uint8_t(b)) << 8) |
         (uint32_t(uint8_t(c)) << 16) | (uint32_t(uint8_t(d)) << 24);
}

inline uint32_t load(const int8_t* p) {
  uint32_t x;
  __builtin_memcpy(&x,p,sizeof x);
  return x;
}

inline void store(int8_t* p, uint32_t x) {
  __builtin_memcpy(p,&x,sizeof x);
}
}  // namespace packed
}  // namespace attention
