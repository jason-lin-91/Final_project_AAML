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
#if ATTENTION_NORM_STATS
  int8_t captured[512], squares[16][256];
  unsigned row_pos, table_slot, table_pos;
  int32_t row_sum;
  bool loaded[16];
#endif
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
#if ATTENTION_NORM_STATS
      case 4:
#if ATTENTION_MOCK_LEGACY_NORM
        return 0xffffffffu;  // response to an unknown op on the previous RTL
#else
        return 0x53513601u;
#endif
      case 5:
        table_slot=x&15;
        table_pos=0;
        loaded[table_slot]=false;
        return 0;
      case 6: {
        assert(table_pos<256);
        const uint32_t words[]={x,y};
        for (const uint32_t word : words)
          for (int k=0; k<32; k+=8)
            squares[table_slot][table_pos++]=int8_t(word>>k);
        loaded[table_slot]=(table_pos==256);
        return 0;
      }
      case 7:
        row_pos=0;
        row_sum=0;
        return 0;
      case 13:
        assert(row_pos==512);
        return uint32_t(row_sum);
      case 14: {
        assert(row_pos==512 && loaded[x&15]);
        int32_t sum=0;
        for (int8_t byte : captured) sum+=squares[x&15][int(byte)+128];
        return uint32_t(sum);
      }
#endif
      default: break;
    }
#if ATTENTION_NORM_STATS
    assert(op>=8 && op<=12);
    const unsigned m=op==12 ? 0 : op-8;
#else
    assert(op>=8 && op<=11);
    const unsigned m=op-8;
#endif
    const uint32_t p=param[m];
    uint32_t result=0;
    for (int k=0; k<32; k+=8) {
      const int l=int8_t(x>>k), r=int8_t(y>>k);
      const int32_t v=m==1 ? (l-int8_t(p>>16))*(r-int8_t(p>>24))
                           : a[m][l+128]+b[m][r+128];
      const int z=tflite::MultiplyByQuantizedMultiplier(v,mul[m],int8_t(p))+int8_t(p>>8);
      const int8_t q=int8_t(z>127 ? 127 : z < -128 ? -128 : z);
      result |= uint32_t(uint8_t(q)) << k;
#if ATTENTION_NORM_STATS
      if (op==12) {
        assert(row_pos<512);
        captured[row_pos++]=q;
        row_sum+=q;
      }
#endif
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
