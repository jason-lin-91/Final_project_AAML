// [Non-GEMM opt] Replaces newlib's memcpy, which falls back to a byte loop when
// source and destination are misaligned relative to each other. That is the
// common case when the BatchMatMul driver pads 125-byte rows to 128, so copy
// words there too and merge them with shifts. Only aligned words that hold at
// least one requested byte are read.

#include <stddef.h>
#include <stdint.h>

#ifndef FAST_MEMCPY_NAME
#define FAST_MEMCPY_NAME memcpy
#endif

typedef uint32_t __attribute__((may_alias)) copy_word_t;

extern "C" __attribute__((optimize("no-tree-loop-distribute-patterns"))) void*
FAST_MEMCPY_NAME(void* dst, const void* src, size_t n) {
  unsigned char* d = static_cast<unsigned char*>(dst);
  const unsigned char* s = static_cast<const unsigned char*>(src);

  while (n > 0 && (reinterpret_cast<uintptr_t>(d) & 3)) {
    *d++ = *s++;
    --n;
  }
  copy_word_t* dw = reinterpret_cast<copy_word_t*>(d);
  size_t words = n >> 2;
  const unsigned off = static_cast<unsigned>(reinterpret_cast<uintptr_t>(s) & 3);
  if (words > 0) {
    const copy_word_t* sw = reinterpret_cast<const copy_word_t*>(s - off);
    if (off == 0) {
      while (words >= 8) {
        const uint32_t a = sw[0], b = sw[1], c = sw[2], e = sw[3];
        const uint32_t f = sw[4], g = sw[5], h = sw[6], i = sw[7];
        dw[0] = a; dw[1] = b; dw[2] = c; dw[3] = e;
        dw[4] = f; dw[5] = g; dw[6] = h; dw[7] = i;
        sw += 8; dw += 8; words -= 8;
      }
      while (words > 0) { *dw++ = *sw++; --words; }
    } else {
      const unsigned rs = off * 8, ls = 32 - rs;
      uint32_t cur = *sw++;
      while (words >= 4) {
        const uint32_t a = sw[0], b = sw[1], c = sw[2], e = sw[3];
        dw[0] = (cur >> rs) | (a << ls);
        dw[1] = (a >> rs) | (b << ls);
        dw[2] = (b >> rs) | (c << ls);
        dw[3] = (c >> rs) | (e << ls);
        cur = e;
        sw += 4; dw += 4; words -= 4;
      }
      while (words > 0) {
        const uint32_t a = *sw++;
        *dw++ = (cur >> rs) | (a << ls);
        cur = a;
        --words;
      }
    }
  }
  const size_t done = n & ~static_cast<size_t>(3);
  d += done;
  s += done;
  for (size_t k = 0; k < (n & 3); ++k) d[k] = s[k];
  return dst;
}
