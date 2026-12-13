#ifndef PLATFORM_SW_APP_GEMM_WIRE_H_
#define PLATFORM_SW_APP_GEMM_WIRE_H_

#include <stddef.h>
#include <stdint.h>

// Literal immediates also work with the stringifying .insn macro in cfu.h.
// Proposed software protocol only. No RTL encoding is assumed.
#define GM_WIRE_FUNCT3 7
#define GM_WIRE_FUNCT7 0

namespace gm {
constexpr uint32_t kFunct3 = GM_WIRE_FUNCT3, kFunct7 = GM_WIRE_FUNCT7;
constexpr uint32_t kWireVersion = 1;
constexpr uint32_t kDot = 1, kTile = 2, kQuant = 3, kLoad = 4, kLoadWeights = 5;
constexpr uint32_t kTransposedB = 1, kResident = 2, kZeroClamp = 4;
constexpr uint32_t kSkipZero = 8, kLanes = 16;

// Little-endian 32-bit words. No native pointers, bitfields, or bool.
// The first 13 words describe a tile returning int32 D. All modes send
// the full descriptor, zeroing unused fields. See tools/gemm/WIRE.md.
struct Wire {
  uint32_t version, mode, a_addr, b_addr, dst_addr;
  uint32_t m, n, k, stride_a_bytes, stride_b_bytes, stride_dst_bytes;
  int32_t za, zb;
  uint32_t bias_addr, has_bias;
  int32_t multiplier, shift, zy, lo, hi;
  uint32_t flags, slot, load_bytes, reserved;
};

static_assert(sizeof(Wire) == 96 && alignof(Wire) == 4, "GEMM wire layout");
#define GM_WIRE_OFFSET(field, word) \
  static_assert(offsetof(Wire, field) == 4 * (word), "wire offset " #field)
GM_WIRE_OFFSET(version, 0);
GM_WIRE_OFFSET(mode, 1);
GM_WIRE_OFFSET(a_addr, 2);
GM_WIRE_OFFSET(b_addr, 3);
GM_WIRE_OFFSET(dst_addr, 4);
GM_WIRE_OFFSET(m, 5);
GM_WIRE_OFFSET(n, 6);
GM_WIRE_OFFSET(k, 7);
GM_WIRE_OFFSET(stride_a_bytes, 8);
GM_WIRE_OFFSET(stride_b_bytes, 9);
GM_WIRE_OFFSET(stride_dst_bytes, 10);
GM_WIRE_OFFSET(za, 11);
GM_WIRE_OFFSET(zb, 12);
GM_WIRE_OFFSET(bias_addr, 13);
GM_WIRE_OFFSET(has_bias, 14);
GM_WIRE_OFFSET(multiplier, 15);
GM_WIRE_OFFSET(shift, 16);
GM_WIRE_OFFSET(zy, 17);
GM_WIRE_OFFSET(lo, 18);
GM_WIRE_OFFSET(hi, 19);
GM_WIRE_OFFSET(flags, 20);
GM_WIRE_OFFSET(slot, 21);
GM_WIRE_OFFSET(load_bytes, 22);
GM_WIRE_OFFSET(reserved, 23);
#undef GM_WIRE_OFFSET
}  // namespace gm
#endif
