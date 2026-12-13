#include "gemm_mock.h"

#if defined(GEMM_MOCK) && GEMM_MOCK
#if defined(__riscv) && !defined(CFU_SOFTWARE_DEFINED)
#error "GEMM_MOCK on RISC-V requires USE_SOFTWARE_CFU=1"
#endif

#include <string.h>
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD) && !defined(GM_SCALAR_ONLY)
#include <arm_neon.h>
#define GM_SIMD 1
#else
#define GM_SIMD 0
#endif

#include "cfu.h"
#include "tensorflow/lite/kernels/internal/common.h"

namespace gm {
namespace {
static_assert(kMaxK > 0 && kMaxK <= INT32_MAX / (256 * 256), "int32 dot bound");
static_assert(kChunk > 0 && kChunk <= kMaxK, "invalid GEMM chunk");
struct Range {
  uintptr_t lo, hi;
  bool covers(Range r) const { return lo <= r.lo && hi >= r.hi; }
  bool overlaps(Range r) const { return lo < r.hi && r.lo < hi; }
};

struct Slot {
  int8_t* data;
  uint8_t* valid;
  size_t size;
  Range bounds() const {
    uintptr_t base = reinterpret_cast<uintptr_t>(data);
    return {base, base + size};
  }
};
alignas(32) int8_t inputs[kQkvBytes], hidden[kFfnBytes];
uint8_t inputs_valid[kQkvBytes], hidden_valid[kFfnBytes];
Slot slots[] = {{inputs, inputs_valid, kQkvBytes}, {hidden, hidden_valid, kFfnBytes}};
const char* fault;
Stats counts;
Range ready[kMaxRanges], dirty[kMaxRanges];
int ready_count, dirty_count;

bool fail(const char* reason) {
  if (!fault) fault = reason;
  return false;
}

bool span(const void* ptr, size_t bytes, Range* out) {
  const uintptr_t start = reinterpret_cast<uintptr_t>(ptr);
  if (!ptr || !bytes || bytes > UINTPTR_MAX - start) return fail("invalid byte range");
  *out = {start, start + bytes};
  return true;
}

bool external(Range r) {
  for (const auto& s : slots) {
    if (s.bounds().overlaps(r)) return fail("scratch requires load/tap");
  }
  return true;
}

bool in_ranges(const Range* ranges, int len, Range r) {
  for (int i = 0; i < len; ++i) if (ranges[i].covers(r)) return true;
  return false;
}

bool merge(Range* ranges, int* len, Range r) {
  for (int i = 0; i < *len;) {
    const Range other = ranges[i];
    if (other.hi < r.lo || r.hi < other.lo) { ++i; continue; }
    if (other.covers(r)) return true;
    if (r.lo > other.lo) r.lo = other.lo;
    if (r.hi < other.hi) r.hi = other.hi;
    ranges[i] = ranges[--*len];
    i = 0;  // expanded r may also touch a previously visited range
  }
  if (*len >= kMaxRanges) return fail("synchronization range capacity");
  ranges[(*len)++] = r;
  return true;
}

// Every data read goes through read_payload, every device store through
// write_payload. The descriptor and return registers are control, not payload.
// Synchronization is conservative: the whole strided footprint must be
// published/acquired. Payload bytes count only live elements, never gaps.
struct View {
  Range range;
  size_t rows, width, stride;
  Slot* slot;
};

bool view(const void* ptr, size_t rows, size_t width, size_t stride, View* v) {
  if (!rows || !width || stride < width ||
      (rows - 1) > (SIZE_MAX - width) / stride) return fail("shape/stride");
  if (!span(ptr, (rows - 1) * stride + width, &v->range)) return false;
  v->rows = rows;
  v->width = width;
  v->stride = stride;
  v->slot = nullptr;
  for (auto& s : slots) {
    if (s.bounds().overlaps(v->range)) {
      if (!s.bounds().covers(v->range)) return fail("scratch bounds");
      v->slot = &s;
      break;
    }
  }
  return true;
}

bool read_payload(const View& v, void* dst, uint64_t* bucket, bool tap_only = false,
                  const int8_t** borrow = nullptr) {
  const size_t bytes = v.rows * v.width;
  if (v.slot) {
    const size_t start = v.range.lo - v.slot->bounds().lo;
    // A borrowed span is valid only during this synchronous command.
    if (borrow) {
      if (tap_only || v.width != v.stride ||
          memchr(v.slot->valid + start, 0, bytes)) return fail("invalid resident read");
      counts.scratch_read_bytes += bytes;
      *borrow = v.slot->data + start;
      return true;
    }
    for (size_t i = 0; i < v.rows; ++i) {
      if (memchr(v.slot->valid + start + i * v.stride, 0, v.width))
        return fail("scratch data missing");
    }
    if (tap_only) counts.tap_bytes += bytes;
    else counts.scratch_read_bytes += bytes;
  } else {
    if (borrow) return fail("resident read expects scratch");
    if (tap_only) return fail("tap expects scratch");
    if (!in_ranges(ready, ready_count, v.range)) return fail("missing publish");
    counts.read_bytes += bytes;
    *bucket += bytes;
  }
  const auto* src = reinterpret_cast<const uint8_t*>(v.range.lo);
  auto* out = static_cast<uint8_t*>(dst);
  if (v.width == v.stride || v.rows == 1) memcpy(out, src, bytes);
  else for (size_t i = 0; i < v.rows; ++i)
    memcpy(out + i * v.width, src + i * v.stride, v.width);
  return true;
}

bool write_payload(const View& v, const void* src) {
  if (v.slot) {
    const size_t start = v.range.lo - v.slot->bounds().lo;
    for (size_t i = 0; i < v.rows; ++i)
      memset(v.slot->valid + start + i * v.stride, 1, v.width);
    counts.scratch_write_bytes += v.rows * v.width;
  } else {
    if (!merge(dirty, &dirty_count, v.range)) return false;
    counts.write_bytes += v.rows * v.width;
  }
  auto* out = reinterpret_cast<uint8_t*>(v.range.lo);
  if (v.width == v.stride || v.rows == 1) memcpy(out, src, v.rows * v.width);
  else for (size_t i = 0; i < v.rows; ++i)
    memcpy(out + i * v.stride, static_cast<const uint8_t*>(src) + i * v.width, v.width);
  return true;
}

// ARM host acceleration implements the same exact signed scalar dot. Its
// wall-clock cost must never be taken as an FPGA performance measurement.
inline int32_t dot(const int8_t* a, const int8_t* b, int k) {
  int h = 0, d = 0;
#if GM_SIMD
  int32x4_t partial = vdupq_n_s32(0);
  for (; h + 16 <= k; h += 16)
    partial = vdotq_s32(partial, vld1q_s8(a+h), vld1q_s8(b+h));
  d = vaddvq_s32(partial);
#endif
  for (; h < k; ++h) d += a[h] * b[h];
  return d;
}

inline int32_t row_sum(const int8_t* x, int k) {
  int h = 0, sum = 0;
#if GM_SIMD
  int32x4_t partial = vdupq_n_s32(0);
  for (; h + 16 <= k; h += 16)
    partial = vdotq_s32(partial, vld1q_s8(x+h), vdupq_n_s8(1));
  sum = vaddvq_s32(partial);
#endif
  for (; h < k; ++h) sum += x[h];
  return sum;
}

bool is_i8(int x) { return x >= INT8_MIN && x <= INT8_MAX; }

bool check_quantization(const Job& j) {
  if (j.multiplier < 0 || j.shift < -31 || j.shift > 30 ||
      !is_i8(j.zy) || !is_i8(j.lo) || !is_i8(j.hi) || j.lo > j.hi)
    return fail("quantization parameters");
  return true;
}

// With double rounding, a nonnegative input v rounds to zero iff
// floor((v*M + 2^30)/2^31) < 2^(-shift-1). Negative results are clamped
// to zY when the activation minimum coincides with zY.
int32_t zero_limit(const Job& j) {
#if !TFLITE_SINGLE_ROUNDING
  if (j.zero_clamp && j.lo == j.zy && j.shift < 0 && j.multiplier > 0) {
    const int64_t limit = ((int64_t(1) << (30-j.shift)) - (1LL<<30)-1)/j.multiplier;
    return limit > INT32_MAX ? INT32_MAX : int32_t(limit);
  }
#endif
  return -1;
}

bool quantize(int32_t d, int32_t bias, const Job& j, int8_t* y, int32_t limit = -1) {
  // With a validated shift, two int32 inputs scaled by at most 2^30
  // fit in int64. Check before TFLM adds the left shift in int32.
  const int64_t v = int64_t(d) + bias;
  const int64_t scaled = v * (int64_t(1) << (j.shift > 0 ? j.shift : 0));
  if (scaled > INT32_MAX || scaled < INT32_MIN) return fail("requant overflow");
  if (limit >= 0 && v <= limit) {
    ++counts.clamped;
    *y = static_cast<int8_t>(j.lo);
    return true;
  }
  int64_t q = tflite::MultiplyByQuantizedMultiplier(int32_t(v), j.multiplier, j.shift);
  q += j.zy;
  *y = static_cast<int8_t>(q < j.lo ? j.lo : (q > j.hi ? j.hi : q));
  return true;
}

// Reuse initialized portions only. Local SRAM for one output tile and two
// operand panels. The optional transpose staging buffer is modeled separately.
constexpr int kPanelA = kMaxM*kChunk > kMaxK ? kMaxM*kChunk : kMaxK;
constexpr int kPanelB = kMaxN*kChunk > kMaxK ? kMaxN*kChunk : kMaxK;
alignas(32) int8_t panel_a[kPanelA], panel_b[kPanelB];
alignas(32) int8_t transpose[kMaxN*kChunk], result[kMaxM*kMaxN];
alignas(32) int32_t acc[kMaxM*kMaxN];

#if GM_SIMD
bool panel_enabled;

constexpr int kPanelDepth = 64;

// Expand a short K tail inside local mock SRAM only. The zero padding is
// for raw products. Offset corrections still use the actual K length.
void pad_panel(int8_t* data, int rows, int depth) {
  for (int i = rows-1; i >= 0; --i) {
    int8_t* row = data+i*kPanelDepth;
    memmove(row, data+i*depth, depth);
    memset(row+depth, 0, kPanelDepth-depth);
  }
}

#if !TFLITE_SINGLE_ROUNDING
// AArch64 SQRDMULH matches the first integer rounding operation. For
// right shifts, SRSHL rounds midpoint ties towards +infinity, so subtract
// one from negative numerators to reproduce TFLM's ties away from zero.
bool quantize_rows(const Job& j, const int32_t* bias) {
  const int32_t limit = zero_limit(j);
  const int32x4_t shift = vdupq_n_s32(j.shift);
  const int32x4_t low = vdupq_n_s32(j.lo), high = vdupq_n_s32(j.hi);
  int32x4_t overflow = vdupq_n_s32(0);
  for (int r = 0; r < j.m; ++r) {
    int c = 0;
    for (; c + 4 <= j.n; c += 4) {
      const int at = r*j.n+c;
      int32x4_t v = vld1q_s32(acc+at);
      if (j.bias) {
        const int32x4_t z = vld1q_s32(bias+c);
        // A sum opposite in sign to both operands signals int32 overflow.
        // No result becomes externally visible if any lane overflows.
        const auto sum = vreinterpretq_s32_u32(vaddq_u32(
            vreinterpretq_u32_s32(v), vreinterpretq_u32_s32(z)));
        overflow = vorrq_s32(overflow, vandq_s32(
            veorq_s32(v, sum), veorq_s32(z, sum)));
        v = sum;
      }
      if (limit >= 0 && vmaxvq_s32(v) <= limit) {
        // Overflow is still checked before any result becomes visible.
        memset(result+at, static_cast<unsigned char>(j.lo), 4);
        counts.clamped += 4;
        continue;
      }
      v = vqrdmulhq_n_s32(v, j.multiplier);
      if (j.shift < 0)
        v = vrshlq_s32(vqaddq_s32(v, vshrq_n_s32(v, 31)), shift);
      v = vqaddq_s32(v, vdupq_n_s32(j.zy));
      v = vminq_s32(high, vmaxq_s32(low, v));
      const int16x4_t h = vmovn_s32(v);
      const int8x8_t bytes = vmovn_s16(vcombine_s16(h, h));
      const int32_t word = vget_lane_s32(vreinterpret_s32_s8(bytes), 0);
      memcpy(result+at, &word, sizeof(word));
    }
    for (; c < j.n; ++c) {
      const int at = r*j.n+c;
      if (!quantize(acc[at], j.bias ? bias[c] : 0, j, result+at, limit)) return false;
    }
  }
  return vminvq_s32(overflow) >= 0 || fail("requant overflow");
}
#endif

// Reuse each 16-byte input vector across four independent SDOTs, then
// combine the four partial sums per output using pairwise reductions.
template <int D>
void accumulate4(int m, int n, int za, int zb, const int32_t* correction,
                 const int8_t* ap = panel_a, const int8_t* bp = panel_b,
                 int32_t* out = acc) {
  const int rows = m & ~3, cols = n & ~3;
  for (int r = 0; r < rows; r += 4) {
    const int8_t* a = ap+r*D;
    int z[4] = {};
    if (zb) {
      for (int i = 0; i < 4; ++i) z[i] = zb*row_sum(a+i*D, D);
    }
    for (int c = 0; c < cols; c += 4) {
      const int8_t* b = bp+c*D;
      int32x4_t dots[4][4] = {};
      for (int h = 0; h < D; h += 16) {
        int8x16_t w[4];
        for (int t = 0; t < 4; ++t) w[t] = vld1q_s8(b+t*D+h);
        for (int i = 0; i < 4; ++i) {
          const int8x16_t x = vld1q_s8(a+i*D+h);
          for (int t = 0; t < 4; ++t)
            dots[i][t] = vdotq_s32(dots[i][t], x, w[t]);
        }
      }
      for (int i = 0; i < 4; ++i) {
        int32_t* dst = out+(r+i)*n+c;
        auto* p = dots[i];
        auto sums = vpaddq_s32(vpaddq_s32(p[0], p[1]),
                               vpaddq_s32(p[2], p[3]));
        if (za) sums = vaddq_s32(sums, vld1q_s32(correction+c));
        if (zb) sums = vsubq_s32(sums, vdupq_n_s32(z[i]));
        vst1q_s32(dst, vaddq_s32(vld1q_s32(dst), sums));
      }
    }
  }
}

// A lane of four input bytes feeds four adjacent output columns. Pack only
// eight B rows at a time. This 4 KiB temporary is local to the ARM host.
void lanes8(int rows, int n, const int8_t* a, const int8_t* b) {
  alignas(32) int32_t packed[8*512/4];
  for (int c = 0; c < n; c += 8) {
    for (int j = 0; j < 2; ++j) {
      const auto* base = b+(c+4*j)*512;
      for (int k = 0; k < 512; k += 16) {
        int32x4x4_t v;
        for (int t = 0; t < 4; ++t)
          v.val[t] = vreinterpretq_s32_s8(vld1q_s8(base+t*512+k));
        vst4q_s32(packed+j*512+k, v);
      }
    }
    for (int r = 0; r < rows; r += 8) {
      int32x4_t sums[8][2] = {};
      for (int k = 0; k < 512; k += 16) {
        int8x16_t x[8];
        for (int i = 0; i < 8; ++i) x[i] = vld1q_s8(a+(r+i)*512+k);
        for (int t = 0; t < 4; ++t) {
          for (int j = 0; j < 2; ++j) {
            auto w = vreinterpretq_s8_s32(vld1q_s32(packed+j*512+k+4*t));
            for (int i = 0; i < 8; ++i) {
              auto& z = sums[i][j];
              switch (t) {
                case 0: z = vdotq_laneq_s32(z, w, x[i], 0); break;
                case 1: z = vdotq_laneq_s32(z, w, x[i], 1); break;
                case 2: z = vdotq_laneq_s32(z, w, x[i], 2); break;
                case 3: z = vdotq_laneq_s32(z, w, x[i], 3); break;
              }
            }
          }
        }
      }
      for (int i = 0; i < 8; ++i)
        for (int j = 0; j < 2; ++j)
          vst1q_s32(acc+(r+i)*n+c+4*j, sums[i][j]);
    }
  }
}
#endif

// FFN1 hot path. The complete active submatrices must both be valid
// contiguous spans in separate slots. The 4x4 path needs no panel copies.
bool whole_depth(const Job& j, const View& va, const View& vb) {
  const int8_t *a = nullptr, *b = nullptr;
  if (!read_payload(va, nullptr, &counts.a_bytes, false, &a) ||
      !read_payload(vb, nullptr, &counts.b_bytes, false, &b)) return false;
  int rows = 0, cols = 0;
#if GM_SIMD
  if (panel_enabled) {
    if (j.lanes && j.m >= 8 && !(j.n % 8)) {
      const int block = j.m & ~7;
      lanes8(block, j.n, a, b);
      ++counts.lane_jobs;
      // A 61-row tile still has four complete rows after its 8x8 blocks.
      if (j.m-block >= 4)
        accumulate4<512>(4, j.n, 0, 0, nullptr, a+block*512, b, acc+block*j.n);
    } else {
      accumulate4<512>(j.m, j.n, 0, 0, nullptr, a, b);
    }
    rows = j.m & ~3;
    cols = j.n & ~3;
  }
#endif
  for (int r = cols == j.n ? rows : 0; r < j.m; ++r)
    for (int c = r < rows ? cols : 0; c < j.n; ++c)
      acc[r*j.n+c] = dot(a+r*j.k, b+c*j.k, j.k);
  ++counts.resident_jobs;
  counts.k_chunks += (j.k+kChunk-1)/kChunk;
  counts.macs += uint64_t(j.m)*j.n*j.k;
  return true;
}

// Model an optional zero-skipping backend using the existing dense command.
// The complete A/B panel was already read and billed. A nonzero A[r,h]
// contributes a contiguous vector of N products. No extra wire format.
void outer_products(int m, int n, int depth) {
  for (int c = 0; c < n; ++c)
    for (int h = 0; h < depth; ++h)
      transpose[h*n+c] = panel_b[c*depth+h];
  int active = 0;
  for (int r = 0; r < m; ++r) {
    auto* dst = acc+r*n;
    for (int h = 0; h < depth; ++h) {
      const int x = panel_a[r*depth+h];
      if (!x) continue;
      ++active;
      const auto* weights = transpose+h*n;
      for (int col = 0; col < n; ++col) dst[col] += x*weights[col];
    }
  }
  counts.skipped_macs += uint64_t(m*depth-active)*n;
  counts.macs += uint64_t(active)*n;
}

// Calculate the accessible span in bytes, including row gaps. Derive it
// independently on both sides of the boundary before touching any payload.
bool matrix_bytes(const Job& j, Bindings* b) {
  if (j.m < 1 || j.m > kMaxM || j.n < 1 || j.n > kMaxN ||
      j.k < 1 || j.k > kMaxK || (j.level == 1 && (j.m != 1 || j.n != 1)))
    return fail("matrix dimensions");
  if (j.sa < j.k || j.sb < (j.transposed_b ? j.n : j.k) ||
      (j.level != 1 && j.sy < j.n)) return fail("stride");
  if (!is_i8(j.za) || !is_i8(j.zb)) return fail("input zero point");
  if (j.level == 3 && !check_quantization(j)) return false;
  const uint64_t a = uint64_t(j.m-1)*j.sa + j.k;
  const uint64_t rhs = j.transposed_b ? uint64_t(j.k-1)*j.sb+j.n
                                      : uint64_t(j.n-1)*j.sb+j.k;
  const uint64_t dst = j.level == 1 ? 4 :
      (uint64_t(j.m-1)*j.sy+j.n)*(j.level == 2 ? 4 : 1);
  if (a > UINT32_MAX || rhs > UINT32_MAX || dst > UINT32_MAX ||
      (j.level == 2 && uint32_t(j.sy) > UINT32_MAX/4)) return fail("wire span");
  b->a_bytes = size_t(a);
  b->b_bytes = size_t(rhs);
  b->dst_bytes = size_t(dst);
  b->bias_bytes = j.level == 3 && j.bias ? j.n*sizeof(int32_t) : 0;
  return true;
}

bool execute(const Job& j, int32_t* rd) {
  const int m = j.m, n = j.n, k = j.k;
  const size_t ew = j.level == 3 ? 1 : sizeof(int32_t);
  View a, b, y;
  if (!view(j.a, m, k, j.sa, &a) ||
      !view(j.b, j.transposed_b ? k : n, j.transposed_b ? n : k, j.sb, &b) ||
      (j.level > 1 && (size_t(j.sy) > SIZE_MAX / ew ||
       !view(j.y, m, n * ew, j.sy * ew, &y)))) return fail("matrix range");
  if (j.level == 1) {
    // A dot always fits in the two operand panels. Coalesce consecutive
    // K chunks in software, preserving the logical transfer count.
    if (!read_payload(a, panel_a, &counts.a_bytes) ||
        !read_payload(b, panel_b, &counts.b_bytes)) return false;
    int32_t d = dot(panel_a, panel_b, k);
    if (j.za) d += j.za * (k * j.zb - row_sum(panel_b, k));
    if (j.zb) d -= j.zb * row_sum(panel_a, k);
    *rd = d;
    ++counts.dot_commands;
    counts.k_chunks += (k + kChunk - 1) / kChunk;
    counts.macs += k;
    return true;
  }
  if (a.range.overlaps(y.range) || b.range.overlaps(y.range))
    return fail("in-place operand");
  int32_t bias[kMaxN];
  if (j.level == 3 && j.bias) {
    View v;
    if (!view(j.bias, 1, n * sizeof(int32_t), n * sizeof(int32_t), &v) ||
        !read_payload(v, bias, &counts.bias_bytes)) return false;
  }
  memset(acc, 0, m * n * sizeof(int32_t));
  const bool sparse = j.skip_zero && !j.za && !j.zb;
  const bool direct = j.resident && !sparse && k == 512 && !j.za && !j.zb &&
                      !j.transposed_b && j.sa == k && j.sb == k &&
                      a.slot && b.slot && a.slot != b.slot;
  if (direct && !whole_depth(j, a, b)) return false;
  for (int pos = 0; !direct && pos < k; pos += kChunk) {
    const int depth = k - pos < kChunk ? k - pos : kChunk;
    View va, vb;
    if (!view(j.a + pos, m, depth, j.sa, &va) ||
        !read_payload(va, panel_a, &counts.a_bytes)) return false;
    if (j.transposed_b) {
      if (!view(j.b + size_t(pos)*j.sb, depth, n, j.sb, &vb) ||
          !read_payload(vb, transpose, &counts.b_bytes)) return false;
      for (int col = 0; col < n; ++col)
        for (int h = 0; h < depth; ++h)
          panel_b[col * depth + h] = transpose[h * n + col];
    } else {
      if (!view(j.b + pos, n, depth, j.sb, &vb) ||
          !read_payload(vb, panel_b, &counts.b_bytes)) return false;
    }
    ++counts.k_chunks;
    if (sparse) {
      outer_products(m, n, depth);
      continue;
    }
    int32_t correction[kMaxN];
    for (int col = 0; col < n; ++col)
      correction[col] = j.za ? j.za * (depth * j.zb - row_sum(panel_b + col*depth, depth)) : 0;
    int rows = 0, cols = 0, pitch = depth;
#if GM_SIMD
    if (panel_enabled && m >= 4 && n >= 4 && kChunk >= kPanelDepth &&
        depth >= 16 && depth <= kPanelDepth) {
      if (depth < kPanelDepth) {
        pad_panel(panel_a, m, depth);
        pad_panel(panel_b, n, depth);
        pitch = kPanelDepth;
      }
      accumulate4<kPanelDepth>(m, n, j.za, j.zb, correction);
      rows = m & ~3;
      cols = n & ~3;
    }
#endif
    // The scalar shape loop only visits unprocessed rows or columns.
    for (int row = cols == n ? rows : 0; row < m; ++row) {
      const auto* x = panel_a + row * pitch;
      const int32_t z = j.zb ? j.zb * row_sum(x, pitch) : 0;
      for (int col = row < rows ? cols : 0; col < n; ++col) {
        const int32_t raw = dot(x, panel_b + col * pitch, pitch);
        acc[row * n + col] += raw + correction[col] - z;
      }
    }
    counts.macs += uint64_t(m) * n * depth;
  }
  if (j.level == 2) {
    ++counts.tile_commands;
    return write_payload(y, acc);
  }
#if GM_SIMD && !TFLITE_SINGLE_ROUNDING
  if (panel_enabled && j.shift <= 0) {
    if (!quantize_rows(j, bias)) return false;
  } else
#endif
  {
    const int32_t limit = zero_limit(j);
    for (int i = 0; i < m*n; ++i)
      if (!quantize(acc[i], j.bias ? bias[i % n] : 0, j, result + i, limit))
        return false;
  }
  ++counts.quant_commands;
  return write_payload(y, result);
}
}  // namespace

bool set_panel(bool enable) {
#if GM_SIMD
  panel_enabled = enable;
  return panel_enabled;
#else
  (void)enable;
  return false;
#endif
}

void reset() {
  counts = Stats{};
  ready_count = dirty_count = 0;
  fault = nullptr;
  for (auto& s : slots) memset(s.valid, 0, s.size);
}

bool begin() {
  if (fault) return false;
  if (dirty_count) return fail("missing acquire");
  ready_count = 0;
  return true;
}

const char* error() { return fault; }
const Stats& stats() { return counts; }

bool cpu_readable(const void* ptr, size_t bytes) {
  Range r;
  if (fault || !span(ptr, bytes, &r) || !external(r)) return false;
  for (int i = 0; i < dirty_count; ++i)
    if (dirty[i].overlaps(r)) return fail("missing acquire");
  return true;
}

bool publish(const void* ptr, size_t bytes) {
  Range r;
  if (!cpu_readable(ptr, bytes) || !span(ptr, bytes, &r)) return false;
  ++counts.publish_calls;
  return merge(ready, &ready_count, r);
}

bool acquire(const void* ptr, size_t bytes) {
  Range r;
  if (fault || !span(ptr, bytes, &r) || !external(r)) return false;
  ++counts.acquire_calls;
  for (int i = 0; i < dirty_count;) {
    Range& d = dirty[i];
    if (!r.overlaps(d)) { ++i; continue; }
    if (r.covers(d)) {
      d = dirty[--dirty_count];
      continue;
    }
    if (r.lo > d.lo && r.hi < d.hi) {
      if (dirty_count >= kMaxRanges) return fail("acquire fragmentation");
      dirty[dirty_count++] = {r.hi, d.hi};
      d.hi = r.lo;
    } else if (r.lo > d.lo) d.hi = r.lo;
    else d.lo = r.hi;
    ++i;
  }
  return true;
}

int8_t* scratch(int slot) {
  if (slot != kQkvSlot && slot != kFfnSlot) {
    fail("invalid scratch slot");
    return nullptr;
  }
  return slots[slot].data;
}

bool invalidate(int slot) {
  if (fault || !scratch(slot)) return false;
  memset(slots[slot].valid, 0, slots[slot].size);
  return true;
}

bool tap(void* dst, const void* src, size_t bytes) {
  View v;
  return !fault && view(src, 1, bytes, bytes, &v) &&
         cpu_readable(dst, bytes) && read_payload(v, dst, nullptr, true);
}

bool requantize(int32_t dot, int32_t bias, const Job& job, int8_t* out) {
  return cpu_readable(out, sizeof(*out)) && check_quantization(job) &&
         quantize(dot, bias, job, out);
}

bool encode(const Job& j, Wire* wire, Bindings* buffers) {
  if (fault) return false;
  if (!wire || !buffers) return fail("bad command descriptor");
  if (j.level < 1 || j.level > 3) return fail("unknown level");
  Bindings b = {};
  if (!matrix_bytes(j, &b)) return false;
  b.a = j.a;
  b.b = j.b;
  b.dst = j.y;
  b.bias = j.level == 3 ? j.bias : nullptr;
  Wire w = {};
  w.version = kWireVersion;
  w.mode = j.level;
  w.a_addr = kAId;
  w.b_addr = kBId;
  w.dst_addr = kDstId;
  w.m = j.m;
  w.n = j.n;
  w.k = j.k;
  w.stride_a_bytes = j.sa;
  w.stride_b_bytes = j.sb;
  w.stride_dst_bytes = j.level == 1 ? 4 : uint32_t(j.sy)*(j.level == 2 ? 4 : 1);
  w.za = j.za;
  w.zb = j.zb;
  if (j.level == 3) {
    w.has_bias = b.bias != nullptr;
    w.bias_addr = b.bias ? kBiasId : 0;
    w.multiplier = j.multiplier;
    w.shift = j.shift;
    w.zy = j.zy;
    w.lo = j.lo;
    w.hi = j.hi;
  }
  w.flags = (j.transposed_b ? kTransposedB : 0) | (j.resident ? kResident : 0) |
            (j.zero_clamp ? kZeroClamp : 0) | (j.skip_zero ? kSkipZero : 0) |
            (j.lanes ? kLanes : 0);
  *wire = w;
  *buffers = b;
  return true;
}

bool encode_load(bool weights, int slot, const void* src, size_t bytes,
                 Wire* wire, Bindings* buffers) {
  if (fault || !scratch(slot)) return false;
  if (!wire || !buffers) return fail("bad command descriptor");
  if (!bytes || bytes > slots[slot].size) return fail("load capacity");
  *wire = Wire{};
  wire->version = kWireVersion;
  wire->mode = weights ? kLoadWeights : kLoad;
  wire->a_addr = kAId;
  wire->slot = slot;
  wire->load_bytes = uint32_t(bytes);
  *buffers = Bindings{};
  buffers->a = static_cast<const int8_t*>(src);
  buffers->a_bytes = bytes;
  return true;
}

namespace {
// One stream, synchronous lifetime. No job, dimensions, modes or flags
// cross this side table. Only the descriptor and its memory are bound.
struct Command {
  alignas(32) Wire wire;
  Bindings buffers;
};
const Command* active;

bool decode_load(const Wire& w, const Bindings& b) {
  if (w.slot > 1) return fail("invalid scratch slot");
  const size_t bytes = w.load_bytes;
  if (!bytes || bytes > slots[w.slot].size) return fail("load capacity");
  if (w.a_addr != kAId || !b.a || bytes > b.a_bytes) return fail("wire binding");
  // Reject any matrix-only field in a load. Wire has no padding.
  Wire expected = {};
  expected.version = kWireVersion;
  expected.mode = w.mode;
  expected.a_addr = kAId;
  expected.slot = w.slot;
  expected.load_bytes = w.load_bytes;
  if (memcmp(&w, &expected, sizeof(w))) return fail("wire load fields");
  View v;
  Slot& slot = slots[w.slot];
  uint64_t* bucket = w.mode == kLoad ? &counts.a_bytes : &counts.b_bytes;
  if (!view(b.a, 1, bytes, bytes, &v) || !external(v.range) ||
      !invalidate(w.slot) || !read_payload(v, slot.data, bucket)) return false;
  memset(slot.valid, 1, bytes);
  counts.scratch_write_bytes += bytes;
  ++counts.load_commands;
  return true;
}

bool decode_matrix(const Wire& w, const Bindings& b, int32_t* rd) {
  if (w.mode < kDot || w.mode > kQuant) return fail("wire mode");
  if (w.slot || w.load_bytes ||
      (w.flags & ~(kTransposedB | kResident | kZeroClamp | kSkipZero | kLanes)))
    return fail("wire matrix fields");
  if (w.has_bias > 1 || (w.mode != kQuant && (w.has_bias || w.multiplier ||
      w.shift || w.zy || w.lo || w.hi))) return fail("wire quant fields");
  if (w.a_addr != kAId || !b.a || w.b_addr != kBId || !b.b ||
      w.dst_addr != kDstId || !b.dst ||
      w.bias_addr != (w.has_bias ? kBiasId : 0) || (w.has_bias && !b.bias))
    return fail("wire binding");
  if (w.m > kMaxM || w.n > kMaxN || w.k > kMaxK) return fail("matrix dimensions");
  const uint32_t width = w.mode == kQuant ? 1 : 4;
  if (w.stride_a_bytes > INT32_MAX || w.stride_b_bytes > INT32_MAX ||
      w.stride_dst_bytes % width || w.stride_dst_bytes / width > INT32_MAX ||
      (w.mode == kDot && w.stride_dst_bytes != 4)) return fail("stride");
  Job j = {};
  j.level = w.mode;
  j.m = w.m;
  j.n = w.n;
  j.k = w.k;
  j.sa = w.stride_a_bytes;
  j.sb = w.stride_b_bytes;
  j.sy = w.stride_dst_bytes / width;
  j.a = b.a;
  j.b = b.b;
  j.y = b.dst;
  j.bias = w.has_bias ? b.bias : nullptr;
  j.za = w.za;
  j.zb = w.zb;
  j.multiplier = w.multiplier;
  j.shift = w.shift;
  j.zy = w.zy;
  j.lo = w.lo;
  j.hi = w.hi;
  j.transposed_b = w.flags & kTransposedB;
  j.resident = w.flags & kResident;
  j.zero_clamp = w.flags & kZeroClamp;
  j.skip_zero = w.flags & kSkipZero;
  j.lanes = w.flags & kLanes;
  Bindings need = {};
  if (!matrix_bytes(j, &need)) return false;
  if (b.a_bytes < need.a_bytes || b.b_bytes < need.b_bytes ||
      b.dst_bytes < need.dst_bytes || b.bias_bytes < need.bias_bytes)
    return fail("wire capacity");
  if (w.mode == kDot && !cpu_readable(b.dst, sizeof(int32_t))) return false;
  return execute(j, rd);
}
}  // namespace

uint32_t dispatch(uint32_t funct7, uintptr_t rs1, uintptr_t rs2) {
  if (fault) return 1;
  if (funct7 != kFunct7 || rs1 != kWireId || rs2 != sizeof(Wire) || !active) {
    fail("bad command descriptor");
    return 1;
  }
  ++counts.commands;
  const Wire& w = active->wire;
  const Bindings& b = active->buffers;
  if (w.version != kWireVersion || w.reserved) {
    fail("wire version/reserved");
    return 1;
  }
  if (w.mode == kLoad || w.mode == kLoadWeights) return decode_load(w, b) ? 0 : 1;
  int32_t rd = 0;
  return decode_matrix(w, b, &rd) ? uint32_t(rd) : 1;
}

bool submit_wire(const Wire& wire, const Bindings& buffers) {
  if (fault) return false;
  if (active) return fail("nested command");
  const Command command = {wire, buffers};
  active = &command;
  const uint32_t rd = cfu_raw_op(GM_WIRE_FUNCT3, GM_WIRE_FUNCT7, kWireId, sizeof(Wire));
  active = nullptr;
  if (fault) return false;
  if (command.wire.mode == kDot) memcpy(command.buffers.dst, &rd, sizeof(rd));
  return command.wire.mode == kDot || rd == 0;
}

static bool load_to_slot(bool weights, int slot, const void* src, size_t bytes) {
  Wire wire;
  Bindings buffers;
  return encode_load(weights, slot, src, bytes, &wire, &buffers) &&
         submit_wire(wire, buffers);
}

bool load(int slot, const void* src, size_t bytes) {
  return load_to_slot(false, slot, src, bytes);
}

bool load_weights(int slot, const void* src, size_t bytes) {
  return load_to_slot(true, slot, src, bytes);
}

bool submit(const Job& job) {
  Wire wire;
  Bindings buffers;
  return encode(job, &wire, &buffers) && submit_wire(wire, buffers);
}
}  // namespace gm
#endif  // GEMM_MOCK
