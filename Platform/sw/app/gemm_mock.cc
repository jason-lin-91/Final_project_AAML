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

bool read_payload(const View& v, void* dst, uint64_t* bucket, bool tap_only = false) {
  const size_t bytes = v.rows * v.width;
  if (v.slot) {
    const size_t start = v.range.lo - v.slot->bounds().lo;
    for (size_t i = 0; i < v.rows; ++i) {
      if (memchr(v.slot->valid + start + i * v.stride, 0, v.width))
        return fail("scratch data missing");
    }
    if (tap_only) counts.tap_bytes += bytes;
    else counts.scratch_read_bytes += bytes;
  } else {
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

bool quantize(int32_t d, int32_t bias, const Job& j, int8_t* y) {
  const int64_t v = int64_t(d) + bias;
  const int64_t scaled = v * (int64_t(1) << (j.shift > 0 ? j.shift : 0));
  if (scaled > INT32_MAX || scaled < INT32_MIN) return fail("requant overflow");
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

bool execute(const Job& j, int32_t* rd) {
  if (j.m < 1 || j.m > kMaxM || j.n < 1 || j.n > kMaxN ||
      j.k < 1 || j.k > kMaxK || (j.level == 1 && (j.m != 1 || j.n != 1)))
    return fail("matrix dimensions");
  if (j.sa < j.k || j.sb < (j.transposed_b ? j.n : j.k) ||
      (j.level != 1 && j.sy < j.n)) return fail("stride");
  if (!is_i8(j.za) || !is_i8(j.zb)) return fail("input zero point");
  if (j.level == 3 && (j.multiplier < 0 || j.shift < -31 || j.shift > 30 ||
      !is_i8(j.zy) || !is_i8(j.lo) || !is_i8(j.hi) || j.lo > j.hi))
    return fail("quantization parameters");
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
  for (int pos = 0; pos < k; pos += kChunk) {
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
    int32_t correction[kMaxN];
    for (int col = 0; col < n; ++col)
      correction[col] = j.za ? j.za * (depth * j.zb - row_sum(panel_b + col*depth, depth)) : 0;
    for (int row = 0; row < m; ++row) {
      const auto* x = panel_a + row * depth;
      const int32_t z = j.zb ? j.zb * row_sum(x, depth) : 0;
      for (int col = 0; col < n; ++col) {
        const int32_t raw = dot(x, panel_b + col * depth, depth);
        acc[row * n + col] += raw + correction[col] - z;
      }
    }
    counts.macs += uint64_t(m) * n * depth;
  }
  if (j.level == 2) {
    ++counts.tile_commands;
    return write_payload(y, acc);
  }
  for (int i = 0; i < m*n; ++i)
    if (!quantize(acc[i], j.bias ? bias[i % n] : 0, j, result + i)) return false;
  ++counts.quant_commands;
  return write_payload(y, result);
}
}  // namespace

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
  Range target;
  return !fault && view(src, 1, bytes, bytes, &v) &&
         span(dst, bytes, &target) && external(target) &&
         read_payload(v, dst, nullptr, true);
}

static bool load_to_slot(uint32_t opcode, int slot, const void* src, size_t bytes) {
  if (fault || !scratch(slot)) return false;
  if (bytes == 0 || bytes > slots[slot].size) return fail("load capacity");
  return cfu_raw_op(kFunct3, opcode, src, (bytes << 1) | size_t(slot)) == 0;
}

bool load(int slot, const void* src, size_t bytes) {
  return load_to_slot(kLoad, slot, src, bytes);
}

bool load_weights(int slot, const void* src, size_t bytes) {
  return load_to_slot(kLoadWeights, slot, src, bytes);
}

bool submit(const Job& job) {
  if (fault) return false;
  if (job.level < 1 || job.level > 3) return fail("unknown level");
  if (job.level == 1 && !cpu_readable(job.y, sizeof(int32_t))) return false;
  const uint32_t rd = cfu_raw_op(kFunct3, job.level, &job, sizeof(Job));
  if (fault) return false;
  if (job.level == 1) memcpy(job.y, &rd, sizeof(rd));
  return job.level == 1 || rd == 0;
}

uint32_t dispatch(uint32_t opcode, uintptr_t rs1, uintptr_t rs2) {
  if (fault) return 1;
  ++counts.commands;
  if (opcode == kLoad || opcode == kLoadWeights) {
    const size_t bytes = rs2 >> 1;
    const int slot = int(rs2 & 1);
    View v;
    if (!bytes || bytes > slots[slot].size) { fail("load capacity"); return 1; }
    uint64_t* bucket = opcode == kLoad ? &counts.a_bytes : &counts.b_bytes;
    if (!view(reinterpret_cast<const void*>(rs1), 1, bytes, bytes, &v) ||
        !external(v.range) || !invalidate(slot) ||
        !read_payload(v, slots[slot].data, bucket)) return 1;
    memset(slots[slot].valid, 1, bytes);
    counts.scratch_write_bytes += bytes;
    ++counts.load_commands;
    return 0;
  }
  if (opcode < kDot || opcode > kQuant || !rs1 || rs1 % alignof(Job) ||
      rs2 != sizeof(Job)) {
    fail("bad command descriptor");
    return 1;
  }
  const auto& j = *reinterpret_cast<const Job*>(rs1);
  if (uint32_t(j.level) != opcode) { fail("opcode/level mismatch"); return 1; }
  int32_t rd = 0;
  return execute(j, &rd) ? uint32_t(rd) : 1;
}
}  // namespace gm
#endif  // GEMM_MOCK
