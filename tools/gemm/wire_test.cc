// Host-only tests. The JSON lines on stdout are checked against the independent
// TFLM vectors by run_mock_tests.sh before being exported to the RTL team.
#include <cassert>
#include <cstdio>
#include <cstring>

#include "cfu.h"
#include "gemm_mock.h"

#ifdef NDEBUG
#error "Run these tests with assertions enabled"
#endif

namespace {
using gm::Bindings;
using gm::Job;
using gm::Wire;

const int8_t a[] = {-3, 4, -8, 5, 1, 2, 0, 7, -1, -5};
const int8_t b[] = {1, 2, 3, 4, 5, -6, 1, 3, -3, 2, 8, -2, 0, 4, -7};
const int32_t bias[] = {3, -7, 12};

Job example(bool fc, int level, void* dst) {
  Job j = {};
  j.level = level;
  j.m = level == 1 ? 1 : 2;
  j.n = level == 1 ? 1 : 3;
  j.sa = j.sb = j.k = 5;
  j.sy = j.n;
  j.a = a;
  j.b = b;
  j.bias = fc ? bias : nullptr;
  j.y = dst;
  j.za = -3;
  j.zb = fc ? 0 : 2;
  j.zy = -2;
  j.multiplier = 1 << 30;
  j.shift = -1;
  j.lo = -10;
  j.hi = 12;
  return j;
}

void hex(const char* name, const void* data, size_t n) {
  printf(",\"%s\":\"", name);
  const auto* src = static_cast<const uint8_t*>(data);
  for (size_t i = 0; i < n; ++i) printf("%02x", unsigned(src[i]));
  printf("\"");
}

// Rebuild the descriptor from its little-endian memory image, then submit
// with just the external binding table. The caller's Job is already gone.
void replay(const char* op, const Wire& original, const Bindings& buffers) {
  uint8_t image[96];
  memcpy(image, &original, sizeof(image));
  assert(image[0] == 1 && image[1] == 0 && image[2] == 0 && image[3] == 0);
  Wire w;
  memcpy(&w, image, sizeof(image));
  gm::reset();
  assert(gm::publish(buffers.a, buffers.a_bytes));
  if (buffers.b) assert(gm::publish(buffers.b, buffers.b_bytes));
  if (buffers.bias) assert(gm::publish(buffers.bias, buffers.bias_bytes));
  assert(gm::submit_wire(w, buffers) && gm::stats().commands == 1);
  printf("{\"op\":\"%s\",\"funct3\":%u,\"funct7\":%u,\"rs1\":%u,\"rs2\":%zu",
         op, gm::kFunct3, gm::kFunct7, gm::kWireId, sizeof(w));
  hex("descriptor_le", image, sizeof(image));
  hex("a", buffers.a, buffers.a_bytes);
  hex("b", buffers.b, buffers.b_bytes);
  hex("bias_le", buffers.bias, buffers.bias_bytes);
  if (w.mode == gm::kLoad || w.mode == gm::kLoadWeights) {
    int8_t snapshot[sizeof(b)];
    assert(gm::tap(snapshot, gm::scratch(w.slot), w.load_bytes));
    assert(!memcmp(snapshot, buffers.a, w.load_bytes));
    assert(gm::stats().load_commands == 1);
    assert(gm::stats().a_bytes == (w.mode == gm::kLoad ? w.load_bytes : 0));
    assert(gm::stats().b_bytes == (w.mode == gm::kLoadWeights ? w.load_bytes : 0));
    hex("slot_data", snapshot, w.load_bytes);
  } else {
    if (w.mode != gm::kDot) assert(gm::acquire(buffers.dst, buffers.dst_bytes));
    assert(gm::cpu_readable(buffers.dst, buffers.dst_bytes));
    hex(w.mode == gm::kDot ? "rd_le" : "dst_le", buffers.dst, buffers.dst_bytes);
  }
  puts("}");
}

void examples() {
  Wire w;
  Bindings buffers;
  int32_t dst[6];
  for (int fc = 1; fc >= 0; --fc) {
    for (int level = 1; level <= 3; ++level) {
      assert(gm::encode(example(fc, level, dst), &w, &buffers));
      assert(buffers.a == a && buffers.b == b && buffers.dst == dst);
      assert(buffers.bias == (fc && level == 3 ? bias : nullptr));
      replay(fc ? "FC" : "BMM_single_head", w, buffers);
    }
  }
  assert(gm::encode_load(false, 0, a, sizeof(a), &w, &buffers));
  replay("LOAD_A", w, buffers);
  assert(gm::encode_load(true, 1, b, sizeof(b), &w, &buffers));
  replay("LOAD_WEIGHTS", w, buffers);
}

void binding_and_stride() {
  gm::reset();
  static_assert(gm::kTransposedB == 1 && gm::kResident == 2 && gm::kZeroClamp == 4 &&
                gm::kSkipZero == 8 && gm::kLanes == 16, "wire v1 flags");
  int8_t x[] = {2, 3, 99, -2, -3};
  int8_t y[] = {4, 5, 99, 99, 6, 7};
  int32_t z[] = {0, 0, 1234, 0, 0, 5678};
  Job j = {};
  j.m = j.n = j.k = j.level = 2;
  j.sa = 3;
  j.sb = 4;
  j.sy = 3;
  j.transposed_b = true;  // K x N
  j.a = x;
  j.b = y;
  j.y = z;
  Wire w;
  Bindings mem;
  assert(gm::encode(j, &w, &mem));
  assert(w.stride_a_bytes == 3 && w.stride_b_bytes == 4 && w.stride_dst_bytes == 12);
  assert(w.flags == gm::kTransposedB && mem.dst_bytes == 20);
  assert(gm::publish(x, sizeof(x)) && gm::publish(y, sizeof(y)));
  j = Job{};
  assert(gm::submit_wire(w, mem) && gm::acquire(z, mem.dst_bytes));
  assert(z[0] == 26 && z[1] == 31 && z[2] == 1234 && z[3] == -26 && z[4] == -31 && z[5] == 5678);
  // The descriptor drives arithmetic. Rebind the same IDs to different
  // storage, changing only the serialized zero point and destination.
  int32_t other[5] = {};
  mem.dst = other;
  w.za = 1;
  assert(gm::submit_wire(w, mem) && gm::acquire(other, sizeof(other)));
  assert(other[0] == 16 && other[1] == 19 && other[3] == -36 && other[4] == -43);
  assert(z[0] == 26 && z[4] == -31);
  assert(gm::stats().write_bytes == 32 && gm::stats().tile_commands == 2);
  // More than one flag may be set in the same command.
  Job all = example(true, 3, other);
  all.resident = all.zero_clamp = all.skip_zero = all.lanes = true;
  assert(gm::encode(all, &w, &mem) && w.flags == 30);
  fprintf(stderr, "PASS: command-scoped bindings, pointer width=%zu, high address=%d, padded byte strides, descriptor mutation\n",
          sizeof(uintptr_t)*8, int(uint64_t(reinterpret_cast<uintptr_t>(x)) > UINT32_MAX));
}

void failures() {
  Wire w;
  Bindings mem;
  int32_t dst[6];
  int count = 0;
  auto reject = [&](const char* message) {
    gm::reset();
    assert(gm::publish(a, sizeof(a)) && gm::publish(b, sizeof(b)));
    assert(gm::publish(bias, sizeof(bias)));
    memset(dst, 0x33, sizeof(dst));
    assert(!gm::submit_wire(w, mem));
    assert(gm::error() && !strcmp(gm::error(), message));
    assert(!gm::begin() && !gm::stats().write_bytes && !gm::stats().scratch_write_bytes);
    for (auto v : dst) assert(v == 0x33333333);
    gm::reset();
    ++count;
  };
  auto tile = [&]() { assert(gm::encode(example(true, 2, dst), &w, &mem)); };
  auto quant = [&]() { assert(gm::encode(example(true, 3, dst), &w, &mem)); };
  auto load = [&]() { assert(gm::encode_load(false, 0, a, sizeof(a), &w, &mem)); };
  tile(); w.version++; reject("wire version/reserved");
  tile(); w.reserved = 1; reject("wire version/reserved");
  tile(); w.mode = 0; reject("wire mode");
  tile(); w.flags = 1u << 31; reject("wire matrix fields");
  tile(); w.load_bytes = 8; reject("wire matrix fields");
  tile(); w.m = UINT32_MAX; reject("matrix dimensions");
  tile(); w.n = 0; reject("matrix dimensions");
  tile(); w.stride_dst_bytes = 13; reject("stride");
  tile(); w.stride_dst_bytes = 3; reject("stride");
  tile(); w.stride_dst_bytes = 8; reject("stride");
  tile(); w.stride_b_bytes = UINT32_MAX; reject("stride");
  tile(); w.m = 64; w.stride_a_bytes = INT32_MAX; reject("wire span");
  tile(); w.za = -129; reject("input zero point");
  tile(); w.a_addr = gm::kBId; reject("wire binding");
  tile(); w.dst_addr = 0; reject("wire binding");
  tile(); mem.dst = nullptr; reject("wire binding");
  tile(); mem.a_bytes--; reject("wire capacity");
  tile(); mem.b_bytes--; reject("wire capacity");
  tile(); mem.dst_bytes--; reject("wire capacity");
  tile(); w.stride_dst_bytes += 4; reject("wire capacity");
  tile(); w.zy = 2; reject("wire quant fields");
  quant(); w.has_bias = 2; reject("wire quant fields");
  quant(); w.has_bias = 0; reject("wire binding");
  quant(); mem.bias = nullptr; reject("wire binding");
  quant(); mem.bias_bytes--; reject("wire capacity");
  quant(); w.shift = 31; reject("quantization parameters");
  load(); w.slot = 2; reject("invalid scratch slot");
  load(); w.k = 1; reject("wire load fields");
  load(); w.load_bytes = 0; reject("load capacity");
  load(); w.load_bytes++; reject("wire binding");
  load(); w.a_addr = gm::kDstId; reject("wire binding");
  Job j = example(true, 2, dst);
  j.sy = INT32_MAX;
  assert(!gm::encode(j, &w, &mem) && !strcmp(gm::error(), "wire span"));
  gm::reset();
  // Reusing the command ID after synchronous unbind must never dereference it.
  assert(software_cfu_raw(gm::kFunct3, gm::kFunct7, gm::kWireId, sizeof(w)) == 1);
  assert(gm::error() && !strcmp(gm::error(), "bad command descriptor"));
  gm::reset();
  fprintf(stderr, "PASS: %d rejected descriptors/bindings, byte-stride overflow, unbound command ID\n", count);
}
}  // namespace

int main() {
  gm::reset();
  examples();
  binding_and_stride();
  failures();
}
