// Host only. Force 8+8+3 row chunks in the production FC and BMM kernels.
// A dummy accelerator writes a distinct marker outside the CPU clamp range:
// successful dispatch must retain it; a failed matrix must overwrite it all.
#if defined(__riscv) || defined(NDEBUG)
#error "Host-only fault injection requires assertions"
#endif
#include <cassert>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "tensorflow/lite/kernels/internal/reference/batch_matmul.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/fully_connected.h"

namespace {
constexpr int M = 19;
constexpr uint32_t kCap = 96;  // ceil(K/4) = 3 for K = 11 and K = 12
constexpr uint32_t kCycles = 0x701;  // all error bits if misread as STATUS
constexpr int8_t kMarker = 101, kPoison = -112;
struct Fake {
  uint32_t cap, fault, group, chunk, groups, chunks, waits, checks;
  uint32_t m, n, ldc;
  int8_t* c;
  bool failed() const {
    return groups == group && chunks == chunk;
  }
} hw;

void test(bool fc, bool scratch, unsigned fault, unsigned group, unsigned chunk,
          unsigned cap = kCap) {
  hw = {};
  hw.cap = cap;
  hw.fault = fault;
  hw.group = group;
  hw.chunk = chunk;
  const int N = scratch ? 7 : 8;
  const int K = scratch ? 11 : 12;
  const int batches = fc ? 1 : 2;
  alignas(32) int8_t a[2*M*12], b[8*12], out[2*M*8+4];
  int32_t bias[8];
  for (int i = 0; i < batches*M*K; ++i) a[i] = i % 17 - 8;
  for (int i = 0; i < N*K; ++i) b[i] = i % 13 - 6;
  for (int i = 0; i < N; ++i) bias[i] = i * 7 - 19;
  std::memset(out, 0x55, sizeof out);

  tflite::FullyConnectedParams p{};
  p.input_offset = 3;
  p.weights_offset = -4;
  p.output_multiplier = 1 << 30;
  p.output_shift = -1;
  p.output_offset = 5;
  p.quantized_activation_min = -62;
  p.quantized_activation_max = 63;
  using tflite::RuntimeShape;
  if (fc) {
    const int32_t input[] = {M,K}, filter[] = {N,K}, output[] = {M,N};
    tflite::reference_integer_ops::FullyConnected(
        p, RuntimeShape(2,input), a, RuntimeShape(2,filter), b,
        RuntimeShape(1,N), bias, RuntimeShape(2,output), out);
  } else {
    // Broadcast one lhs over two rhs matrices. BMM consumes rhs as [M,K].
    const int32_t lhs[] = {1,N,K}, rhs[] = {batches,K,M}, output[] = {batches,M,N};
    tflite::reference_ops::BatchMatMul<int8_t,int32_t>(
        p, RuntimeShape(3,lhs), b, RuntimeShape(3,rhs), a, RuntimeShape(3,output), out);
  }
  if (fault & 1) std::_Exit(2);  // BUSY must never return
  assert(hw.groups == unsigned(batches));
  const unsigned commands = cap < kCap ? 0 : 3*batches - (fault ? 3-chunk : 0);
  assert(hw.waits == commands && hw.checks == commands);
  for (int i = 0; i < batches*M; ++i) {
    const bool retry = cap < kCap || (fault && group == unsigned(i/M + 1));
    for (int j = 0; j < N; ++j) {
      int32_t acc = fc ? bias[j] : 0;
      for (int k = 0; k < K; ++k) acc += (a[i*K+k]+3)*(b[j*K+k]-4);
      const int y = tflite::MultiplyByQuantizedMultiplier(acc, 1 << 30, -1) + 5;
      const int expected = retry ? std::max(-62, std::min(63, y)) : kMarker;
      assert(out[i*N+j] == expected);
    }
  }
  for (size_t i = batches*M*N; i < sizeof out; ++i) assert(out[i] == 0x55);
}
}  // namespace

uint32_t software_cfu_raw(uint32_t fn, uint32_t op, CfuWord x, CfuWord y) {
  assert(fn == NPU_GEMM_FUNCT3);
  if (hw.waits != hw.checks) assert(op == NPU_OP_STATUS);
  switch (op) {
    case NPU_OP_CAP:
      ++hw.groups;
      hw.chunks = 0;
      return hw.cap;
    case NPU_OP_SET_DIM:
      hw.m = x & 65535;
      hw.n = x >> 16;
      break;
    case NPU_OP_SET_C:
      hw.c = reinterpret_cast<int8_t*>(x);
      hw.ldc = y;
      break;
    case NPU_OP_START:
      ++hw.chunks;
      assert(hw.chunks <= 3 && hw.m == (hw.chunks == 3 ? 3u : 8u));
      break;
    case NPU_OP_WAIT:
      ++hw.waits;
      for (unsigned i = 0; i < hw.m; ++i)
        std::memset(hw.c+i*hw.ldc, hw.failed() ? kPoison : kMarker, hw.n);
      return kCycles;
    case NPU_OP_STATUS:
      ++hw.checks;
      assert(hw.checks == hw.waits);
      return hw.failed() ? hw.fault : 0;
  }
  return 0;
}

int main(int argc, char** argv) {
  if (argc == 2) {
    std::setbuf(stdout, nullptr);
    std::signal(SIGABRT, [](int) { std::_Exit(73); });
    const bool fc = std::strcmp(argv[1], "fc") == 0;
    test(fc, !fc, 0x401, 1, 2);
    return 1;
  }
  for (int mode = 0; mode < 3; ++mode) {
    const bool fc = mode == 0, scratch = mode == 2;
    test(fc, scratch, 0, 0, 0);
    test(fc, scratch, 0, 0, 0, kCap-1);
    for (auto error : {0x100u, 0x200u, 0x400u})
      for (unsigned g = 1; g <= (fc ? 1u : 2u); ++g)
        for (unsigned c = 1; c <= 3; ++c) test(fc, scratch, error, g, c);
  }
  hw = {};
  hw.cap = kCap;
  alignas(32) int8_t a[M*12] = {}, b[8*12] = {}, c[M*8] = {};
  assert(npu_gemm(a,12,b,12,c,8,nullptr,M,8,12,0,0,1<<30,-1,0,-128,127,
                  NPU_CTRL_BMM) == 3*kCycles);
  std::puts("PASS FC, direct + packed BMM, 45 idle faults, capacity and cycle API");
}
