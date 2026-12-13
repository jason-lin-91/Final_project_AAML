// Independent, host-only GEMM protocol tests. See MOCK.md for commands.
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <vector>

#include "cfu.h"
#include "gemm_mock.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/fully_connected.h"

#ifdef NDEBUG
#error "Run these tests with assertions enabled"
#endif

namespace {
using gm::Job;
using std::vector;

Job make_job(int m, int n, int k, const int8_t* a, const int8_t* b,
             const int32_t* bias, void* y) {
  Job j = {};
  j.level = 3;
  j.m = m;
  j.n = n;
  j.k = k;
  j.sa = j.sb = k;
  j.sy = n;
  j.a = a;
  j.b = b;
  j.bias = bias;
  j.y = y;
  j.za = -3;
  j.zb = bias ? 0 : 2;
  j.zy = -2;
  j.multiplier = 1073741824;
  j.shift = -1;
  j.lo = -10;
  j.hi = 12;
  return j;
}

void publish(const Job& j) {
  assert(gm::publish(j.a, (j.m - 1) * j.sa + j.k));
  assert(gm::publish(j.b, j.transposed_b ? (j.k - 1) * j.sb + j.n
                                         : (j.n - 1) * j.sb + j.k));
  if (j.bias) assert(gm::publish(j.bias, j.n * sizeof(int32_t)));
}

void reference(const Job& j, const int8_t* a, const int8_t* b, int8_t* y) {
  // Independent, contiguous, signed x signed TensorFlow reference.
  tflite::FullyConnectedParams p = {};
  p.input_offset = -j.za;
  p.weights_offset = -j.zb;
  p.output_offset = j.zy;
  p.output_multiplier = j.multiplier;
  p.output_shift = j.shift;
  p.quantized_activation_min = j.lo;
  p.quantized_activation_max = j.hi;
  const int32_t ad[] = {j.m, j.k}, bd[] = {j.n, j.k}, yd[] = {j.m, j.n};
  tflite::reference_integer_ops::FullyConnected(
      p, tflite::RuntimeShape(2, ad), a, tflite::RuntimeShape(2, bd), b,
      tflite::RuntimeShape(1, &j.n), j.bias, tflite::RuntimeShape(2, yd), y);
}

void verify_tile(int m, int n, int k, bool transpose, bool has_bias) {
  const int sa = k + 5, sb = (transpose ? n : k) + 3, sy = n + 7;
  vector<int8_t> a(m*sa), b((transpose ? k : n)*sb), packed_a(m*k), packed_b(n*k);
  vector<int32_t> bias(n), raw(m*n), y32(m*sy, 0x12345678);
  vector<int8_t> y8(m*sy, 99), golden(m*n);
  for (int i = 0; i < m; ++i)
    for (int h = 0; h < k; ++h)
      a[i*sa+h] = packed_a[i*k+h] = ((i*67 + h*103 + 2) % 256) - 128;
  for (int c = 0; c < n; ++c) {
    bias[c] = c*73 - 211;
    for (int h = 0; h < k; ++h)
      b[transpose ? h*sb+c : c*sb+h] = packed_b[c*k+h] = 127 - ((c*31 + h*79) % 256);
  }
  Job j = make_job(m, n, k, a.data(), b.data(), has_bias ? bias.data() : nullptr, nullptr);
  j.sa = sa;
  j.sb = sb;
  j.sy = sy;
  j.transposed_b = transpose;
  j.za = -128;
  j.zb = has_bias ? 0 : 127;
  j.lo = -128;
  j.hi = 127;
  j.shift = k > 125 ? -17 : -11;
  reference(j, packed_a.data(), packed_b.data(), golden.data());
  for (int i = 0; i < m; ++i)
    for (int c = 0; c < n; ++c)
      for (int h = 0; h < k; ++h)
        raw[i*n+c] += (packed_a[i*k+h] - j.za) * (packed_b[c*k+h] - j.zb);

  for (int l = 1; l <= 3; ++l) {
    gm::reset();
    publish(j);
    j.level = l;
    if (l == 1) {
      Job dot = j;
      dot.m = dot.n = 1;
      for (int i = 0; i < m; ++i) {
        for (int c = 0; c < n; ++c) {
          dot.a = j.a + i*sa;
          dot.b = j.b + (transpose ? c : c*sb);
          dot.y = &y32[i*sy+c];
          assert(gm::submit(dot));
        }
      }
    } else {
      j.y = l == 3 ? static_cast<void*>(y8.data()) : static_cast<void*>(y32.data());
      assert(gm::submit(j));
      size_t bytes = ((m-1)*sy + n) * (l == 3 ? 1 : 4);
      assert(gm::acquire(j.y, bytes));
      assert(gm::cpu_readable(j.y, bytes));
    }
    for (int i = 0; i < m; ++i) {
      for (int c = 0; c < sy; ++c) {
        if (l == 3) assert(y8[i*sy+c] == (c < n ? golden[i*n+c] : 99));
        else {
          assert(y32[i*sy+c] == (c < n ? raw[i*n+c] : 0x12345678));
          if (c < n) {
            int8_t out;
            assert(gm::requantize(y32[i*sy+c], has_bias ? bias[c] : 0, j, &out));
            assert(out == golden[i*n+c]);
          }
        }
      }
    }
    const auto& s = gm::stats();
    uint64_t cells = m*n;
    assert(s.commands == (l == 1 ? cells : 1));
    assert(s.k_chunks == s.commands * ((k + gm::kChunk - 1) / gm::kChunk));
    assert(s.macs == cells*k);
    assert(s.a_bytes == (l == 1 ? cells*k : uint64_t(m*k)));
    assert(s.b_bytes == (l == 1 ? cells*k : uint64_t(n*k)));
    assert(s.bias_bytes == (l == 3 && has_bias ? uint64_t(4*n) : 0));
    assert(s.read_bytes == s.a_bytes + s.b_bytes + s.bias_bytes);
    assert(s.write_bytes == (l == 1 ? 0 : cells * (l == 3 ? 1 : 4)));
    assert(gm::begin());
    std::fill(y32.begin(), y32.end(), 0x12345678);
  }
}

const int8_t a[] = {-3, 4, -8, 5, 1, 2, 0, 7, -1, -5};
const int8_t b[] = {1, 2, 3, 4, 5, -6, 1, 3, -3, 2, 8, -2, 0, 4, -7};
const int32_t bias[] = {3, -7, 12};

void resident() {
  gm::reset();
  assert(gm::publish(a, sizeof(a)));
  assert(gm::load(0, a, sizeof(a)));
  assert(gm::begin());
  assert(gm::publish(b, sizeof(b)));
  assert(gm::publish(bias, sizeof(bias)));
  int8_t* hidden = gm::scratch(1);
  for (int col = 0; col < 3; ++col) {
    Job j = make_job(2, 1, 5, gm::scratch(0), b+5*col, bias+col, hidden+col);
    j.sy = 3;
    assert(gm::submit(j));
  }
  assert(gm::begin());
  int8_t snapshot[6];
  int8_t expect[] = {12, -10, -1, 9, -6, 12};
  assert(gm::tap(snapshot, hidden, sizeof(snapshot)));
  assert(!memcmp(snapshot, expect, sizeof(expect)));
  assert(gm::stats().tap_bytes == 6 && gm::stats().write_bytes == 0);
  int32_t y[2];
  Job next = make_job(2, 1, 3, hidden, b, nullptr, y);
  next.level = 2;
  next.za = next.zb = 0;
  assert(gm::publish(b, 3));
  assert(gm::submit(next));
  assert(gm::acquire(y, 4) && gm::cpu_readable(y, 4));
  assert(gm::acquire(y+1, 4) && gm::cpu_readable(y, 8));
  assert(y[0] == -11 && y[1] == 33);
  const auto& s = gm::stats();
  assert(s.scratch_write_bytes == 16 && s.scratch_read_bytes == 36);
  assert(s.commands == 5 && s.load_commands == 1 && s.quant_commands == 3);
  assert(s.read_bytes == 10 + 15 + 12 + 3 && s.write_bytes == 8 && s.macs == 36);
  assert(gm::begin());
  assert(gm::invalidate(1));
  assert(!gm::tap(snapshot, hidden, 1));
}

void weights() {
  gm::reset();
  int8_t y[6], expected[6];
  Job j = make_job(2, 3, 5, a, b, bias, y);
  reference(j, a, b, expected);
  assert(gm::publish(b, sizeof(b)) && gm::load_weights(0, b, sizeof(b)));
  j.b = gm::scratch(0);
  for (int calls = 0; calls < 2; ++calls) {
    assert(gm::begin());
    assert(gm::publish(a, sizeof(a)) && gm::publish(bias, sizeof(bias)));
    assert(gm::submit(j) && gm::acquire(y, sizeof(y)));
    assert(!memcmp(y, expected, sizeof(y)));
  }
  const auto& s = gm::stats();
  assert(s.commands == 3 && s.load_commands == 1 && s.quant_commands == 2);
  assert(s.a_bytes == 2*sizeof(a) && s.b_bytes == sizeof(b));
  assert(s.read_bytes == 2*(sizeof(a) + sizeof(bias)) + sizeof(b));
  assert(s.scratch_write_bytes == sizeof(b) && s.scratch_read_bytes == 2*sizeof(b));
}

void rounding() {
  gm::reset();
  constexpr int n = 33;
  int8_t x = 1, w[n], y[n], expected[n];
  for (int i = 0; i < n; ++i) w[i] = i - n/2;
  Job j = make_job(1, n, 1, &x, w, nullptr, y);
  j.za = j.zb = j.zy = 0;
  publish(j);
  for (int shift : {-31, -2, -1, 0, 1, 3}) {
    j.shift = shift;
    reference(j, &x, w, expected);
    assert(gm::submit(j) && gm::acquire(y, sizeof(y)));
    assert(!memcmp(expected, y, sizeof(y)));
  }
  // Dot instructions may legitimately return the status-like bit values
  // 0, 1 and UINT32_MAX. The sticky protocol error is the only failure flag.
  int32_t d = 0;
  j.level = 1;
  j.n = 1;
  j.y = &d;
  for (int v = -1; v <= 1; ++v) {
    j.b = w + n/2 + v;
    assert(gm::submit(j) && !gm::error() && d == v);
  }
}

void panel_rounding() {
  // Exact checks near both accumulator limits. Have a scalar tail after
  // four complete vectors so saturated output offsets hit both paths.
  int32_t z[] = {INT32_MIN, INT32_MIN+1, INT32_MAX, INT32_MAX-1,
                 -33, -32, -31, -9, -3, -2, -1, 0, 1, 2, 3, 7, 8, 9, 10};
  constexpr int n = sizeof(z)/sizeof(*z);
  int8_t x = 0, w[n] = {}, y[n];
  Job j = make_job(1, n, 1, &x, w, z, y);
  j.za = j.zb = 0;
  j.lo = -128;
  j.hi = 127;
  gm::reset();
  publish(j);
  for (int shift = -31; shift <= 0; ++shift) {
    j.shift = shift;
    for (int multiplier : {0, 1, 1073741824, 1649841118, INT32_MAX}) {
      j.multiplier = multiplier;
      for (int zy : {-128, 0, 127}) {
        j.zy = zy;
        assert(gm::submit(j) && gm::acquire(y, sizeof(y)));
        for (int c = 0; c < n; ++c) {
          const int64_t scaled = tflite::MultiplyByQuantizedMultiplier(
              z[c], multiplier, shift);
          const int64_t output = scaled + zy;
          assert(y[c] == (output < -128 ? -128 : output > 127 ? 127 : output));
        }
      }
    }
  }
  for (int lane = 0; lane < 4; ++lane) {
    for (int sign : {-1, 1}) {
      x = 1;
      w[lane] = sign;
      z[lane] = sign == 1 ? INT32_MAX : INT32_MIN;
      memset(y, 42, sizeof(y));
      gm::reset();
      publish(j);
      assert(!gm::submit(j));
      assert(gm::error() && !strcmp(gm::error(), "requant overflow"));
      for (auto byte : y) assert(byte == 42);
      w[lane] = 0;
    }
  }
  gm::reset();
}

void cpu_requantization() {
  Job j = {};
  j.lo = INT8_MIN;
  j.hi = INT8_MAX;
  j.multiplier = INT32_MAX;
  int8_t y = 42;
  auto reject = [&](int32_t dot, int32_t bias, const char* error) {
    y = 42;
    assert(!gm::requantize(dot, bias, j, &y));
    assert(gm::error() && !strcmp(gm::error(), error) && y == 42);
    gm::reset();
  };
  gm::reset();
  for (int sign : {-1, 1}) {
    const int32_t edge = sign == 1 ? INT32_MAX : INT32_MIN;
    j.zy = sign == 1 ? INT8_MAX : INT8_MIN;
    // The biased dot fits, but adding the output zero point exceeds int32.
    assert(gm::requantize(sign, edge-sign, j, &y) && y == j.zy);
    reject(sign, edge, "requant overflow");
  }
  j.zy = 0;
  j.shift = 30;
  assert(gm::requantize(1, 0, j, &y) && y == INT8_MAX);
  assert(gm::requantize(-2, 0, j, &y) && y == INT8_MIN);
  reject(1, 1, "requant overflow");
  reject(-2, -1, "requant overflow");
  reject(INT32_MIN, INT32_MIN, "requant overflow");
  j.shift = -31;
  assert(gm::requantize(INT32_MAX, 0, j, &y) && y == 1);
  assert(gm::requantize(INT32_MIN, 0, j, &y) && y == -1);
  j.zero_clamp = true;
  j.zy = j.lo;
  assert(gm::requantize(-1, 0, j, &y) && y == j.lo);
  assert(!gm::stats().commands && !gm::stats().clamped);
  auto invalid = [&](int& field, int value) {
    const int old = field;
    field = value;
    reject(0, 0, "quantization parameters");
    field = old;
  };
  for (int shift : {INT32_MIN, -32, 31, INT32_MAX}) invalid(j.shift, shift);
  invalid(j.multiplier, -1);
  invalid(j.zy, 128);
  invalid(j.lo, -129);
  invalid(j.hi, 128);
  j.lo = 1;
  invalid(j.hi, 0);
  puts("PASS: CPU requantization bounds, shifts, zero point saturation and invalid parameters");
}

void ffn1_cases() {
  constexpr int m = 13, k = 512, n = 16;
  int8_t x[m*k], w[n*k], actual[m*n], expected[m*n];
  int zeros = 0;
  for (int i = 0; i < m*k; ++i) {
    x[i] = i%5 == 0 ? i%35-17 : 0;
    zeros += !x[i];
  }
  for (int i = 0; i < n*k; ++i) w[i] = (i%13)-6;
  for (bool panel : {false, true}) {
    const bool active = gm::set_panel(panel);
    for (bool sparse : {false, true})
      for (bool lanes : {false, true})
        for (int width : {7, 8, 11, 16}) {
          gm::reset();
          Job j = make_job(m, width, k, x, w, nullptr, actual);
          j.za = j.zb = 0;
          j.zy = j.lo;
          j.resident = j.zero_clamp = true;
          j.lanes = lanes;
          j.skip_zero = sparse;
          reference(j, x, w, expected);
          publish(j);
          assert(gm::load(0, x, sizeof(x)) && gm::load_weights(1, w, width*k));
          j.a = gm::scratch(0);
          j.b = gm::scratch(1);
          assert(gm::submit(j) && gm::acquire(actual, m*width));
          assert(!memcmp(expected, actual, m*width));
          const auto& s = gm::stats();
          assert(s.resident_jobs == !sparse);
          assert(s.lane_jobs == (active && !sparse && lanes && !(width%8)));
          assert(s.skipped_macs == uint64_t(sparse ? zeros*width : 0));
          assert(s.macs+s.skipped_macs == uint64_t(m*width*k));
          assert(s.scratch_read_bytes == uint64_t((m+width)*k));
        }
    // Only the last byte is missing. A full-depth read must reject it.
    gm::reset();
    Job j = make_job(m, n, k, x, w, nullptr, actual);
    j.za = j.zb = 0;
    j.resident = j.lanes = true;
    publish(j);
    assert(gm::load(0, x, sizeof(x)) && gm::load_weights(1, w, sizeof(w)-1));
    j.a = gm::scratch(0);
    j.b = gm::scratch(1);
    assert(!gm::submit(j) && !strcmp(gm::error(), "invalid resident read"));
    gm::reset();
    // All 31 negative shifts. Compare around the exact threshold with TFLM.
    int8_t input = 0, weights[9] = {}, out[9];
    int32_t z[9] = {INT32_MIN, -1, 0, 0, 0, 0, INT32_MAX, 1, 0};
    Job p = make_job(1, 9, 1, &input, weights, z, out);
    p.za = p.zb = 0;
    p.lo = p.zy = -128;
    p.hi = 127;
    p.zero_clamp = true;
    for (int shift = -31; shift < 0; ++shift) {
      p.shift = shift;
      for (int mult : {1, 1073741824, 1649841118, INT32_MAX}) {
        p.multiplier = mult;
        const int64_t edge = ((1LL<<(30-shift))-(1LL<<30)-1)/mult;
        z[3] = z[8] = int32_t(std::min<int64_t>(edge, INT32_MAX));
        z[4] = int32_t(std::min<int64_t>(edge+1, INT32_MAX));
        z[5] = z[3]-1;
        assert(gm::begin());
        publish(p);
        assert(gm::submit(p) && gm::acquire(out, sizeof(out)));
        for (int i = 0; i < 9; ++i) {
          const int64_t val = tflite::MultiplyByQuantizedMultiplier(z[i], mult, shift);
          assert(out[i] == std::max<int64_t>(-128, std::min<int64_t>(127, val-128)));
        }
      }
    }
    const auto before = gm::stats().clamped;
#if !TFLITE_SINGLE_ROUNDING
    assert(before > 0);
#endif
    p.zy = 0;
    assert(gm::submit(p) && gm::acquire(out, sizeof(out)));
    assert(gm::stats().clamped == before);
    printf("PASS: FFN1 SIMD=%d, tails, sparse MACs, short slots, clamp thresholds\n", int(active));
  }
  gm::set_panel(false);
  gm::reset();
}

void panel_cases() {
  const bool active = gm::set_panel(true);
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD) && !defined(GM_SCALAR_ONLY)
  assert(active);
#else
  assert(!active);
#endif
  for (int k = 1; k <= 129; ++k)
    for (bool transpose : {false, true})
      for (bool has_bias : {false, true})
        verify_tile(4+k%8, 4+(k/8)%8, k, transpose, has_bias);
  for (int k : {125, 512, 2048})
    for (bool transpose : {false, true})
      for (bool has_bias : {false, true})
        verify_tile(61, 64, k, transpose, has_bias);
  panel_rounding();
  printf("PASS: panel active=%d, 528 strided/tail L1/L2/L3 cases, "
         "rounding and overflow guards\n", int(active));
  assert(!gm::set_panel(false));
}

void rejected() {
  int8_t y[6];
  const Job valid = make_job(2, 3, 5, a, b, bias, y);
  auto check = [](const char* reason) {
    assert(gm::error() && !strcmp(gm::error(), reason));
    assert(!gm::begin());
    printf("EXPECTED REJECTION: %s\n", reason);
    gm::reset();
  };
  gm::reset();
  assert(gm::publish(a, sizeof(a)-1));
  assert(gm::publish(b, sizeof(b)) && gm::publish(bias, sizeof(bias)));
  assert(!gm::submit(valid));
  check("missing publish");
  assert(gm::publish(a, sizeof(a)) && gm::publish(b, sizeof(b)));
  assert(!gm::submit(valid));
  check("missing publish");
  unsigned char sparse[2*gm::kMaxRanges+1] = {};
  for (int i = 0; i < gm::kMaxRanges; ++i)
    assert(gm::publish(sparse+2*i, 1));
  assert(!gm::publish(sparse+2*gm::kMaxRanges, 1));
  check("synchronization range capacity");
  publish(valid);
  assert(gm::submit(valid) && gm::acquire(y, sizeof(y)-1));
  assert(!gm::cpu_readable(y, sizeof(y)));
  check("missing acquire");
  publish(valid);
  assert(gm::submit(valid) && !gm::begin());
  check("missing acquire");
  // Reject both a full overlap and a one-byte overlap at the end of
  // an acquired prefix. A failed tap must not copy even the first byte.
  int8_t expected[6];
  reference(valid, a, b, expected);
  for (size_t prefix : {0, 1}) {
    publish(valid);
    assert(gm::load(0, a, sizeof(a)) && gm::submit(valid));
    if (prefix) assert(gm::acquire(y, prefix));
    assert(!gm::tap(y, gm::scratch(0), 2));
    assert(gm::stats().tap_bytes == 0);
    check("missing acquire");
    assert(!memcmp(y, expected, sizeof(y)));
  }
  publish(valid);
  assert(gm::load(0, a, sizeof(a)) && gm::submit(valid));
  assert(gm::acquire(y, 2) && gm::tap(y, gm::scratch(0), 2));
  assert(!memcmp(y, a, 2) && gm::stats().tap_bytes == 2);
  assert(!gm::requantize(0, 0, valid, y+2));
  check("missing acquire");
  assert(!memcmp(y+2, expected+2, sizeof(y)-2));
  assert(!gm::requantize(0, 0, valid, nullptr));
  check("invalid byte range");
  assert(!gm::requantize(0, 0, valid, gm::scratch(0)));
  check("scratch requires load/tap");
  puts("PASS: no tap into pending output, partial acquire boundaries and CPU destinations");
  publish(valid);
  assert(gm::submit(valid));
  assert(gm::acquire(y+1, 4) && gm::cpu_readable(y+1, 4));
  assert(gm::acquire(y, 1) && gm::cpu_readable(y, 5));
  assert(!gm::cpu_readable(y+5, 1));
  check("missing acquire");
  assert(!gm::load(1, a, gm::kFfnBytes+1));
  check("load capacity");
  int8_t tmp[2];
  assert(gm::publish(a, sizeof(a)));
  assert(gm::load(0, a, 8) && gm::load(0, a, 1));
  assert(!gm::tap(tmp, gm::scratch(0), sizeof(tmp)));
  check("scratch data missing");
  assert(!gm::tap(tmp, gm::scratch(1) + gm::kFfnBytes-1, sizeof(tmp)));
  check("scratch bounds");
  assert(!gm::cpu_readable(gm::scratch(0), 1));
  check("scratch requires load/tap");
  assert(!gm::publish(a, SIZE_MAX));
  check("invalid byte range");
  assert(!gm::scratch(2));
  check("invalid scratch slot");
  Job j = valid;
  j.m = gm::kMaxM + 1;
  assert(!gm::submit(j));
  check("matrix dimensions");
  j = valid;
  j.k = gm::kMaxK + 1;
  assert(!gm::submit(j));
  check("matrix dimensions");
  j = valid;
  j.sb = 1;
  assert(!gm::submit(j));
  check("stride");
  j = valid;
  j.shift = 31;
  assert(!gm::submit(j));
  check("quantization parameters");
  j.shift = 30;
  publish(j);
  assert(!gm::submit(j));
  check("requant overflow");
  j = valid;
  j.y = const_cast<int8_t*>(a);
  assert(!gm::submit(j));
  check("in-place operand");
  assert(software_cfu_raw(7, 3, reinterpret_cast<uintptr_t>(&valid), 1) == 1);
  check("bad command descriptor");
  assert(software_cfu_raw(7, 2, reinterpret_cast<uintptr_t>(&valid), sizeof(Job)) == 1);
  check("opcode/level mismatch");
}

template <typename T, size_t N>
void print_rows(const char* key, const T (&data)[N], bool last = false) {
  printf("    \"%s\": [", key);
  for (size_t i = 0; i < N; ++i) printf("%s%d", i ? ", " : "", int(data[i]));
  puts(last ? "]" : "],");
}

void vectors(bool fc) {
  gm::reset();
  int32_t dots[6] = {}, tile[6] = {};
  int8_t quant[6] = {}, expected[6];
  Job j = make_job(2, 3, 5, a, b, fc ? bias : nullptr, quant);
  reference(j, a, b, expected);
  publish(j);
  for (int i = 0; i < 6; ++i) {
    Job dot = make_job(1, 1, 5, a+5*(i/3), b+5*(i%3), j.bias, &dots[i]);
    dot.level = 1;
    assert(gm::submit(dot));
  }
  j.level = 2;
  j.y = tile;
  assert(gm::submit(j) && gm::acquire(tile, sizeof(tile)));
  j.level = 3;
  j.y = quant;
  assert(gm::submit(j) && gm::acquire(quant, sizeof(quant)));
  assert(!memcmp(dots, tile, sizeof(tile)) && !memcmp(quant, expected, sizeof(quant)));
  printf("  {\n    \"op\": \"%s\", \"M\": 2, \"N\": 3, \"K\": 5,\n",
         fc ? "FC" : "BMM_single_head");
  print_rows("A_row_major_MK", a);
  print_rows("B_row_major_NK", b);
  printf("    \"zA\": %d, \"zB\": %d, \"zY\": %d,\n", j.za, j.zb, j.zy);
  if (fc) print_rows("bias", bias);
  else puts("    \"bias\": null,");
  printf("    \"multiplier\": %d, \"shift\": %d, \"clamp\": [%d, %d],\n",
         j.multiplier, j.shift, j.lo, j.hi);
  print_rows("L1_rd_signed_i32", dots);
  print_rows("L2_row_major_MN_i32", tile);
  print_rows("L3_row_major_MN_i8", quant, true);
  puts(fc ? "  }," : "  }");
}
}  // namespace

int main(int argc, char** argv) {
  if (argc == 2 && !strcmp(argv[1], "--vectors")) {
    puts("[");
    vectors(true);
    vectors(false);
    puts("]");
    return 0;
  }
  assert(cfu_op0(5, 100, 200) == 305);
  uint32_t word = 0;
  assert(cfu_op2(0, &word, 0xcafeu) == 0);
  assert(cfu_op1(0, &word, 0) == 0xcafeu);
  for (int k : {1, 5, 63, 64, 65, 125, 512, 2048}) {
    for (bool transpose : {false, true})
      for (bool has_bias : {false, true})
        verify_tile(k == 2048 ? 64 : 3, k == 2048 ? 64 : 7, k, transpose, has_bias);
  }
  puts("PASS: original CFU, 32 strided/tail/zero-point cases x L1/L2/L3, counts");
  rounding();
  puts("PASS: TFLM signed rounding and L1 rd values -1, 0, 1");
  cpu_requantization();
  resident();
  weights();
  puts("PASS: scratch persistence, tap, invalidate, staged FFN, resident weights");
  panel_cases();
  ffn1_cases();
  rejected();
  puts("PASS: synchronization, capacity, range, parameter and protocol failures");
}
