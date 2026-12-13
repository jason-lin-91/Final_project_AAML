#if GEMM_MOCK
#include "gemm_driver.h"
#include "gemm_mock.h"
#include "gemm_switches.h"
#include "tensorflow/lite/kernels/internal/common.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

namespace gemm {
namespace {
// Model dimensions, independent of the mock device limits.
constexpr int kLayers = 8, kFc = 6 * kLayers + 2, kRows = 125, kHidden = 512;
constexpr int kWide = 2048, kChannels = kLayers * (5*kHidden + kWide) + kHidden + 2;
constexpr uint64_t kModelMacs = 3273991168ULL;
struct Layer {
  int src, dst, n, k;
  Quant q;
  const int8_t* w;
  const int32_t* bias;
  int original_za;
  const int32_t* original_bias;
};
Config cfg;
Planner planner;
Layer layers[kFc];
int prepared, used;
int32_t folded[kChannels];
int32_t partial[gm::kMaxM * gm::kMaxN];
int8_t pending[kRows * kHidden];
struct Counters {
  int fc, bmm, fills, hits, pairs, deferred, direct, plans, skipped, partials;
  uint64_t post_bytes, copy_bytes, avoided_macs, pack_bytes;
  int removed, scans;
};
Counters c;
int sample_id, op_id, resident, pending_op;
const int8_t *resident_ptr, *pending_ptr;
enum Fault { Clean, Shift, Bias, Tail, Sync };
Fault fault;

void check(bool ok, const char* msg) {
  if (ok) return;
  printf("GEMM_ERROR %s sample=%d op=%d %s %s\n",
         fault == Sync ? "fault_sync" : "driver", sample_id, op_id, msg,
         gm::error() ? gm::error() : "");
#ifdef __riscv
  __builtin_trap();
#else
  exit(4);
#endif
}

int smaller(int a, int b) { return a < b ? a : b; }
void stage(int slot, const int8_t* data, int bytes) {
  check(gm::begin() && gm::publish(data, bytes) && gm::load(slot, data, bytes),
        "load activations");
}

void post(int8_t* dst, int stride, const gm::Job& j, const int32_t* bias) {
  check(gm::cpu_readable(partial, j.m*j.n*sizeof(int32_t)), "post sync");
  for (int r = 0; r < j.m; ++r) {
    for (int t = 0; t < j.n; ++t) {
      const int32_t d = partial[r*j.n+t] + (bias ? bias[t] : 0);
      int32_t v = tflite::MultiplyByQuantizedMultiplier(d, j.multiplier, j.shift);
      v += j.zy;
      dst[r*stride+t] = v < j.lo ? j.lo : (v > j.hi ? j.hi : v);
    }
  }
  c.post_bytes += (cfg.level == 2 ? 4 : 0)*j.m*j.n + j.m*j.n +
                  (bias ? 4*j.n : 0);
}

// A[M,K], B[N,K] or raw B[K,N]. Complete K stays within each command.
// A resident slot is protected until its final consumer has completed.
void matrix(const int8_t* a, const int8_t* b, int8_t* y, int m, int n, int k,
            Quant q, const int32_t* bias, bool raw = false,
            bool a_local = false, bool y_local = false) {
  if (!m) return;
  check(gm::begin(), "begin");
  if (!a_local && fault != Sync) check(gm::publish(a, m*k), "A");
  check(gm::publish(b, n*k), "B");
  if (bias) check(gm::publish(bias, sizeof(int32_t)*n), "bias");
  const int tile = cfg.level == 1 ? 1 : cfg.tile;
  const int cap_a = gm::kQkvBytes/k, cap_b = gm::kFfnBytes/k;
  // A small stripe can force extra passes over the entire weight matrix.
  const bool cache_a = cfg.reuse && !a_local && resident < 0 && n > tile &&
                       cap_a > 0 && (cap_a >= m || !cfg.weights);
  const int stripe = cache_a ? smaller(cap_a, m) : m;
  const bool slot_busy = a_local && a == gm::scratch(gm::kFfnSlot);
  const bool cache_b = cfg.weights && !raw && !y_local && !slot_busy && stripe > tile &&
                       cap_b > 0 && (cap_b >= tile || cache_a || a_local || !cfg.reuse);
  const int cols = cache_b ? smaller(tile, cap_b) : tile;
  for (int s = 0; s < m; s += stripe) {
    const int h = smaller(stripe, m-s);
    const int8_t* x = a+s*k;
    if (cache_a) {
      check(gm::load(gm::kQkvSlot, x, h*k), "A stripe");
      x = gm::scratch(gm::kQkvSlot);
    }
    for (int t = 0; t < n; t += cols) {
      const int width = smaller(cols, n-t);
      const int8_t* w = b+(raw ? t : t*k);
      if (cache_b) {
        check(gm::load_weights(gm::kFfnSlot, w, width*k), "B block");
        w = gm::scratch(gm::kFfnSlot);
      }
      for (int r = 0; r < h; r += tile) {
        int8_t* dst = y+(s+r)*n+t;
        const int32_t* z = bias ? bias+t : nullptr;
        gm::Job j = {};
        j.level = cfg.level;
        j.m = smaller(tile, h-r);
        j.n = width;
        j.k = k - (fault == Tail);
        j.sa = k;
        j.sb = raw ? n : k;
        j.sy = cfg.level == 3 ? n : width;
        j.a = x+r*k;
        j.b = w;
        j.transposed_b = raw;
        j.za = q.za; j.zb = q.zb; j.zy = q.zy;
        j.multiplier = q.multiplier; j.shift = q.shift;
        j.lo = q.lo; j.hi = q.hi;
        j.bias = cfg.level == 3 ? z : nullptr;
        j.y = cfg.level == 3 ? static_cast<void*>(dst) : partial;
        check(gm::submit(j), "submit");
        if (cfg.level >= 2 && !y_local) {
          const size_t span = ((j.m-1)*j.sy+j.n)*(cfg.level == 2 ? 4 : 1);
          check(gm::acquire(j.y, span), "acquire");
        }
        if (cfg.level < 3) post(dst, n, j, z);
      }
    }
  }
}

bool disjoint(const void* x, const void* y, size_t size) {
  const uintptr_t a = reinterpret_cast<uintptr_t>(x);
  const uintptr_t b = reinterpret_cast<uintptr_t>(y);
  return (a < b ? b-a : a-b) >= size;
}

void planned(int head, const int8_t* a, const int8_t* b, int8_t* y,
             int m, int n, int k, Quant q, const int32_t* bias,
             bool raw = false, bool local = false) {
  Plan p = {};
  if (cfg.plan) ++c.plans;
  if (cfg.plan && planner && planner(sample_id, op_id, head, &p) &&
      p.sample == sample_id && p.op == op_id && p.head == head &&
      p.first >= 0 && p.first <= m && p.count >= 0 && p.count < m &&
      p.count <= m-p.first && p.preserved && p.bytes == m*n &&
      disjoint(p.preserved, y, m*n)) {
    check(gm::cpu_readable(p.preserved, m*n), "preserved rows");
    const int end = p.first+p.count;
    memcpy(y, p.preserved, p.first*n);
    memcpy(y+end*n, p.preserved+end*n, (m-end)*n);
    c.copy_bytes += 2*(m-p.count)*n;
    c.avoided_macs += uint64_t(m-p.count)*n*k;
    if (p.count) ++c.partials;
    else ++c.skipped;
    a += p.first*k;
    y += p.first*n;
    m = p.count;
  }
  matrix(a, b, y, m, n, k, q, bias, raw, local);
}
// A single zero is insufficient. Drop a K coordinate only if ALL rows
// have exactly zA there. No information from the mask or reference is used.
// CPU packing is charged separately from mock memory transfers.
void compact(const Layer& d, const int8_t* a, int8_t* y, int rows) {
  static int8_t packed_a[kRows*kWide], packed_b[kHidden*kWide];
  static uint16_t kept[kWide];
  static uint8_t live[kWide];
  check(gm::cpu_readable(a, rows*kWide) &&
        gm::cpu_readable(d.w, kHidden*kWide), "pack inputs");
  memset(live, 0, sizeof(live));
  for (int r = 0; r < rows; ++r)
    for (int h = 0; h < kWide; ++h)
      live[h] |= a[r*kWide+h] != d.original_za;
  int count = 0;
  for (int h = 0; h < kWide; ++h)
    if (live[h]) kept[count++] = h;
  // A zero column still computes a bias-only result on a device with K>=1.
  if (!count) kept[count++] = 0;
  ++c.scans;
  c.pack_bytes += rows*kWide;
  if (count == kWide) {
    planned(0, a, d.w, y, rows, kHidden, kWide, d.q, d.bias);
    return;
  }
  for (int r = 0; r < rows; ++r)
    for (int h = 0; h < count; ++h)
      packed_a[r*count+h] = a[r*kWide+kept[h]];
  for (int t = 0; t < kHidden; ++t)
    for (int h = 0; h < count; ++h)
      packed_b[t*count+h] = d.w[t*kWide+kept[h]];
  c.pack_bytes += 2*(rows+kHidden)*count;
  c.removed += kWide-count;
  c.avoided_macs += uint64_t(rows)*kHidden*(kWide-count);
  // The full-K folded bias is invalid for a subset of K. Restore the original
  // bias and zero point together, then let the backend center each operand.
  Quant q = d.q;
  q.za = d.original_za;
  planned(0, packed_a, packed_b, y, rows, kHidden, count, q, d.original_bias);
}
}  // namespace

Config build_config() {
  return {GEMM_LEVEL, GEMM_TILE, GEMM_FOLD, GEMM_REUSE, GEMM_QKV, GEMM_FFN,
          GEMM_BMM_DIRECT, GEMM_PLAN, GEMM_WEIGHTS, GEMM_SPARSE, GEMM_SPARSE_ROWS};
}
bool configure(Config config) {
  if (config.level < 0 || config.level > 3 || config.tile <= 0 ||
      config.tile > gm::kMaxM || config.tile > gm::kMaxN ||
      (config.sparse && (config.sparse_rows < 1 || config.sparse_rows > kRows)) ||
      (config.ffn && (config.level != 3 || gm::kFfnBytes < kWide)) ||
      (config.qkv && gm::kQkvBytes < kRows*kHidden)) return false;
  cfg = config;
  prepared = used = 0;
  planner = nullptr;
  fault = Clean;
  return true;
}
#ifdef GEMM_SUITE
bool configure(const char* name) {
  Config v = {};
  v.level = 3;
  v.tile = 32;
  v.sparse_rows = kRows;
  Fault f = Clean;
  if (!strcmp(name, "off")) v.level = 0;
  else if (!strcmp(name, "dot")) v.level = 1;
  else if (!strcmp(name, "tile")) v.level = 2;
  else if (!strcmp(name, "fold")) { v.level = 2; v.fold = true; }
  else if (!strcmp(name, "int8")) v.level = 3;
  else if (!strcmp(name, "tile16")) v.tile = 16;
  else if (!strcmp(name, "tile64")) v.tile = 64;
  else if (!strcmp(name, "reuse")) v.reuse = true;
  else if (!strcmp(name, "weights")) v.weights = true;
  else if (!strcmp(name, "qkv")) v.qkv = true;
  else if (!strcmp(name, "ffn")) v.ffn = true;
  else if (!strcmp(name, "bmm")) v.bmm = true;
  else if (!strcmp(name, "plan")) v.plan = true;
  else if (!strcmp(name, "sparse")) v.sparse = true;
  else if (!strcmp(name, "all") || !strcmp(name, "all8") ||
           !strcmp(name, "balanced") || !strcmp(name, "sprint") ||
           !strcmp(name, "group16") || !strcmp(name, "group32") ||
           !strcmp(name, "group64")) {
    if (!strncmp(name, "group", 5)) v.sparse_rows = atoi(name+5);
    v.fold = v.reuse = v.weights = v.qkv = v.bmm = v.plan = true;
    v.ffn = !strncmp(name, "all", 3);
    v.sparse = strcmp(name, "balanced") != 0;
    v.tile = !strcmp(name, "all8") ? 8 : (v.ffn ? 32 : 64);
  }
  else if (!strcmp(name, "fault_shift")) f = Shift;
  else if (!strcmp(name, "fault_bias")) f = Bias;
  else if (!strcmp(name, "fault_tail")) f = Tail;
  else if (!strcmp(name, "fault_sync")) f = Sync;
  else return false;
  if (!configure(v)) return false;
  fault = f;
  return true;
}
#endif
void set_planner(Planner callback) { planner = callback; }
bool enabled() { return cfg.level != 0; }
bool direct_bmm() { return cfg.bmm; }
void begin_sample(int sample) {
  sample_id = sample;
  op_id = resident = pending_op = -1;
  c = Counters{};
  gm::reset();
}
void begin_op(int op) { op_id = op; }
void prepare_fc(int src, int dst, const int8_t* w, const int32_t* bias,
                int n, int k, Quant q) {
  check(prepared < kFc && k > 0 && k <= gm::kMaxK && n > 0 && n <= kWide,
        "FC shape");
  const int original_za = q.za;
  const int32_t* original_bias = bias;
  if (cfg.fold) {
    check(!q.zb && used+n <= kChannels, "fold preconditions");
    for (int t = 0; t < n; ++t) {
      int64_t sum = 0;
      for (int i = 0; i < k; ++i) sum += w[t*k+i];
      const int64_t value = (bias ? bias[t] : 0) - q.za*sum;
      check(value >= INT32_MIN && value <= INT32_MAX, "fold overflow");
      folded[used+t] = static_cast<int32_t>(value);
    }
    q.za = 0;
    bias = folded+used;
    used += n;
  }
  layers[prepared++] = {src, dst, n, k, q, w, bias, original_za, original_bias};
}

void fc(int src, int dst, const int8_t* a, const int8_t* w, int8_t* y,
        int m, int n, int k) {
  const int i = c.fc++;
  check(i < prepared && m > 0 && m <= kRows, "FC index");
  Layer d = layers[i];
  check(d.src == src && d.dst == dst && d.w == w && d.n == n && d.k == k,
        "FC metadata");
  if (pending_op >= 0) {
    check(op_id == pending_op && pending_ptr == a && m == kRows && n == kHidden,
          "FFN consumer");
    check(gm::cpu_readable(pending, m*n), "FFN result");
    memcpy(y, pending, m*n);
    c.copy_bytes += 2*m*n;
    pending_op = -1;
    ++c.deferred;
    return;
  }
  if (fault == Shift) ++d.q.shift;
  if (fault == Bias) d.bias = nullptr;
  if (cfg.ffn && !(cfg.plan && planner) && m == kRows && k == kHidden &&
      n == kWide && i+1 < prepared && layers[i+1].src == dst &&
      layers[i+1].n == kHidden && layers[i+1].k == n) {
    const Layer& next = layers[i+1];
    const int rows = gm::kFfnBytes/n;
    auto* tmp = gm::scratch(gm::kFfnSlot);
    for (int s = 0; s < m; s += rows) {
      const int h = smaller(rows, m-s);
      check(gm::invalidate(gm::kFfnSlot), "FFN reset");
      matrix(a+s*k, w, tmp, h, n, k, d.q, d.bias, false, false, true);
      // Verification only. The next GEMM always reads scratch, not the tap.
      check(gm::tap(y+s*n, tmp, h*n), "FFN tap");
      matrix(tmp, next.w, pending+s*next.n, h, next.n, n, next.q,
             next.bias, false, true);
    }
    pending_op = op_id+1;
    pending_ptr = y;
    ++c.pairs;
    return;
  }
  // A chained FFN has already consumed this matrix in scratch. Standalone
  // contraction can instead compact across the entire external input.
  if (cfg.sparse && m == kRows && n == kHidden && k == kWide) {
    // A custom planner addresses full output rows. Do not reinterpret its
    // saved rows relative to a smaller K-compaction group.
    const int group = cfg.plan && planner ? m : cfg.sparse_rows;
    for (int r = 0; r < m; r += group)
      compact(d, a+r*k, y+r*n, smaller(m-r, group));
    return;
  }
  if (cfg.qkv && m == kRows && n == kHidden && k == kHidden &&
      i+2 < prepared && layers[i+1].src == src && layers[i+2].src == src) {
    stage(gm::kQkvSlot, a, m*k);
    resident = i+2;
    resident_ptr = a;
    ++c.fills;
  } else if (resident >= 0) {
    check(a == resident_ptr && layers[resident].src == src &&
          m == kRows && k == kHidden, "QKV identity");
    ++c.hits;
  }
  const bool local = resident >= 0;
  planned(0, local ? gm::scratch(gm::kQkvSlot) : a, w, y,
          m, n, k, d.q, d.bias, false, local);
  if (resident == i) resident = -1;
}

void bmm(const int8_t* a, const int8_t* b, int8_t* y, int heads, int m, int n,
         int k, bool raw, Quant q) {
  ++c.bmm;
  if (raw) ++c.direct;
  for (int h = 0; h < heads; ++h) {
    planned(h, a+h*m*k, b+h*n*k, y+h*m*n, m, n, k, q, nullptr, raw);
  }
}

bool end_sample() {
  const auto& s = gm::stats();
  printf("GEMM sample=%d fc=%d bmm=%d qkv_fills=%d qkv_hits=%d ffn_pairs=%d"
         " deferred=%d direct=%d plan_calls=%d skip=%d partial=%d folded=%d",
         sample_id, c.fc, c.bmm, c.fills, c.hits, c.pairs, c.deferred, c.direct,
         c.plans, c.skipped, c.partials, used);
  printf(" scans=%d removed=%d pack_bytes=%llu scratch_read=%llu scratch_write=%llu",
         c.scans, c.removed, (unsigned long long)c.pack_bytes,
         (unsigned long long)s.scratch_read_bytes, (unsigned long long)s.scratch_write_bytes);
  printf(" commands=%llu read_bytes=%llu write_bytes=%llu macs=%llu"
         " a_bytes=%llu b_bytes=%llu bias_bytes=%llu loads=%llu k_chunks=%llu"
         " tap_bytes=%llu post_bytes=%llu copy_bytes=%llu avoided_macs=%llu\n",
         (unsigned long long)s.commands, (unsigned long long)s.read_bytes,
         (unsigned long long)s.write_bytes, (unsigned long long)s.macs,
         (unsigned long long)s.a_bytes, (unsigned long long)s.b_bytes,
         (unsigned long long)s.bias_bytes, (unsigned long long)s.load_commands,
         (unsigned long long)s.k_chunks, (unsigned long long)s.tap_bytes,
         (unsigned long long)c.post_bytes, (unsigned long long)c.copy_bytes,
         (unsigned long long)c.avoided_macs);
  if (!enabled()) return !c.fc && !c.bmm && !s.commands;
  const int pairs = cfg.ffn && !(cfg.plan && planner) ? kLayers : 0;
  const int group = cfg.sparse && !(cfg.plan && planner) ? cfg.sparse_rows : kRows;
  const int extra = cfg.sparse ? (kLayers-pairs)*((kRows-1)/group) : 0;
  return gm::begin() && prepared == kFc && c.fc == kFc && c.bmm == 2*kLayers &&
         c.fills == cfg.qkv*kLayers && c.hits == cfg.qkv*2*kLayers &&
         c.scans == cfg.sparse*(kLayers-pairs)+extra &&
         c.pairs == pairs && c.deferred == pairs && c.direct == cfg.bmm*kLayers &&
         pending_op < 0 && resident < 0 && used == cfg.fold*kChannels &&
         c.plans == cfg.plan*(kFc-2*pairs+2*kLayers*8+extra) &&
         s.macs + c.avoided_macs == kModelMacs;
}
}  // namespace gemm
#endif
