#if GEMM_MOCK
#include "gemm_driver.h"
#include "gemm_plan.h"
#include "gemm_mock.h"
#include "gemm_switches.h"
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
// A fused FFN may need the next operator's row decision before writing FFN1.
// Retain only the decision. Preserved rows are read at the consumer itself.
Plan next_plan;
Layer layers[kFc];
int prepared, used, current_layer, invocation;
bool configured;
int32_t folded[kChannels];
int32_t partial[gm::kMaxM * gm::kMaxN];
int8_t pending[kRows * kHidden];
struct Counters {
  int fc, bmm, fills, hits, pairs, deferred, direct, plans, skipped, partials;
  uint64_t post_bytes, copy_bytes, avoided_macs, pack_bytes;
  int removed, scans, attention_rows, projection_rows;
  uint64_t cpu_macs, probe_bytes, residual_zeros;
  int centered, unpaired, planned_down;
};
Counters c;
bool panel_active;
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
      check(gm::requantize(partial[r*j.n+t], bias ? bias[t] : 0, j,
                           dst+r*stride+t), "CPU requantization");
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
        const bool expand = n == kWide && k == kHidden && !raw;
        j.resident = (cfg.resident && expand) || cfg.resident_512;
        j.lanes = cfg.lanes;
        j.zero_clamp = cfg.zero_clamp && expand;
        j.skip_zero = cfg.skip_zero && expand && m == kRows && current_layer >= 5*6;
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

// Resolve plans in the original row coordinates, once per FC or BMM head.
// No plan, an invalid one, and a full computation all use the normal schedule.
Plan lookup(int op, int head, int m, int n) {
  Plan p = {};
  if (!cfg.plan) return {};
  ++c.plans;
  if (!planner || !planner(sample_id, op, head, &p) ||
      p.sample != sample_id || p.op != op || p.head != head ||
      p.first < 0 || p.first > m || p.count < 0 || p.count >= m ||
      p.count > m-p.first) return {};
  if (p.discard) {
    if (p.preserved || p.bytes || p.first || p.count != live::keep_rows(op) ||
        m != kRows || n != live::cols(op) || head < 0 ||
        head >= (live::bmm(op) ? 8 : 1)) return {};
  } else if (!p.preserved || p.bytes != m*n) {
    return {};
  }
  return p;
}

bool apply_plan(const Plan& p, const int8_t* a, const int8_t* b, int8_t* y,
                int m, int n, int k, Quant q, const int32_t* bias,
                bool raw = false, bool local = false) {
  if (!p.discard) {
    if (!p.preserved || !disjoint(p.preserved, y, m*n)) return false;
    check(gm::cpu_readable(p.preserved, m*n), "preserved rows");
    const int end = p.first+p.count;
    if (p.first) memcpy(y, p.preserved, p.first*n);
    if (end < m) memcpy(y+end*n, p.preserved+end*n, (m-end)*n);
    c.copy_bytes += 2*(m-p.count)*n;
  }
  c.avoided_macs += uint64_t(m-p.count)*n*k;
  if (p.count) {
    ++c.partials;
    matrix(a+p.first*k, b, y+p.first*n, p.count, n, k, q, bias, raw, local);
  } else {
    ++c.skipped;
  }
  return true;
}
// First occurrence order is essential: index[r] <= r. After a compact GEMM
// write Y in reverse row order, so a source is never overwritten too early.
struct RowMap {
  int count;
  uint8_t index[kRows], first[kRows];

  void collect(const int8_t* a, int m, int k, bool enabled) {
    count = 0;
    uint8_t buckets[256] = {};
    for (int r = 0; r < m; ++r) {
      if (enabled) {
        const int8_t* row = a+r*k;
        // Cheap fingerprint is only an index. Equality requires all k bytes.
        uint32_t h = 0;
        for (int pos = 0; pos < k; pos += 8)
          h = h*33u + static_cast<uint8_t>(row[pos]);
        c.probe_bytes += (k+7)/8;
        uint8_t slot = static_cast<uint8_t>(h ^ (h>>16));
        while (buckets[slot]) {
          const int id = buckets[slot]-1;
          c.probe_bytes += 2*k;  // Conservative, memcmp can stop earlier.
          if (!memcmp(row, a+first[id]*k, k)) break;
          ++slot;
        }
        if (buckets[slot]) {
          index[r] = buckets[slot]-1;
          continue;
        }
        buckets[slot] = count+1;
      }
      index[r] = count;
      first[count++] = r;
    }
  }

  void restore(int8_t* y, int m, int n) const {
    if (count == m) return;
    check(gm::cpu_readable(y, count*n), "unique output");
    for (int r = m-1; r >= 0; --r) {
      if (r == index[r]) continue;
      memcpy(y+r*n, y+index[r]*n, n);
      c.copy_bytes += 2*n;
    }
  }
};

// No retained answers: rows are compared within this invocation and head.
// This scratch shares the FFN packing allocation, never used concurrently.
int8_t packed_a[kRows*kWide], packed_b[kHidden*kWide];

void repeated(const int8_t* a, const int8_t* b, int8_t* y, int m,
              int n, int k, Quant q, const int32_t* bias, bool raw, bool fc) {
  check(m == kRows && k <= kHidden && n <= kHidden &&
        gm::cpu_readable(a, m*k) && gm::cpu_readable(b, n*k), "repetition shape");
  RowMap map;
  map.collect(a, m, k, cfg.unique);
  const int u = map.count;
  if (fc) c.projection_rows += u;
  else c.attention_rows += u;
  c.avoided_macs += uint64_t(m-u)*n*k;
  const int8_t* x = a;
  const int8_t* w = b;
  int depth = k;
  static int32_t adjusted[kHidden];
  if (fc && cfg.constant && u > 1) {
    // For all r, A[r,h] == A[0,h] at constant positions. Move those terms
    // into the bias in the CURRENT coordinates (possibly already folded).
    uint8_t varying[kHidden] = {};
    for (int i = 1; i < u; ++i) {
      const int8_t* row = a+map.first[i]*k;
      for (int h = 0; h < k; ++h) varying[h] |= row[h] != a[h];
    }
    c.probe_bytes += uint64_t(2)*(u-1)*k;
    uint16_t live[kHidden], fixed[kHidden];
    int nf = 0;
    depth = 0;
    for (int h = 0; h < k; ++h) {
      if (varying[h]) live[depth++] = h;
      else fixed[nf++] = h;
    }
    if (depth == 0) live[depth++] = fixed[--nf];
    if (nf) {
      for (int i = 0; i < u; ++i) {
        const auto* row = a+map.first[i]*k;
        for (int h = 0; h < depth; ++h) packed_a[i*depth+h] = row[live[h]];
      }
      for (int t = 0; t < n; ++t) {
        int64_t sum = bias ? bias[t] : 0;
        const auto* weights = b+t*k;
        for (int h = 0; h < nf; ++h) {
          const int j = fixed[h];
          sum += (int(a[j])-q.za)*(int(weights[j])-q.zb);
        }
        check(sum >= INT32_MIN && sum <= INT32_MAX, "constant correction");
        adjusted[t] = static_cast<int32_t>(sum);
        for (int h = 0; h < depth; ++h) packed_b[t*depth+h] = weights[live[h]];
      }
      c.avoided_macs += uint64_t(u)*n*nf;
      c.cpu_macs += n*nf;
      c.pack_bytes += 2*(u+n)*depth + 2*n*nf + 4*n*(1+(bias != nullptr));
      x = packed_a;
      w = packed_b;
      bias = adjusted;
    }
  }
  if (depth == k && u < m && u > 1) {
    for (int i = 0; i < u; ++i) memcpy(packed_a+i*k, a+map.first[i]*k, k);
    c.pack_bytes += 2*u*k;
    x = packed_a;
  }
  matrix(x, w, y, u, n, depth, q, bias, raw);
  map.restore(y, m, n);
}

// A single zero is insufficient. Drop a K coordinate only if ALL rows
// have exactly zA there. No information from the mask or reference is used.
// CPU packing is charged separately from mock memory transfers.
void compact(const Layer& d, const int8_t* a, int8_t* y, int rows) {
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
    matrix(a, d.w, y, rows, kHidden, kWide, d.q, d.bias);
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
  matrix(packed_a, packed_b, y, rows, kHidden, count, q, d.original_bias);
}
// Center each input column once. The feasible interval includes zero,
// even when the original input spans the complete int8 range.
void centered_fc(const Layer& d, const int8_t* a, int8_t* y) {
  static int32_t shifted[kWide];
  int16_t coeff[kHidden];
  check(gm::cpu_readable(a, kRows*kHidden) && gm::cpu_readable(d.w, kWide*kHidden) &&
        (!d.bias || gm::cpu_readable(d.bias, kWide*sizeof(int32_t))), "FFN1 sync");
  for (int h = 0; h < kHidden; ++h) {
    uint8_t histogram[256] = {};
    for (int r = 0; r < kRows; ++r) ++histogram[a[r*kHidden+h]+128];
    int lo = 255, hi = 0, pivot = 0;
    for (int v = 0; v < 256; ++v) {
      if (!histogram[v]) continue;
      if (v < lo) lo = v;
      hi = v;
      if (histogram[v] > histogram[pivot]) pivot = v;
    }
    pivot -= 128;
    if (pivot < hi-255) pivot = hi-255;
    if (pivot > lo) pivot = lo;
    coeff[h] = pivot-d.q.za;
    c.residual_zeros += histogram[pivot+128];
    for (int r = 0; r < kRows; ++r) packed_a[r*kHidden+h] = a[r*kHidden+h]-pivot;
  }
  for (int t = 0; t < kWide; ++t) {
    // 512 * 255 * 128 fits int32. W is symmetric. Bias addition uses int64.
    int32_t dot = 0;
    for (int h = 0; h < kHidden; ++h) dot += coeff[h]*d.w[t*kHidden+h];
    const int64_t value = int64_t(dot)+(d.bias ? d.bias[t] : 0);
    check(value >= INT32_MIN && value <= INT32_MAX, "FFN1 bias overflow");
    shifted[t] = static_cast<int32_t>(value);
  }
  ++c.centered;
  c.cpu_macs += kHidden*kWide;
  c.pack_bytes += 3*kRows*kHidden + kWide*kHidden + (d.bias ? 8 : 4)*kWide;
  Quant q = d.q;
  q.za = 0;
  matrix(packed_a, d.w, y, kRows, kWide, kHidden, q, shifted);
}
}  // namespace

Config build_config() {
  return {GEMM_LEVEL, GEMM_TILE, GEMM_FOLD, GEMM_REUSE, GEMM_QKV, GEMM_FFN,
          GEMM_BMM_DIRECT, GEMM_PLAN, GEMM_WEIGHTS, GEMM_SPARSE, GEMM_SPARSE_ROWS,
          GEMM_UNIQUE, GEMM_CONSTANT, GEMM_PANEL, GEMM_FFN1_RESIDENT,
          GEMM_FFN1_CLAMP, GEMM_FFN1_CENTER, GEMM_FFN1_SKIP, GEMM_RESIDENT_512, GEMM_LANES};
}
bool configure(Config config) {
  if (config.level < 0 || config.level > 3 || config.tile <= 0 ||
      config.tile > gm::kMaxM || config.tile > gm::kMaxN ||
      (config.sparse && (config.sparse_rows < 1 || config.sparse_rows > kRows)) ||
      (config.ffn && (config.level != 3 || gm::kFfnBytes < kWide)) ||
      (config.qkv && gm::kQkvBytes < kRows*kHidden)) return false;
  cfg = config;
  configured = true;
  panel_active = gm::set_panel(cfg.panel);
  prepared = used = 0;
  planner = nullptr;
  fault = Clean;
  return true;
}
#ifdef GEMM_SUITE
bool configure(const char* name) {
  if (!strcmp(name, "minimal")) {
    Config v = {};
    v.level = 2;
    v.tile = 64;
    v.fold = true;
    return configure(v);
  }
  if (!strcmp(name, "handoff")) {
    // First hardware contract: B[N,K], int32 D, no scratch load commands.
    Config v = {};
    v.level = 2;
    v.tile = v.sparse_rows = 64;
    v.fold = v.plan = v.sparse = v.unique = v.constant = true;
    return configure(v);
  }
  const bool chain = !strcmp(name, "chain"), portable = !strcmp(name, "portable");
  const bool mix = !strcmp(name, "mix") || chain || portable;
  const bool stream = !strcmp(name, "stream") || mix;
  const bool wide = !strcmp(name, "wide") || !strcmp(name, "wide4");
  const bool lanes = !strcmp(name, "wide") || !strcmp(name, "lanes");
  const bool residual = !strcmp(name, "residual") || mix;
  if (wide || lanes || stream || residual || !strcmp(name, "resident") || !strcmp(name, "clamp") ||
      !strcmp(name, "center") || !strcmp(name, "skip")) {
    if (!configure(chain ? "fastall" : "fast64")) return false;
    Config trial = cfg;
    trial.panel = !portable;
    trial.resident = stream || !strcmp(name, "resident") || !strcmp(name, "lanes");
    trial.resident_512 = wide;
    trial.lanes = lanes;
    trial.zero_clamp = stream || !strcmp(name, "clamp");
    trial.center = residual || !strcmp(name, "center");
    trial.skip_zero = residual || !strcmp(name, "skip");
    return configure(trial);
  }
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
  else if (!strcmp(name, "unique")) v.unique = true;
  else if (!strcmp(name, "constant")) v.constant = true;
  else if (!strcmp(name, "panel")) v.panel = true;
  else if (!strcmp(name, "packed32") || !strcmp(name, "rows32") ||
           !strcmp(name, "reduce32") || !strcmp(name, "fast32") ||
           !strcmp(name, "fast64") || !strcmp(name, "fast16") ||
           !strcmp(name, "fast125") || !strcmp(name, "fastall")) {
    v.tile = 64;
    v.fold = v.reuse = v.qkv = v.bmm = v.weights = v.plan = v.sparse = true;
    v.panel = !strncmp(name, "fast", 4) || !strcmp(name, "packed32");
    v.unique = strcmp(name, "packed32") != 0;
    v.constant = v.unique && strcmp(name, "rows32") != 0;
    v.ffn = !strcmp(name, "fastall");
    v.sparse_rows = !strcmp(name, "fast64") ? 64 : !strcmp(name, "fast16") ? 16 :
                    !strcmp(name, "fast125") ? kRows : 32;
  }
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
bool discard_dead_rows(int sample, int op, int head, Plan* out) {
  const int count = live::keep_rows(op);
  if (count < 0) return false;
  *out = {sample, op, head, 0, count, nullptr, 0, true};
  return true;
}
bool enabled() { return cfg.level != 0; }
bool direct_bmm() { return cfg.bmm; }
void begin_sample(int sample) {
  sample_id = sample;
  op_id = resident = pending_op = -1;
  c = Counters{};
  next_plan = Plan{};
  gm::reset();
}
void begin_op(int op) { op_id = op; }
void init_graph() {
  if (!configured) check(configure(build_config()), "build configuration");
  // Called by each FC Init, before any FC Prepare, including after a new
  // interpreter reuses exactly the same address and tensor arena.
  invocation = prepared = used = 0;
}
void enter_fc(int layer, int op) {
  if (layer == 0) begin_sample(invocation++);
  begin_op(op);
}
void leave_fc(int layer) {
  if (layer == kFc-1) check(end_sample(GEMM_AUTO_TRACE), "graph dispatch");
}
int prepare_fc(int src, int dst, const int8_t* w, const int32_t* bias,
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
  layers[prepared] = {src, dst, n, k, q, w, bias, original_za, original_bias};
  return prepared++;
}

void fc(int src, int dst, const int8_t* a, const int8_t* w, int8_t* y,
        int m, int n, int k, int i) {
  ++c.fc;
  current_layer = i;
  check(i >= 0 && i < prepared && m > 0 && m <= kRows, "FC index");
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
  const int8_t* input = local ? gm::scratch(gm::kQkvSlot) : a;
  const bool expand = cfg.ffn && m == kRows && k == kHidden && n == kWide &&
                      i+1 < prepared && layers[i+1].src == dst &&
                      layers[i+1].n == kHidden && layers[i+1].k == n;
  const bool down = m == kRows && n == kHidden && k == kWide;
  Plan p;
  if (next_plan.preserved || next_plan.discard) {
    check(down && next_plan.op == op_id, "planned FFN consumer");
    p = next_plan;
    next_plan = Plan{};
  } else {
    p = lookup(op_id, 0, m, n);
  }
  if (apply_plan(p, input, w, y, m, n, k, d.q, d.bias, false, local)) {
    if (expand) ++c.unpaired;
    if (down) ++c.planned_down;
    if (resident == i) resident = -1;
    return;
  }
  if (expand) {
    next_plan = lookup(op_id+1, 0, m, kHidden);
    if (next_plan.preserved || next_plan.discard) ++c.unpaired;
  }
  if (expand && !next_plan.preserved && !next_plan.discard) {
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
  if (cfg.center && !d.q.zb && i >= 5*6 &&
      i < kLayers*6 && m == kRows && n == kWide && k == kHidden) {
    centered_fc(d, a, y);
    return;
  }
  // A chained FFN has already consumed this matrix in scratch. Standalone
  // contraction can instead compact across the entire external input.
  if (cfg.sparse && m == kRows && n == kHidden && k == kWide) {
    const int group = cfg.sparse_rows;
    for (int r = 0; r < m; r += group)
      compact(d, a+r*k, y+r*n, smaller(m-r, group));
    return;
  }
  // The output projection is the fourth FC of each pinned transformer block.
  if ((cfg.unique || cfg.constant) &&
      i < kLayers*6 && i%6 == 3 && m == kRows && n == kHidden && k == kHidden) {
    check(resident < 0, "projection with live QKV");
    repeated(a, w, y, m, n, k, d.q, d.bias, false, true);
    return;
  }
  matrix(input, w, y, m, n, k, d.q, d.bias, false, local);
  if (resident == i) resident = -1;
}

void bmm(const int8_t* a, const int8_t* b, int8_t* y, int heads, int m, int n,
         int k, bool raw, Quant q) {
  ++c.bmm;
  if (raw) ++c.direct;
  for (int h = 0; h < heads; ++h) {
    const int8_t *x = a+h*m*k, *w = b+h*n*k;
    int8_t* dst = y+h*m*n;
    if (apply_plan(lookup(op_id, h, m, n), x, w, dst, m, n, k, q, nullptr, raw))
      continue;
    if (cfg.unique && m == kRows && k == kRows && n == 64)
      repeated(x, w, dst, m, n, k, q, nullptr, raw, false);
    else
      matrix(x, w, dst, m, n, k, q, nullptr, raw);
  }
}

bool end_sample(bool report) {
  const auto& s = gm::stats();
  if (report) {
    printf("GEMM sample=%d fc=%d bmm=%d qkv_fills=%d qkv_hits=%d ffn_pairs=%d"
           " deferred=%d direct=%d plan_calls=%d skip=%d partial=%d folded=%d",
           sample_id, c.fc, c.bmm, c.fills, c.hits, c.pairs, c.deferred, c.direct,
           c.plans, c.skipped, c.partials, used);
    printf(" scans=%d removed=%d pack_bytes=%llu scratch_read=%llu scratch_write=%llu",
           c.scans, c.removed, (unsigned long long)c.pack_bytes,
           (unsigned long long)s.scratch_read_bytes, (unsigned long long)s.scratch_write_bytes);
    if (cfg.unique || cfg.constant || cfg.panel || cfg.center)
      printf(" attention_rows=%d projection_rows=%d cpu_macs=%llu probe_bytes=%llu panel=%d",
             c.attention_rows, c.projection_rows, (unsigned long long)c.cpu_macs,
             (unsigned long long)c.probe_bytes, int(panel_active));
    if (cfg.resident || cfg.resident_512 || cfg.lanes || cfg.zero_clamp || cfg.center || cfg.skip_zero)
      printf(" resident_jobs=%llu lane_jobs=%llu clamped=%llu skipped_macs=%llu centered=%d residual_zeros=%llu",
             (unsigned long long)s.resident_jobs, (unsigned long long)s.lane_jobs,
             (unsigned long long)s.clamped,
             (unsigned long long)s.skipped_macs, c.centered, (unsigned long long)c.residual_zeros);
    printf(" commands=%llu read_bytes=%llu write_bytes=%llu macs=%llu"
           " a_bytes=%llu b_bytes=%llu bias_bytes=%llu loads=%llu k_chunks=%llu"
           " tap_bytes=%llu post_bytes=%llu copy_bytes=%llu avoided_macs=%llu\n",
           (unsigned long long)s.commands, (unsigned long long)s.read_bytes,
           (unsigned long long)s.write_bytes, (unsigned long long)s.macs,
           (unsigned long long)s.a_bytes, (unsigned long long)s.b_bytes,
           (unsigned long long)s.bias_bytes, (unsigned long long)s.load_commands,
           (unsigned long long)s.k_chunks, (unsigned long long)s.tap_bytes,
           (unsigned long long)c.post_bytes, (unsigned long long)c.copy_bytes,
           (unsigned long long)(c.avoided_macs+s.skipped_macs));
  }
  if (!enabled()) return !c.fc && !c.bmm && !s.commands;
  const int pairs = cfg.ffn ? kLayers-c.unpaired : 0;
  const int scans = cfg.sparse ? (kLayers-pairs-c.planned_down)*
                                (1+(kRows-1)/cfg.sparse_rows) : 0;
  return gm::begin() && prepared == kFc && c.fc == kFc && c.bmm == 2*kLayers &&
         c.fills == cfg.qkv*kLayers && c.hits == cfg.qkv*2*kLayers &&
         c.scans == scans && !next_plan.preserved && !next_plan.discard &&
         c.pairs == pairs && c.deferred == pairs && c.direct == cfg.bmm*kLayers &&
         pending_op < 0 && resident < 0 && used == cfg.fold*kChannels &&
         c.plans == cfg.plan*(kFc+2*kLayers*8) &&
         s.macs + c.avoided_macs + s.skipped_macs == kModelMacs;
}
}  // namespace gemm
#endif
