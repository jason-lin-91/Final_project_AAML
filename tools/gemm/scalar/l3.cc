// 300k standalone level-3 jobs with 4 columns. Each job checks an independently
// computed dot against the archived TFLM requantization primitive and int64 clamp.
#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdio>
#include "gemm_mock.h"
#include "tensorflow/lite/kernels/internal/common.h"

#if TFLITE_SINGLE_ROUNDING
#error "This differential probe requires TFLM double rounding."
#endif

static uint32_t seed = 0x62a41b7du;
static uint32_t next_word() {
    seed ^= seed << 13;
    seed ^= seed >> 17;
    seed ^= seed << 5;
    return seed;
}
static int random_byte() { return int(next_word() & 255u) - 128; }
static int mismatch(int iteration, int row, int col, int expected, int actual, gm::Job j) {
    std::fprintf(stderr, "FAIL i=%d row=%d col=%d expected=%d actual=%d shift=%d multiplier=%d\n",
                 iteration, row, col, expected, actual, j.shift, j.multiplier);
    return 1;
}
int main() {
    gm::reset();
    const bool panel = gm::set_panel(true);
#ifdef GM_SCALAR_ONLY
    if (panel) return 2;
#else
    if (!panel) { std::fprintf(stderr, "NEON panel path unavailable\n"); return 3; }
#endif
    std::printf("xorshift32=0x%08x panel=%d rounds=300000 n=4 m=1|4 k=1|17|64|65 shifts=-31..0\n",
                seed, int(panel));
    int8_t a[4*65], b[4*65], out[16];
    int32_t bias[4];
    int values = 0, interior = 0, low = 0, high = 0;
    uint32_t signature = 2166136261u;
    const int depths[] = {1,17,64,65};
    for (int rep = 0; rep < 300000; ++rep) {
        gm::Job j = {};
        j.level = 3;
        j.m = rep%5 == 0 ? 4 : 1;
        j.n = j.sy = 4;
        j.sa = j.sb = j.k = depths[next_word()%4];
        j.a = a; j.b = b; j.y = out; j.bias = bias;
        j.za = random_byte(); j.zb = random_byte(); j.zy = random_byte();
        j.lo = rep%7 == 0 ? j.zy : -128;
        j.hi = 127;
        j.zero_clamp = rep%7 == 0;
        j.shift = -int(next_word()%32);
        j.multiplier = int32_t(next_word() & 0x7fffffffu);
        if (rep%101 == 0) j.multiplier = 0;
        if (rep%103 == 0) j.multiplier = INT32_MAX;
        for (int h=0; h<j.m*j.k; ++h) a[h] = int8_t(random_byte());
        for (int h=0; h<j.n*j.k; ++h) b[h] = int8_t(random_byte());
        // Leave more than 65*255*255 headroom for every int32 accumulator.
        for (int c=0; c<4; ++c) {
            int32_t magnitude = int32_t(next_word() & (rep%2 ? 0x7f7fffffu : 0x000fffffu));
            bias[c] = (next_word() & 1u) ? magnitude : -magnitude;
        }
        if (!gm::begin() || !gm::publish(a,j.m*j.k) || !gm::publish(b,j.n*j.k) ||
            !gm::publish(bias,sizeof(bias)) || !gm::submit(j) ||
            !gm::acquire(out,j.m*j.n) || !gm::cpu_readable(out,j.m*j.n)) {
            std::fprintf(stderr,"protocol error rep=%d %s\n",rep,gm::error());
            return 4;
        }
        for (int r=0;r<j.m;++r) for (int c=0;c<j.n;++c) {
            int64_t acc = bias[c];
            for (int h=0;h<j.k;++h)
                acc += (int(a[r*j.k+h])-j.za)*(int(b[c*j.k+h])-j.zb);
            if (acc < INT32_MIN || acc > INT32_MAX) return 5;
            const int64_t q = tflite::MultiplyByQuantizedMultiplier(int32_t(acc),j.multiplier,j.shift);
            const int expected = int(std::min<int64_t>(j.hi,std::max<int64_t>(j.lo,q+j.zy)));
            const int actual = out[r*j.n+c];
            if (actual != expected) return mismatch(rep,r,c,expected,actual,j);
            ++values;
            if (actual == j.lo) ++low;
            else if (actual == j.hi) ++high;
            else ++interior;
            signature = (signature ^ uint8_t(actual))*16777619u;
        }
    }
    if (gm::stats().quant_commands != 300000 || !gm::begin() || values != 1920000) return 6;
    std::printf("PASS jobs=%llu values=%d low=%d high=%d interior=%d zero_clamped=%llu fnv1a32=%08x\n",
        (unsigned long long)gm::stats().quant_commands, values, low, high, interior,
        (unsigned long long)gm::stats().clamped, signature);
}
