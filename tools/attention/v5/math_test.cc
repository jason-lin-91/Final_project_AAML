#include "attention_sum.h"
#include "attention_bound.h"
#include <cassert>
#include <cstdio>
#include <cstring>
#include <random>

int main() {
  using namespace attention;
  std::mt19937 rng(453);
  alignas(8) int8_t x[516];
  for (int skew = 0; skew < 4; ++skew) {
    assert(row_sum::aligned(x+skew,x) == (skew == 0));
    assert(row_sum::aligned(x,x+skew) == (skew == 0));
  }
  for (int t = 0; t < 10256; ++t) {
    row_sum::Packed s;
    int total = 0;
    for (int j = 0; j < 512; ++j) {
      x[j] = t < 256 ? int8_t(t-128) : int8_t(rng());
      total += x[j];
    }
    for (int i = 0; i < 512; i += 4) {
      uint32_t word;
      std::memcpy(&word, x+i, 4);
      s.add(word);
    }
    assert(s.finish512() == total);
  }
  std::memset(x, 127, sizeof x);
  assert(bound::squared(x,-128) == unsigned(bound::kMaxDot));
  for (int t : {0,1,29686,88521,bound::kMaxDot}) {
    assert(bound::radius([&](int x){return x>=-t && x<=bound::kMaxDot;}) == t);
    assert(bound::radius([&](int x){return x<=t && x>=-bound::kMaxDot;}) == t);
    assert(bound::uniform(t,t,t));
    if (t) assert(!bound::uniform(t,t,t-1));
    assert(bound::uniform(0,bound::kMaxDot,t));
  }
  for (int i=0; i<100000; ++i) {
    int dot=0;
    int a=int8_t(rng()), b=int8_t(rng());
    for (int j=0; j<64; ++j) {
      x[j]=int8_t(rng());
      x[j+64]=int8_t(rng());
      dot += (int(x[j])-a)*(int(x[j+64])-b);
    }
    int r = rng() % (bound::kMaxDot+1);
    if (bound::uniform(bound::squared(x,a), bound::squared(x+64,b), r))
      assert(-r<=dot && dot<=r);
  }
  std::puts("PASS alignment, 256 constant + 10000 random rows, radius edges, 100000 dot products");
}
