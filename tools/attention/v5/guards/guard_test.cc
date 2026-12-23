// No model, board or CTX. Exercise the actual packed route with a mock
// STATUS register. Do not link this translation unit into the application.
#include "attention_layout.h"
#include "npu_isa.h"
#include <cassert>
#include <initializer_list>
#include <cstdio>
#include <cstring>

namespace {
unsigned cap, commands, waits, status;
alignas(32) int8_t q[64004], k[64004];
}
uint32_t software_cfu_raw(uint32_t fn, uint32_t op, CfuWord, CfuWord) {
  assert(fn == 6);
  if (op == NPU_OP_CAP) return cap;
  if (op == NPU_OP_START) ++commands;
  if (op == NPU_OP_WAIT) ++waits;
  if (op == NPU_OP_STATUS) return status;
  return 0;
}
namespace attention {
bool lut_ready(int) { return true; }
bool lut_same_class(int, int8_t x, int8_t y) { return x==y; }
void lut_row(int, const int8_t*, int8_t* out) {
  std::memset(out, -126, 125);
}
}
int main() {
  using namespace attention;
  ScorePlan p{};
  cap=8192;
  assert(layout_bounded(1,p,q,k)==ScoreResult::Original);
  p.ready=true;
  assert(layout_bounded(1,p,q+1,k)==ScoreResult::Original);
  assert(layout_bounded(1,p,q,k+2)==ScoreResult::Original);
  assert(layout_bounded(1,p,nullptr,k)==ScoreResult::Original);
  cap=8191;
  assert(layout_bounded(1,p,q,k)==ScoreResult::Original);
  assert(!commands && !waits);
  cap=8192;
  p.probability = -126;
  assert(layout_bounded(1,p,q,k)==ScoreResult::Computed);
  assert(!commands && !waits && layout_shared_heads()==8);
  std::memset(q,1,sizeof q);
  std::memset(k,1,sizeof k);
  for (unsigned err : {1u,256u,512u,1024u}) {
    status=err;
    commands=waits=0;
    assert(layout_bounded(1,p,q,k)==ScoreResult::Error);
    assert(commands==1 && waits==1);
  }
  std::puts("PASS readiness, address, capacity, zero input and four failing NPU statuses");
}
