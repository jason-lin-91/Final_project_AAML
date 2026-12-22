// Command and record coverage only. Never use these host ticks as measurements.
#if defined(__riscv) || defined(NDEBUG)
#error "Host-only profile smoke test requires assertions"
#endif
#include "npu_isa.h"
#include "menu.h"
#include "model_data.h"
#include "tflm_runner.h"
#include "tensorflow/lite/kernels/internal/common.h"
#include <cstdio>
#include <cassert>
#include <algorithm>

#ifndef ATTENTION_ISA_TEST
uint32_t bprofile::host_tick() {
  static uint32_t t = 0xfffffff0u;
  return ++t;
}
namespace bprofile {void dump();}
extern "C" void __real__Z21print_profile_summaryv() {std::abort();}
alignas(16) uint8_t g_model[42311176];
int g_model_len = sizeof(g_model);
void menu_run(const Menu*) {}
#endif

uint32_t software_cfu_raw(uint32_t fn, uint32_t op, CfuWord x, CfuWord y) {
  assert(fn == 6);
  static const int8_t *a,*b;
  static const int32_t* bias;
  static int8_t* c;
  static int lda,ldb,ldc,m,n,k,za,zb,mul,shift,off,lo,hi;
  switch (op) {
    case NPU_OP_CAP:
#if ATTENTION_ISA_TEST
      return 262144;
#else
      return 65536;
#endif
    case NPU_OP_STATUS: return 0;
    case NPU_OP_SET_DIM: m=x&65535; n=x>>16; k=y; break;
    case NPU_OP_SET_A: a=(const int8_t*)x; lda=y; break;
    case NPU_OP_SET_B: b=(const int8_t*)x; ldb=y; break;
    case NPU_OP_SET_C: c=(int8_t*)x; ldc=y; break;
    case NPU_OP_SET_BIAS: bias=(const int32_t*)x; break;
    case NPU_OP_SET_OFFSET: za=int32_t(x); zb=int32_t(y); break;
    case NPU_OP_SET_QMUL: mul=int32_t(x); shift=int32_t(y); break;
    case NPU_OP_SET_QOUT: off=int32_t(x); lo=int16_t(y); hi=int16_t(y>>16); break;
    case NPU_OP_SET_CTRL:
#if ATTENTION_OVERLAP
      assert(x==21 || x==23);
#else
      assert(x==5 || x==7);
#endif
      break;
    case NPU_OP_START: assert(a && b && c && m>0 && n>0 && k>0); break;
    case NPU_OP_WAIT:
#if ATTENTION_ISA_TEST
      std::printf("GEMM_CMD %d %d %d\n",m,n,k);
#endif
      for (int i=0;i<m;++i) for(int j=0;j<n;++j) {
        int32_t acc=bias ? bias[j] : 0;
        for (int l=0;l<k;++l) acc+=(a[i*lda+l]+za)*(b[j*ldb+l]+zb);
        int v=tflite::MultiplyByQuantizedMultiplier(acc,mul,shift)+off;
        c[i*ldc+j]=std::min(hi,std::max(lo,v));
      }
      return 1;
    default: std::abort();
  }
  return 0;
}

#ifndef ATTENTION_ISA_TEST
int main(int argc, char** argv) {
  assert(argc==2);
  FILE* f=std::fopen(argv[1],"rb");
  assert(f && std::fread(g_model,1,sizeof g_model,f)==sizeof g_model && std::fgetc(f)==EOF);
  std::fclose(f);
  tflm_run_inference();
  bprofile::dump();
}
#endif
