
#include <cassert>
#include <cstdio>
#include <algorithm>
#include <initializer_list>
#undef USE_NPU
#define USE_NPU 1
#include "attention_layout.cc"

namespace attention {
void lut_row(int, const int8_t* a, int8_t* b) { std::memcpy(b,a,125); }
}
static int cap, fail, head, row, count, m;
static unsigned status;
static bool waiting, failed;
uint32_t software_cfu_raw(uint32_t fn, uint32_t op, CfuWord a, CfuWord b) {
    assert(fn==6 && !failed && head<8);
    if (waiting) assert(op==NPU_OP_STATUS);
    switch(op){
    case NPU_OP_CAP: assert(!row); return cap;
    case NPU_OP_SET_DIM:
        m=a&0xffff;
        assert(a>>16==64 && b==125 && m>0 && m<=125-row && ((m+7)/8)*1024<=cap);
        assert(m==std::min(125-row,(cap/1024)*8));
        break;
    case NPU_OP_SET_A: assert(a==uint32_t(uintptr_t(attention::Weights(head)+row*128)) && b==128); break;
    case NPU_OP_SET_C: assert(a==uint32_t(uintptr_t(attention::Result(head)+row*64)) && b==64); break;
    case NPU_OP_WAIT: waiting=true; return 0x701;
    case NPU_OP_STATUS:
        assert(waiting); waiting=false;
        if(++count==fail) {failed=true; return status;}
        row+=m;
        if(row==125) {++head; row=0;}
        break;
    }
    return 0;
}
static int8_t scores[8*125*125], v[125*512];
int main() {
    for(int h=0;h<8;++h) scores[(h*125+124)*125]=1;
    for(int c: {0,1023,1024,2048,8192,16383,16384,65536}){
        cap=c;
        int rows=8*(cap/1024);
        const int total=rows?8*((125+rows-1)/rows):0;
        for(unsigned err:{1u,0x100u,0x200u,0x400u}){
            status=err;
            for(int i=0;i<=total;++i) {
                row=head=count=0;fail=i;failed=waiting=false;
                attention::layout_scores(1,scores);
                assert(!attention::layout_shared_heads());
                const bool ok=attention::layout_context(v,0,0,1,0);
                assert(!waiting && ok==(total && !fail) && failed==bool(fail));
                assert(count==(fail?fail:total));
                if(ok) assert(head==8 && !row);
            }
        }
        std::printf("cap=%d normal_commands=%d fault_cases=%d PASS\n",cap,total,total*4);
    }
}
