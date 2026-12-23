#include <cstdio>
#include <cstdlib>
#include <random>
#include "vec_isa.h"
uint32_t software_cfu_raw(uint32_t,uint32_t,CfuWord,CfuWord){return 0;}
static std::mt19937 g(1234);
static long n_cmd=0;
static void c(int f,uint32_t a,uint32_t b){ uint32_t r=vec_model_cmd(f,a,b); printf("%02x %08x %08x %08x\n",f,a,b,r); ++n_cmd; }
static uint32_t rnd(){ uint32_t r=g(); if((g()&7)==0){ const uint32_t s[]={0x80808080u,0x7f7f7f7fu,0,0xffffffffu,0x807f00ffu}; r=s[g()%5]; } return r; }
int main(){
  for(int i=0;i<256;++i){c(3,i,0);c(4,i,0);}
  c(0,0,0);
  for(int cfg=0;cfg<1500;++cfg){
    int mode=g()%4;
    int kind=g()%3;
    for(int i=0;i<256;++i){
      int32_t a,b;
      if(mode<2){ a=(int32_t)g()>>(kind==0?2:(kind==1?8:20)); b=(int32_t)g()>>(kind==0?2:12);}
      else if(mode==2){ a=(int)(g()%511)-255; b=(int)(g()%511)-255; }
      else { a=(int)(g()%65535)-32767; b=(int)(g()%65535)-32767; }
      if(cfg%5==0 || (g()&3)==0){ c(3,i,a); c(4,i,b); }
    }
    c(5,mode,0);
    int32_t mul=(g()&0x7fffffff); if(g()&1) mul|=0x40000000;
    int sh=(int)(g()%34)-31; if((g()&15)==0) mul=0x7fffffff;
    c(1,mul,sh);
    int lo=(int)(g()%256)-128, hi=(int)(g()%256)-128; if(lo>hi){int t=lo;lo=hi;hi=t;} if(g()&1){lo=-128;hi=127;}
    int off=(int)(g()%256)-128;
    c(2,off,((uint32_t)(hi&0xffff)<<16)|(uint32_t)(lo&0xffff));
    for(int k=0;k<20;++k) c(0x10,rnd(),rnd());
    // softmax
    c(6,0x80,0); uint32_t row[8];
    for(int k=0;k<8;++k){row[k]=rnd(); c(0x11,row[k],0);}
    c(7,0,0); for(int k=0;k<8;++k) c(0x12,row[k],0); c(8,0,0);
    for(int k=0;k<8;++k) c(0x13,row[k],0);
    // sum / transpose
    c(7,0,0); for(int k=0;k<6;++k) c(0x14,rnd(),0); c(8,0,0);
    c(0x20,rnd(),rnd()); c(0x21,rnd(),rnd()); for(int k=0;k<4;++k) c(0x22,k,0);
  }
  fprintf(stderr,"commands=%ld\n",n_cmd);
}
