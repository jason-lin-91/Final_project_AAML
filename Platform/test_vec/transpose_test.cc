#include <cstdio>
#include <cstdlib>
#include <vector>
#include "vec_isa.h"
uint32_t software_cfu_raw(uint32_t,uint32_t,CfuWord,CfuWord){return 0;}
int main(){
  long bad=0,n=0;
  for(int it=0;it<20000;++it){
    int rows=1+rand()%(it%50==0?130:20), cols=1+rand()%(it%50==0?130:20), oi=rand()%4, oo=rand()%4;
    if(it%3==0){rows=(rows+3)&~3; cols=(cols+3)&~3;}
    std::vector<int8_t> a(rows*cols+8), b(rows*cols+16,0x55);
    for(auto&v:a)v=rand();
    vec_transpose(a.data()+oi,b.data()+oo,rows,cols);
    for(int r=0;r<rows;++r)for(int c=0;c<cols;++c) bad+=b[oo+c*rows+r]!=a[oi+r*cols+c];
    for(int i=0;i<(int)b.size();++i) if(i<oo||i>=oo+rows*cols) bad+=b[i]!=0x55;
    ++n;
  }
  printf("transpose cases=%ld bad=%ld\n",n,bad);
}
