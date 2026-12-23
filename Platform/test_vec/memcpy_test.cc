#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <cstddef>
extern "C" void* fm(void*,const void*,size_t);
int main(){
  static unsigned char s[600],d[600],r[600]; long n=0,bad=0;
  for(int i=0;i<600;++i)s[i]=rand();
  for(int so=0;so<8;++so)for(int dof=0;dof<8;++dof)for(int len=0;len<=520;++len){
    for(int i=0;i<600;++i)d[i]=r[i]=0x55;
    for(int i=0;i<len;++i)r[dof+i]=s[so+i];
    fm(d+dof,s+so,len);
    for(int i=0;i<600;++i)if(d[i]!=r[i]){++bad;break;}
    ++n;
  }
  printf("memcpy cases=%ld bad=%ld\n",n,bad);
}
