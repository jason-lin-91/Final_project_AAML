#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>
#include "tensorflow/lite/kernels/internal/common.h"
#include "tensorflow/lite/kernels/internal/types.h"
#include "tensorflow/lite/kernels/internal/quantization_util.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/add.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/mul.h"
#include "tensorflow/lite/kernels/internal/reference/sub.h"
#include "tensorflow/lite/kernels/internal/reference/softmax.h"
#include "tensorflow/lite/kernels/internal/reference/reduce.h"
#ifdef PATCHED
#include "tensorflow/lite/kernels/internal/reference/integer_ops/fast_sqdiff.h"
uint32_t software_cfu_raw(uint32_t,uint32_t,CfuWord,CfuWord){return 0;}
#endif
using namespace tflite;
static int R(int lo,int hi){return lo+rand()%(hi-lo+1);}
struct Sh{std::vector<int> a,b,o;};
static FILE* f;
static void emit(const void*p,size_t n){fwrite(p,1,n,f);}
int main(int,char**argv){
  f=fopen(argv[1],"wb"); srand(777);
  std::vector<Sh> shapes={
   {{1,8,125,125},{1,1,1,125},{1,8,125,125}},
   {{1,8,125,125},{},{1,8,125,125}},
   {{},{1,8,125,125},{1,8,125,125}},
   {{1,125,512},{1,125,1},{1,125,512}},
   {{1,125,1},{1,125,512},{1,125,512}},
   {{1,125,512},{512},{1,125,512}},
   {{1,125,512},{1,125,512},{1,125,512}},
   {{1,1,1,125},{1,1,1,125},{1,1,1,125}},
   {{1,125,1},{1,125,1},{1,125,1}},
   {{2,3,5,103},{2,1,5,1},{2,3,5,103}},
   {{1,64,16,9},{1,64,1,9},{1,64,16,9}},
   {{1,2,7,1001},{1,2,1,1},{1,2,7,1001}},
   {{1,8,125,125},{1,8,125,125},{1,8,125,125}},
   {{3,7,31,3},{1,7,1,3},{3,7,31,3}},
  };
  for(int iter=0;iter<30;++iter) for(auto&sh:shapes){
    ArithmeticParams p;
    p.left_shift=20;
    p.input1_offset=R(-127,127); p.input2_offset=R(-127,127);
    p.input1_multiplier=R(1<<30,0x7fffffff); p.input2_multiplier=R(1<<30,0x7fffffff);
    p.input1_shift=-R(0,8); p.input2_shift=-R(0,8);
    p.output_multiplier=R(1<<30,0x7fffffff); p.output_shift=(iter%2)?-R(10,24):-R(0,31);
    p.output_offset=R(-128,127);
    p.quantized_activation_min=(iter%3==0)?-128:R(-128,0);
    p.quantized_activation_max=(iter%3==0)?127:R(0,127);
    ArithmeticParams pm=p; pm.output_shift=R(-25,2);          // mul, incl. left shift
    ArithmeticParams pq=p; pq.left_shift=7; pq.output_shift=-R(8,24);  // sqdiff
    auto mk=[&](std::vector<int>&d){RuntimeShape s((int)d.size(),d.empty()?nullptr:d.data());return s;};
    RuntimeShape s1=mk(sh.a),s2=mk(sh.b),so=mk(sh.o);
    int n1=s1.FlatSize(),n2=s2.FlatSize(),no=so.FlatSize();
    int oa=iter%5==4?R(1,3):0, ob=iter%5==4?R(1,3):0, oo=iter%7==6?R(1,3):0;  // misalignment
    std::vector<int8_t> A(n1+8),B(n2+8),O(no+16,0x55);
    for(auto&v:A)v=R(-128,127); for(auto&v:B)v=R(-128,127);
    if(iter%4==1){for(auto&v:A)v=R(-128,-120);}
    int8_t*a=A.data()+oa,*b=B.data()+ob,*o=O.data()+oo;
    bool same=(sh.a==sh.b);
    auto done=[&](){ emit(O.data(),O.size()); };   // includes guard bytes
    if(same) reference_integer_ops::Add(p,s1,a,s2,b,so,o); else reference_integer_ops::BroadcastAdd4DSlow(p,s1,a,s2,b,so,o); done();
    reference_integer_ops::BroadcastAdd4DSlow(p,s1,a,s2,b,so,o); done();
    if(same) reference_integer_ops::Mul(pm,s1,a,s2,b,so,o); else reference_integer_ops::BroadcastMul4DSlow(pm,s1,a,s2,b,so,o); done();
    reference_integer_ops::BroadcastMul4DSlow(pm,s1,a,s2,b,so,o); done();
    if(same) reference_ops::Sub(p,s1,a,s2,b,so,o); else reference_ops::BroadcastQuantSubSlow(p,s1,a,s2,b,so,o); done();
    reference_ops::BroadcastQuantSubSlow(p,s1,a,s2,b,so,o); done();
    {
#ifdef PATCHED
      if(!reference_integer_ops::SquaredDifferenceInt8Fast(pq,s1,a,s2,b,so,o))
#endif
      {
        NdArrayDesc<4> d1,d2; NdArrayDescsForElementwiseBroadcast(s1,s2,&d1,&d2);
        RuntimeShape es=RuntimeShape::ExtendedShape(4,so);
        for(int i=0;i<es.Dims(0);++i)for(int j=0;j<es.Dims(1);++j)for(int k=0;k<es.Dims(2);++k)for(int l=0;l<es.Dims(3);++l){
          int x=a[SubscriptToIndex(d1,i,j,k,l)], y=b[SubscriptToIndex(d2,i,j,k,l)];
          int32_t s1v=MultiplyByQuantizedMultiplierSmallerThanOneExp((pq.input1_offset+x)*(1<<pq.left_shift),pq.input1_multiplier,pq.input1_shift);
          int32_t s2v=MultiplyByQuantizedMultiplierSmallerThanOneExp((pq.input2_offset+y)*(1<<pq.left_shift),pq.input2_multiplier,pq.input2_shift);
          int32_t d=s1v-s2v;
          int32_t r=MultiplyByQuantizedMultiplier(d*d,pq.output_multiplier,pq.output_shift)+pq.output_offset;
          r=std::min(pq.quantized_activation_max,std::max(pq.quantized_activation_min,r));
          o[Offset(es,i,j,k,l)]=r;
        }
      }
      done();
    }
  }
  // Softmax int8
  const float scales[]={0.02f,0.05f,0.1f,0.2f,0.5f,0.9f};
  const int depths[]={125,128,64,9,8,7,3,200};
  for(float sc:scales) for(int depth:depths) for(int kind=0;kind<4;++kind){
    SoftmaxParams sp; int shift; 
    PreprocessSoftmaxScaling(1.0,sc,5,&sp.input_multiplier,&shift);
    sp.input_left_shift=shift; sp.diff_min=-1.0*CalculateInputRadius(5,shift);
    const int rows=20; std::vector<int8_t> in(rows*depth+8), out(rows*depth+16,0x55);
    for(auto&v:in) v= kind==0?R(-128,127): kind==1?R(-10,10): kind==2?-128: (rand()%8?R(-128,-100):127);
    int dims[2]={rows,depth}; RuntimeShape s(2,dims);
    int mis = kind==3 ? 1:0;
    reference_ops::Softmax(sp,s,in.data()+mis,s,out.data()+mis);
    emit(out.data(),out.size());
  }
  // Mean over the last axis
  for(int depth:{512,125,128,17,16,9}) for(int it=0;it<6;++it){
    const int rows=50; std::vector<int8_t> in(rows*depth+8); for(auto&v:in)v=it==5?127:R(-128,127);
    std::vector<int8_t> out(rows+8,0x55); int in_dims[3]={2,25,depth}, out_dims[3]={2,25,1}; int axis[1]={2};
    std::vector<int> ti(8), ra(8); std::vector<int32_t> ts(rows);
    reference_ops::QuantizedMeanOrSum<int8_t,int32_t>(in.data()+(it%4),R(-20,20),0.05f,in_dims,3,out.data(),R(-20,20),0.03f,out_dims,3,axis,1,true,ti.data(),ra.data(),ts.data(),false);
    emit(out.data(),out.size()); emit(ts.data(),ts.size()*4);
  }
  fclose(f);
  fprintf(stderr,"done\n");
}
