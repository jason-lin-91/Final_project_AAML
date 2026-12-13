// Standalone proof for the pinned model. Run after capture.py via proof.sh.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <sstream>
#include <string>
#include <vector>
#include "tensorflow/lite/schema/schema_generated.h"
#include "tensorflow/lite/kernels/internal/reference/integer_ops/mul.h"
#include "tensorflow/lite/kernels/internal/reference/batch_matmul.h"
#include "tensorflow/lite/kernels/internal/reference/strided_slice.h"
using namespace tflite;
using namespace std;
struct Q {
  int a,b,y,m,s,lo,hi;
};
istream& operator>>(istream& in,Q& q) {
  return in>>q.a>>q.b>>q.y>>q.m>>q.s>>q.lo>>q.hi;
}
const Model* m;
const SubGraph* g;
auto op(int n) {return g->operators()->Get(n);}
auto in(int n,int k=0) {return op(n)->inputs()->Get(k);}
auto out(int n) {assert(op(n)->outputs()->size()==1);return op(n)->outputs()->Get(0);}
auto ten(int i) {return g->tensors()->Get(i);}
auto bytes(int i) {return m->buffers()->Get(ten(i)->buffer())->data();}
auto kind(int i) {
  auto c=m->operator_codes()->Get(op(i)->opcode_index());
  return BuiltinOperator(max(int(c->builtin_code()),int(c->deprecated_builtin_code())));
}
vector<int> shape(int i) {auto d=ten(i)->shape(); return {d->begin(),d->end()};}
int size_of(int i) {int n=1; for(int x:shape(i)) {assert(x>0);n*=x;} return n;}
int zp(int i) {
  auto t=ten(i); assert(t->type()==TensorType_INT8 && t->quantization()->zero_point()->size()==1);
  return t->quantization()->zero_point()->Get(0);
}
int c32(int id,int j) {
  assert(ten(id)->type()==TensorType_INT32 && bytes(id) && int(bytes(id)->size())==size_of(id)*4 && j<size_of(id));
  return flatbuffers::ReadScalar<int32_t>(bytes(id)->data()+4*j);
}
void check_q(int i,const Q& q) {
  assert(q.a==zp(in(i,0)) && q.b==zp(in(i,1)) && q.y==zp(out(i)));
  assert(q.lo==-128 && q.hi==127 && q.m>0 && q.s>=-31 && q.s<=0);
}
int bmm(int qbyte,int kbyte,const Q& q) {
  FullyConnectedParams p={};
  p.input_offset=-q.a; p.weights_offset=-q.b; p.output_offset=q.y;
  p.output_multiplier=q.m; p.output_shift=q.s;
  p.quantized_activation_min=q.lo; p.quantized_activation_max=q.hi;
  int8_t Qrow[64],Krow[64],r;
  fill_n(Qrow,64,qbyte); fill_n(Krow,64,kbyte);
  const int kd[]={1,1,1,64},qd[]={1,1,64,1},yd[]={1,1,1,1};
  reference_ops::BatchMatMul<int8_t,int32_t>(p,RuntimeShape(4,kd),Krow,RuntimeShape(4,qd),Qrow,RuntimeShape(4,yd),&r);
  return r;
}
int main(int argc,char** argv) {
  assert(argc==5);
  ifstream file(argv[1],ios::binary); vector<uint8_t> data((istreambuf_iterator<char>(file)), {});
  flatbuffers::Verifier verifier(data.data(),data.size()); assert(VerifyModelBuffer(verifier));
  m=GetModel(data.data()); assert(m->subgraphs()->size()==1); g=m->subgraphs()->Get(0);
  assert(g->operators()->size()==358 && g->outputs()->size()==1 && g->outputs()->Get(0)==out(357));
  map<int,Q> mul,bm;
  StridedSliceParams s={};
  int slices=0;
  ifstream info(argv[2]);
  for(string line;getline(info,line);) {
    istringstream r(line); string name; r>>name;
    int id,i; Q q;
    if(name=="MUL") {assert(r>>i>>id>>q);assert(out(i)==id && !mul.count(i));mul[i]=q;}
    if(name=="BMM_T") {assert(r>>id>>q);assert(!bm.count(id));bm[id]=q;}
    if(name=="SLICE") {
      ++slices;
      assert(r>>s.begin_mask>>s.end_mask>>s.shrink_axis_mask>>s.new_axis_mask>>s.ellipsis_mask);
      for(int j=0;j<3;++j) assert(r>>s.start_indices[j]);
      for(int j=0;j<3;++j) assert(r>>s.stop_indices[j]);
      for(int j=0;j<3;++j) assert(r>>s.strides[j]);
      s.start_indices_count=s.stop_indices_count=s.strides_count=3;
    }
  }
  assert(mul.size()==8 && bm.size()==16 && slices==1);
  map<int,vector<int>> users;
  for(int i=0;i<358;++i) for(int id:*op(i)->inputs()) if(id>=0) users[id].push_back(i);
  array<int,358> check;
  for(int i=0;i<358;++i) check[i]=size_of(out(i))*(i<2||i==357?4:1);
  ofstream lut(argv[3]); lut<<"layer,mul,bmm_int8,mul_int8\n";
  for(int l=0;l<8;++l) {
    const int i=24+42*l;
    assert(kind(i)==BuiltinOperator_MUL && kind(i-1)==BuiltinOperator_BATCH_MATMUL);
    const auto& q=mul.at(i); const auto& b=bm.at(out(i-1));
    check_q(i,q); check_q(i-1,b);
    assert(in(i)==out(i-1) && in(i,1)==138 && shape(138).empty() && bytes(138)->size()==1);
    assert(!ten(138)->is_variable() && bytes(138)->Get(0)==127);
    assert(shape(out(i))==vector<int>({1,8,125,125}) && shape(in(i))==shape(out(i)));
    auto opts=op(i-1)->builtin_options_as_BatchMatMulOptions();
    assert(opts && !opts->adj_x() && opts->adj_y());
    for(int j=0;j<2;++j) assert(shape(in(i-1,j))==vector<int>({1,8,125,64}));
    // Prove no external observer before the MUL. 17 is K and 20 is Q.
    for(int j=i-7;j<i;++j) {
      int next=(j==i-5 ? i-1 : j+1);
      assert(users[out(j)]==vector<int>({next}));
      if(j<i-1) assert(kind(j)==(j==i-7||j==i-4 ? BuiltinOperator_FULLY_CONNECTED:
                         j==i-6||j==i-3 ? BuiltinOperator_RESHAPE:BuiltinOperator_TRANSPOSE));
    }
    assert(in(i-1,0)==out(i-2) && in(i-1,1)==out(i-5));
    ArithmeticParams p={};
    p.input1_offset=-q.a;p.input2_offset=-q.b;p.output_offset=q.y;
    p.output_multiplier=q.m;p.output_shift=q.s;
    p.quantized_activation_min=q.lo;p.quantized_activation_max=q.hi;
    int8_t x[256],y[256],rhs=static_cast<int8_t>(bytes(138)->Get(0));
    const int dims[]={1,1,1,256};
    for(int a=0;a<256;++a)x[a]=a-128;
    reference_integer_ops::BroadcastMul4DSlow(p,RuntimeShape(4,dims),x,RuntimeShape(),&rhs,RuntimeShape(4,dims),y);
    cout<<"L="<<l<<" MUL="<<i<<" Prepare za="<<q.a<<" zb="<<q.b<<" zy="<<q.y<<" multiplier="<<q.m<<" shift="<<q.s<<" actual_RHS="<<int(rhs)<<" runs=";
    for(int a=0;a<256;) {
      int end=a+1;
      while(end<256&&y[a]==y[end])++end;
      cout<<"["<<a-128<<","<<end-129<<"]->"<<int(y[a])<<" ";
      for(int t=a;t<end;++t) lut<<l<<","<<i<<","<<t-128<<","<<int(y[t])<<"\n";
      a=end;
    }
    const bool constant=all_of(y,y+256,[&](int8_t v){return v==y[0];});
    if(constant) {
      for(int j=i-7;j<i;++j)check[j]=0;
      cout<<"PROVED";
    } else {
      int a=bmm(127,-128,b),c=bmm(b.a,b.b,b); assert(y[a+128]!=y[c+128]);
      cout<<"UNPROVED; BMM witness Q[:]=127,K[:]=-128 -> "<<a<<" -> "<<int(y[a+128])
          <<" vs Q[:]="<<b.a<<",K[:]="<<b.b<<" -> "<<c<<" -> "<<int(y[c+128]);
    }
    cout<<"\n";
  }
  assert(kind(353)==BuiltinOperator_STRIDED_SLICE && in(353)==out(352));
  assert(shape(in(353))==vector<int>({1,125,512}) && shape(out(353))==vector<int>({1,512}));
  auto opts=op(353)->builtin_options_as_StridedSliceOptions();
  assert(opts && s.begin_mask==opts->begin_mask() && s.end_mask==opts->end_mask() &&
         s.shrink_axis_mask==opts->shrink_axis_mask() && !s.new_axis_mask && !s.ellipsis_mask);
  for(int j=0;j<3;++j) {
    assert(s.start_indices[j]==c32(in(353,1),j) && s.stop_indices[j]==c32(in(353,2),j) && s.strides[j]==c32(in(353,3),j));
  }
  // Feed source element indices to the actual template. This proves exactly
  // which elements are copied, without depending on the values of a sample.
  vector<int32_t> index(125*512),picked(512);
  for(int j=0;j<125*512;++j)index[j]=j;
  const int xdim[]={1,125,512},ydim[]={1,512};
  reference_ops::StridedSlice(s,RuntimeShape(3,xdim),index.data(),RuntimeShape(2,ydim),picked.data());
  assert(equal(picked.begin(),picked.end(),index.begin()));
  cout<<"SLICE 353 pulls source indices [0,511], row 0 only\n";
  for(int i=328;i<=352;++i) {
    const int id=out(i);
    assert(ten(id)->type()==TensorType_INT8 && !users[id].empty());
    assert(!bytes(id) && !ten(id)->is_variable());
    assert(shape(id)==vector<int>({125,512}) || shape(id)==vector<int>({1,125,512}) ||
           shape(id)==vector<int>({1,125,2048}) || shape(id)==vector<int>({1,125,1}));
    for(int t:users[id]) assert(i<t && t<=353);
    const int width=size_of(id)/125;
    switch(kind(i)) {
      case BuiltinOperator_MEAN:
        assert(c32(in(i,1),0)==2 && size_of(in(i,1))==1 && shape(in(i))==vector<int>({1,125,512}) && width==1);
        break;
      case BuiltinOperator_FULLY_CONNECTED:
        assert((i==328||i==340||i==341) && bytes(in(i,1)) && bytes(in(i,2)) &&
               shape(in(i,1))==vector<int>({width,size_of(in(i))/125}));
        break;
      case BuiltinOperator_ADD:case BuiltinOperator_SUB:case BuiltinOperator_SQUARED_DIFFERENCE:
      case BuiltinOperator_MUL:case BuiltinOperator_RSQRT:
        for(int input:*op(i)->inputs()) {
          if(bytes(input)) {assert(size_of(input)==1||size_of(input)==width);continue;}
          auto d=shape(input);assert(d.size()>=2 && d[d.size()-2]==125 && (d.back()==1||d.back()==width));
        }
        break;
      default:assert(false);
    }
    check[i]=width;
    cout<<"ROW "<<i<<" "<<EnumNameBuiltinOperator(kind(i))<<" users=";
    for(auto u:users[id])cout<<u<<",";
    cout<<" bytes=[0,"<<width<<") of "<<size_of(id)<<"\n";
  }
  ofstream mask(argv[4]);mask<<"op,kind,tensor,total_bytes,compare_prefix_bytes\n";
  int full=0,ignored=0,partial=0;int64_t total=0,live=0;
  for(int i=0;i<358;++i) {
    auto type=ten(out(i))->type();assert(type==TensorType_INT8||type==TensorType_INT32||type==TensorType_FLOAT32);
    const int n=size_of(out(i))*(type==TensorType_INT8?1:4);
    mask<<i<<","<<EnumNameBuiltinOperator(kind(i))<<","<<out(i)<<","<<n<<","<<check[i]<<"\n";
    if(!check[i])++ignored;else if(check[i]==n)++full;else{assert(i>=328&&i<=352&&check[i]*125==n); ++partial;}
    total+=n; live+=check[i];
  }
  cout<<"Per sample (poison both): full="<<full<<" ignored="<<ignored<<" partial="<<partial<<" checked="<<live<<" bytes total="<<total<<"\n";
}
