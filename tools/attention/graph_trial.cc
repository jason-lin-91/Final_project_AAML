// Diagnostic only. Unpack the pinned model into a temporary object, remove
// six constant score paths and repack in RAM. There is no model writer.
// The independent arithmetic and consumer proof is in proof.cc.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <memory>
#include <vector>

#include "model_io.h"
#include "tensorflow/lite/micro/memory_helpers.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tflm_ops.h"

#if USE_NPU || ATTENTION_FIXED || ATTENTION_LUT || ATTENTION_TAIL
#error "graph_trial requires unmodified host kernels"
#endif

void reset_profile_state();
void print_profile_summary();

namespace {
using namespace tflite;
using Clock = std::chrono::steady_clock;
using Kernel = TfLiteStatus (*)(TfLiteContext*, TfLiteNode*);
constexpr int kProbBytes = 8*125*125;
constexpr int kOriginal = 358, kRetained = kOriginal-6*11;
constexpr int kLayers[] = {0,2,3,5,6,7};
alignas(16) uint8_t arena[TENSOR_ARENA_SIZE];
std::vector<int> old_ops, new_ids;
int sample, cursor, constant_count;
size_t checked;
FILE* trace;

void require(bool ok, const char* why) {
  if (ok) return;
  std::fprintf(stderr,"GRAPH_ERROR sample=%d source_op=%d %s\n",sample,cursor,why);
  std::exit(2);
}

int local(int i) {
  for (int l : kLayers) {
    const int op = i-42*l;
    if (op >= 17 && op <= 27) return op;
  }
  return -1;
}

// Preserve the buffer 0 sentinel. Reject unanticipated references to removed
// tensors, including hidden references through model signatures.
int remap(const std::vector<int>& map, int id) {
  require(id >= 0 && size_t(id) < map.size() && map[id] >= 0, "unmapped id");
  return map[id];
}

void rewrite(ModelT& m) {
  auto& g = *m.subgraphs.at(0);
  require(m.subgraphs.size()==1 && g.operators.size()==kOriginal && g.tensors.size()==508,
          "unexpected graph");
  std::vector<bool> erase(g.tensors.size(),false);
  std::vector<bool> unused(m.buffers.size(),false);
  size_t weight_bytes=0, bias_bytes=0;
  const int shared = int(m.buffers.size());
  m.buffers.emplace_back(new BufferT);
  // Pinned valid 0/1 mask, all 256 score bytes -> one logit. The original
  // 125-wide integer Softmax yields -126 with zero point -128 (proof.cc).
  m.buffers.back()->data.assign(kProbBytes, uint8_t(-126));
  unused.push_back(false);
  std::vector<std::unique_ptr<OperatorT>> retained;
  for (int i=0; i<kOriginal; ++i) {
    auto& op = *g.operators[i];
    require(op.outputs.size()==1 && op.outputs[0]==i+150, "unexpected tensor numbering");
    const int k = local(i);
    if (k<0) {
      old_ops.push_back(i);
      retained.emplace_back(std::move(g.operators[i]));
      continue;
    }
    if (k==17 || k==20) {
      for (int j : {1,2}) {
        const int id = op.inputs.at(j);
        const auto buffer = g.tensors.at(id)->buffer;
        require(buffer && !unused.at(buffer) && !erase.at(id), "aliased parameter");
        erase[id] = unused[buffer] = true;
        (j==1 ? weight_bytes : bias_bytes) += m.buffers.at(buffer)->data.size();
      }
    }
    if (k == 27) {
      auto& p = *g.tensors.at(op.outputs[0]);
      require(p.type==TensorType_INT8 && p.shape==std::vector<int32_t>({1,8,125,125}) &&
              p.quantization && p.quantization->zero_point==std::vector<int64_t>({-128}) &&
              !p.is_variable && m.buffers.at(p.buffer)->data.empty(), "probability tensor");
      p.buffer = shared;
    } else {
      erase[op.outputs[0]] = true;
    }
  }
  require(weight_bytes==3145728 && bias_bytes==24576 && retained.size()==kRetained, "budget");
  g.operators.swap(retained);
  // Compact the tensor list and physically remove the 24 isolated parameter
  // buffers. Preserve nested metadata, signatures and original quantization.
  new_ids.assign(erase.size(), -1);
  std::vector<int> buffer_map(unused.size(), -1);
  std::vector<std::unique_ptr<BufferT>> buffers;
  for (size_t i=0; i<unused.size(); ++i) if (!unused[i]) {
    buffer_map[i] = int(buffers.size());
    buffers.emplace_back(std::move(m.buffers[i]));
  }
  m.buffers.swap(buffers);
  std::vector<std::unique_ptr<TensorT>> tensors;
  for (size_t i=0; i<erase.size(); ++i) if (!erase[i]) {
    new_ids[i] = int(tensors.size());
    auto& t = *g.tensors[i];
    t.buffer = remap(buffer_map, t.buffer);
    tensors.emplace_back(std::move(g.tensors[i]));
  }
  g.tensors.swap(tensors);
  for (auto& op : g.operators) {
    for (int& id : op->inputs) if (id != -1) id = remap(new_ids,id);
    for (int& id : op->intermediates) if (id != -1) id = remap(new_ids,id);
    for (int& id : op->outputs) id = remap(new_ids,id);
  }
  for (int& id : g.inputs) id = remap(new_ids,id);
  for (int& id : g.outputs) id = remap(new_ids,id);
  for (auto& sig : m.signature_defs) {
    require(sig->subgraph_index==0,"signature subgraph");
    for (auto& t : sig->inputs) t->tensor_index = remap(new_ids,t->tensor_index);
    for (auto& t : sig->outputs) t->tensor_index = remap(new_ids,t->tensor_index);
  }
  for (auto& md : m.metadata) md->buffer = remap(buffer_map,md->buffer);
  for (int& b : m.metadata_buffer) b = remap(buffer_map,b);
  std::printf("GRAPH operators=%d->%zu tensors=508->%zu parameters_removed=%zu "
              "weight_bytes=%zu bias_bytes=%zu shared_bytes=%d net_payload_removed=%zu\n",
              kOriginal,g.operators.size(),g.tensors.size(),weight_bytes+bias_bytes/4,
              weight_bytes,bias_bytes,kProbBytes,weight_bytes+bias_bytes-kProbBytes);
}

void compare(const void* data, size_t bytes, const char* what) {
  static std::vector<uint8_t> expect;
  expect.resize(bytes);
  require(std::fread(expect.data(),1,bytes,trace)==bytes,"short reference");
  auto* x = static_cast<const uint8_t*>(data);
  if (!std::memcmp(x,expect.data(),bytes)) return;
  size_t j=0;
  while (j<bytes && x[j]==expect[j]) ++j;
  std::fprintf(stderr,"FIRST_DIFF %s byte=%zu expected=%02x actual=%02x\n",
               what,j,expect[j],x[j]);
  require(false,"trace mismatch");
}

// The trace is an oracle only. Consume packets for removed operators, checking
// all six replacement constants as well as retained tensors against their
// original IDs, types, shapes and every output byte.
void consume(TfLiteContext* ctx, int i, bool retained) {
  int32_t meta[6];
  require(std::fread(meta,sizeof meta,1,trace)==1,"read metadata");
  const int id=150+i, rank=meta[4], bytes=meta[5];
  require(meta[0]==sample && meta[1]==i && meta[2]==id && rank>0 && rank<=4 &&
          bytes>0 && size_t(bytes)<=sizeof arena,"reference header");
  if (!retained && local(i)!=27) {
    require(local(i)>=17 && new_ids.at(id)==-1,"unexpected skipped result");
    require(!std::fseek(trace,rank*sizeof(int32_t)+bytes,SEEK_CUR),"skip packet");
    return;
  }
  const auto* t=ctx->GetEvalTensor(ctx,remap(new_ids,id));
  size_t n=0;
  require(t && t->dims && t->dims->size==rank && meta[3]==int(t->type) &&
          TfLiteEvalTensorByteLength(t,&n)==kTfLiteOk && n==size_t(bytes),"metadata");
  compare(t->dims->data,rank*sizeof(int32_t),"shape");
  compare(t->data.raw,n,retained ? "result" : "constant");
  if (retained) checked += n;
  else ++constant_count;
}

Kernel original[BuiltinOperator_MAX+1];
int index_in_graph;
template<int code> TfLiteStatus inspect(TfLiteContext* ctx,TfLiteNode* node) {
  const int i=old_ops.at(index_in_graph++);
  require(node->outputs->size==1 && node->outputs->data[0]==remap(new_ids,150+i),"op order");
  while (cursor<i) {
    consume(ctx,cursor,false);
    ++cursor;
  }
  const auto status=original[code](ctx,node);
  if (status!=kTfLiteOk) return status;
  consume(ctx,cursor,true);
  ++cursor;
  return kTfLiteOk;
}

template<int code> void observe(ProjectOpResolver& r) {
  auto* reg=const_cast<TfLiteRegistration*>(r.FindOp(BuiltinOperator(code)));
  if (reg) {
    original[code]=reg->invoke;
    reg->invoke=inspect<code>;
  }
  observe<code-1>(r);
}
template<> void observe<-1>(ProjectOpResolver&) {}

uint32_t token(uint32_t& s) {
  s ^= s<<13;
  s ^= s>>17;
  s ^= s<<5;
  return 1u+s%30521;
}

void audit(const Model* m) {
  ProjectOpResolver resolver;
  tflm_register_project_ops(&resolver);
  observe<BuiltinOperator_MAX>(resolver);
  MicroInterpreter interpreter(m,resolver,arena,sizeof arena);
  require(interpreter.AllocateTensors()==kTfLiteOk,"allocation");
  auto* mask=interpreter.input(0);
  auto* ids=interpreter.input(1);
  require(mask && ids && mask->bytes==500 && ids->bytes==500,"inputs");
  uint32_t state=0x41414d4c;
  constexpr int lengths[] = {1,2,3,7,8,9,15,16,17,31,32,33,63,64,65,95,96,123,124,125};
  reset_profile_state();
  std::printf("GRAPH arena_used_bytes=%zu\n",interpreter.arena_used_bytes());
  for (sample=0; sample<25; ++sample) {
    index_in_graph=cursor=constant_count=0;
    checked=0;
    if (sample<5) {
      model_io_prepare_input(mask,sample);
      model_io_prepare_input(ids,sample);
    } else {
      for (int j=0; j<125; ++j) {
        const bool active=j<lengths[sample-5];
        mask->data.i32[j]=int(active);
        ids->data.i32[j]=active ? token(state) : 0;
      }
    }
    compare(mask->data.raw,500,"mask");
    compare(ids->data.raw,500,"token ids");
    require(interpreter.Invoke()==kTfLiteOk,"inference");
    if (sample<5) model_io_verify_output(interpreter.output(0),sample);
    require(cursor==kOriginal && index_in_graph==kRetained && constant_count==6,"coverage");
    std::printf("GRAPH_COMPARE sample=%d ops=%d constants=%d bytes=%zu\n",
                sample,index_in_graph,constant_count,checked);
  }
  print_profile_summary();
  require(std::fgetc(trace)==EOF && !std::ferror(trace),"extra trace data");
}

// Separate interpreter, no observer or diagnostics within timed Invoke.
void time_graph(const Model* m, const char* name, int round) {
  ProjectOpResolver resolver;
  tflm_register_project_ops(&resolver);
  MicroInterpreter interpreter(m,resolver,arena,sizeof arena);
  require(interpreter.AllocateTensors()==kTfLiteOk,"timed allocation");
  std::printf("TIME graph=%s arena_used_bytes=%zu\n",name,interpreter.arena_used_bytes());
  reset_profile_state();
  long long sum=0;
  for (sample=0; sample<5; ++sample) {
    model_io_prepare_input(interpreter.input(0),sample);
    model_io_prepare_input(interpreter.input(1),sample);
    const auto start=Clock::now();
    const auto status=interpreter.Invoke();
    const auto us=std::chrono::duration_cast<std::chrono::microseconds>(Clock::now()-start).count();
    require(status==kTfLiteOk,"timed inference");
    sum+=us;
    model_io_verify_output(interpreter.output(0),sample);
    std::printf("TIME graph=%s round=%d sample=%d invoke_us=%lld\n",name,round,sample,(long long)us);
  }
  print_profile_summary();
  std::printf("TIME graph=%s round=%d invoke_sum_us=%lld\n",name,round,sum);
}
}  // namespace

int main(int argc,char** argv) {
  std::setvbuf(stdout,nullptr,_IOLBF,0);
  require(argc==4,"graph_trial MODEL TRACE ROUNDS");
  std::ifstream file(argv[1],std::ios::binary);
  const std::vector<uint8_t> data((std::istreambuf_iterator<char>(file)), {});
  flatbuffers::Verifier input(data.data(),data.size());
  require(tflite::VerifyModelBuffer(input),"source model");
  const auto* source=tflite::GetModel(data.data());
  // This TFLM distribution calls allocator->allocate even when null.
  flatbuffers::DefaultAllocator allocator;
  flatbuffers::FlatBufferBuilder builder(data.size()+65536,&allocator);
  {
    auto object=tflite::UnPackModel(data.data());
    // Repacking alone can alter layout. Report its size separately.
    flatbuffers::FlatBufferBuilder control(data.size()+65536,&allocator);
    tflite::FinishModelBuffer(control,tflite::Model::Pack(control,object.get()));
    rewrite(*object);
    tflite::FinishModelBuffer(builder,tflite::Model::Pack(builder,object.get()));
    std::printf("SERIALIZED original=%zu repack_only=%u pruned=%u net_saved=%zu bytes\n",
                data.size(),control.GetSize(),builder.GetSize(),data.size()-builder.GetSize());
  }
  flatbuffers::Verifier output(builder.GetBufferPointer(),builder.GetSize());
  require(tflite::VerifyModelBuffer(output),"RAM model");
  const auto* candidate=tflite::GetModel(builder.GetBufferPointer());
  trace=std::fopen(argv[2],"rb");
  require(trace,"trace");
  audit(candidate);
  require(!std::fclose(trace),"close trace");
  for (int round=0; round<std::atoi(argv[3]); ++round) {
    if (round%2) time_graph(candidate,"pruned",round);
    time_graph(source,"original",round);
    if (!(round%2)) time_graph(candidate,"pruned",round);
  }
}
