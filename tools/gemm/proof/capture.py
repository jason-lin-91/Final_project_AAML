"""Use isolated 5ace82f objects. Observe successful Prepare in temporary TFLM graph and BMM copies."""
from pathlib import Path
import sys, subprocess, os
from types import SimpleNamespace
D = Path(sys.argv[1]).resolve()
R = Path.cwd().resolve()
D.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(R / 'tools/gemm'))
sys.dont_write_bytecode = True
import pc_suite as pc
pc.CACHE = R/'Platform/build/gemm-proof'
pc.CACHE.mkdir(exist_ok=True)
pc.check_inputs()
original_tree = pc.reference_tree
def isolated_tree():
    root = original_tree()
    # Do not touch tflite-micro. Only modify our private copy of the project's override.
    bmm = root / 'Platform/sw/tflm_patches/tensorflow/lite/micro/kernels/batch_matmul.cc'
    src = bmm.read_text()
    marker = '                          adj_x, adj_y, output_rank, output);'
    assert src.count(marker)==1
    bmm.write_text('#include <cstdio>\n'+src.replace(marker,marker+r"""
  if (status == kTfLiteOk && output->type == kTfLiteInt8) {
    const auto &q = *op_data->quantization;
    std::printf("BMM_T %d %d %d %d %d %d %d %d\n",
        node->outputs->data[0], q.lhs_zero_point, q.rhs_zero_point, q.output_zero_point,
        q.output_multiplier, q.output_shift, q.output_activation_min, q.output_activation_max);
  }"""))
    return root
pc.reference_tree=isolated_tree
orig_instrument = pc.instrument
def instrument(src, target):
    orig_instrument(src, target)
    s=target.read_text()
    marker='      allocator_->FinishPrepareNodeAllocations(/*node_id=*/i);'
    assert s.count(marker)==1
    target.write_text('#include <cstdio>\n#include "tensorflow/lite/micro/kernels/mul.h"\n#include "tensorflow/lite/kernels/internal/types.h"\n'+s.replace(marker, r"""
      if (i>=24 && (i-24)%42==0 && i<=318) {
        const auto& d = *static_cast<const tflite::OpDataMul*>(node->user_data);
        std::printf("MUL %d %d %d %d %d %d %d %d %d\n",int(i),node->outputs->data[0],
            d.input1_zero_point,d.input2_zero_point,d.output_zero_point,d.output_multiplier,
            d.output_shift,d.output_activation_min,d.output_activation_max);
      }
      if (i==353) {
        const auto& s = *static_cast<const tflite::StridedSliceParams*>(node->user_data);
        std::printf("SLICE %d %d %d %d %d %d %d %d %d %d %d %d %d %d\n",
            s.begin_mask,s.end_mask,s.shrink_axis_mask,s.new_axis_mask,s.ellipsis_mask,
            s.start_indices[0],s.start_indices[1],s.start_indices[2],
            s.stop_indices[0],s.stop_indices[1],s.stop_indices[2],
            s.strides[0],s.strides[1],s.strides[2]);
      }
"""+marker))
pc.instrument=instrument
exe,key = pc.build('reference',SimpleNamespace(out=D,jobs=3,sanitize=False))
with (D/'run.log').open('w') as f:
    pc.run_logged([exe,pc.MODEL,pc.CACHE/'reference.trace',D/'profile.csv','reference','5'], f)
log=(D/'run.log').read_text()
assert pc.official_ok(log,5)
print('ORIGINAL PUBLIC CHECKS PASSED',key,pc.digest(exe),pc.digest(pc.CACHE/'reference.trace'))
print('\n'.join(line for line in log.splitlines() if line.startswith(('MUL ', 'BMM_T ', 'SLICE '))))
