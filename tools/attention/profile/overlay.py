"""Export only diagnostic files to a NEW directory; no edits in the checkout."""
from pathlib import Path
import hashlib, subprocess, sys

here = Path(__file__).resolve().parent
root = here.parents[2]
ref = 'baf9cfa80920ec34c610337037b3634b0b1eaeaa'
out = Path(sys.argv[1]).resolve()
out.mkdir()
sw = 'Platform/sw/'
def sha(body):
    return hashlib.sha256(body).hexdigest()
def export(name, body):
    dst = out / sw / name
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(body)
    print(sha(body), ' '+sw+name)
def inject(name, *pairs):
    orig = subprocess.check_output(['git','show',ref+':'+sw+name],cwd=root)
    if orig != (root/sw/name).read_bytes():
        raise ValueError('drift '+name)
    text = orig.decode()
    for old, new in pairs:
        if text.count(old) != 1: raise ValueError((name,old,text.count(old)))
        text = text.replace(old,new)
    export(name, text.encode())

export('project/probe.cc',(here/'probe.cc').read_bytes())
export('app/probe.h',(here/'probe.h').read_bytes())

def include(line):
    return (line,line+'\n#include "probe.h"')
inject('project/tflm_ops.cc',
       ('#include "attention.h"', '#include "attention.h"\nnamespace bprofile { void attach(ProjectOpResolver*); }'),
       ('    attention::install(resolver);\n#endif','    attention::install(resolver);\n#endif\n    bprofile::attach(resolver);'))
inject('project.mk', ('endif\n','endif\n\noverride LDLIBS := -lm -lstdc++ -lc -Wl,--wrap=_Z21print_profile_summaryv\n'))
inject('app/npu_isa.h',include('#include "cfu.h"'),
       ('  cfu_raw_op_hw(NPU_GEMM_FUNCT3, NPU_OP_SET_DIM,',
        '  const uint32_t t0 = bprofile::ticks();\n  cfu_raw_op_hw(NPU_GEMM_FUNCT3, NPU_OP_SET_DIM,'),
       ('''  cfu_raw_op_hw(NPU_GEMM_FUNCT3, NPU_OP_START, 0, 0);
  return cfu_raw_op_hw(NPU_GEMM_FUNCT3, NPU_OP_WAIT, 0, 0);''',
        '''  const uint32_t t1 = bprofile::ticks();
  cfu_raw_op_hw(NPU_GEMM_FUNCT3, NPU_OP_START, 0, 0);
  const uint32_t t2 = bprofile::ticks();
  const uint32_t busy = cfu_raw_op_hw(NPU_GEMM_FUNCT3, NPU_OP_WAIT, 0, 0);
  const uint32_t t3 = bprofile::ticks();
  bprofile::job(M, N, K, ctrl, t1-t0, t2-t1, t3-t2, busy, npu_status());
  return busy;'''))
inject('project/attention_norm.cc',include('#include "attention_norm.h"'),
       ('  const Chain& c = chains[locate(op, step)];',
        '  uint32_t res = 0, var = 0, gain_time = 0, affine = 0;\n  const Chain& c = chains[locate(op, step)];'),
       ('    const int base = row * kWidth;',
        '    const uint32_t t0 = bprofile::ticks();\n    const int base = row * kWidth;'),
       ('    SAVE(1, row, mu);','    SAVE(1, row, mu);\n    const uint32_t t1 = bprofile::ticks();'),
       ('    SAVE(5, row, inv);','    SAVE(5, row, inv);\n    const uint32_t t2 = bprofile::ticks();'),
       ('    for (int i = 0; i < kWidth; ++i) {\n      const auto pair',
        '    const uint32_t t3 = bprofile::ticks();\n    for (int i = 0; i < kWidth; ++i) {\n      const auto pair'),
       ('''      SAVE(9, base + i, offset);
    }
  }
}''', '''      SAVE(9, base + i, offset);
    }
    const uint32_t t4 = bprofile::ticks();
    res += t1-t0;
    var += t2-t1;
    gain_time += t3-t2;
    affine += t4-t3;
  }
  bprofile::add(bprofile::kResidual, res);
  bprofile::add(bprofile::kVariance, var);
  bprofile::add(bprofile::kGain, gain_time);
  bprofile::add(bprofile::kAffine, affine);
}'''))
inject('project/attention.cc',include('#include "attention.h"'),
       ('''      if (status == kTfLiteOk)
        reduce_v(ctx->GetEvalTensor(ctx, id)->data.int8, pools[layer]);''',
        '''      if (status == kTfLiteOk) {
        const uint32_t t = bprofile::ticks();
        reduce_v(ctx->GetEvalTensor(ctx, id)->data.int8, pools[layer]);
        bprofile::add(bprofile::kReduceV, bprofile::ticks()-t);
      }'''))
inject('project/attention_layout.cc',include('#include "attention_layout.h"'),
       ('    // One pass combines','    const uint32_t t = bprofile::ticks();\n    // One pass combines'),
       ('    const int rows = shared[h]', '    bprofile::add(bprofile::kPackV, bprofile::ticks()-t);\n    const int rows = shared[h]'))
inject('tflm_patches/tensorflow/lite/kernels/internal/reference/batch_matmul.h',
       ('          const int8_t* a_src = a_raw;', '          const uint32_t t_in = bprofile::ticks();\n          const int8_t* a_src = a_raw;'),
       ('          npu_gemm(a_src,','          const uint32_t pack_in = bprofile::ticks()-t_in;\n          npu_gemm(a_src,'),
       ('          if (!c_direct) {','          const uint32_t t_out = bprofile::ticks();\n          if (!c_direct) {'),
       ('          continue;\n        }\n#endif','          bprofile::add(bprofile::kBmmRepack, pack_in + (bprofile::ticks()-t_out));\n          continue;\n        }\n#endif'))
