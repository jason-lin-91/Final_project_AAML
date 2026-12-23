"""Replay all packed instructions of the first 125-row chain through NPU.v."""
from pathlib import Path
import sys, tempfile, subprocess
here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parents[1]))
from v5 import check as prev

c, m, v = prev.c, prev.m, prev.v
v.check_inputs()
c.check_patches(m.COMMON)
with tempfile.TemporaryDirectory(dir=v.BUILD) as wd:
    tmp = Path(wd).resolve()
    monitor = tmp/'monitor.cc'
    vectors = tmp/'vectors'
    monitor.write_text(r"""
#include <cstdio>
#include <cstdint>
#include <cstdlib>
namespace attention { namespace packed {
void trace(unsigned op, uint32_t a, uint32_t b, uint32_t result) {
  static FILE* f = std::fopen(std::getenv("V6_TRACE"),"w");
  static int starts = 0;
  if (op == 4) ++starts;
  if (starts < 2) std::fprintf(f,"%x %08x %08x %08x\n",op,a,b,result);
}
}}
""")
    v.CXX = [*v.CXX, str(monitor)]
    cfg = prev.base_cfg + ('PACK_SUM','QK','OVERLAP','NORM_STATS','VECTOR_TEST')
    with (tmp/'build.log').open('w') as log:
        c.isa_build(tmp,tmp/'runner',cfg,False,log)
    import os
    log = subprocess.check_output([tmp/'runner', v.MODEL], text=True,
                                  env=dict(os.environ,V6_TRACE=str(vectors)))
    m.outputs(log, 2)
    ops = [int(s.split()[0],16) for s in vectors.read_text().splitlines()]
    v.check(ops.count(14)==125 and ops.count(12)==125*128, 'incomplete chain')
    subprocess.run([sys.executable,'-B',here/'run.py','--vectors',vectors],check=True)
