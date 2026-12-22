"""After verify.kernels(3) on Mac, run from the repository root."""
import sys, subprocess, hashlib, argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import verify as v
parser=argparse.ArgumentParser()
parser.add_argument('--all',action='store_true',help='emit every tested pair for RTL simulation')
parser.add_argument('--embed',action='store_true',help='also cover the input normalization')
args=parser.parse_args()
full=args.all
v.check_inputs()
d=v.BUILD/('v4'+('-embed' if args.embed else '')+('-all' if full else ''))
d.mkdir(exist_ok=True)
objects=sorted((v.BUILD/'common').glob('*.o'))
assert objects
# Run existing real-kernel pair and mean checks up through AllocateTensors.
base=(v.HERE/'norm_test.cc').read_text()
prefix=base.split('  int classes = 0;')[0]
assert 'tested == (16 + attention::kEmbeddingChains) * 11' in prefix and prefix!=base
source=d/'pairs.cc'
# Enable the extra chain only inside the harness. The resolver must keep
# the unwrapped registrations so the references execute the generic kernels.
source.write_text(f'#define ATTENTION_EMBED {int(args.embed)}\n'+prefix+'\n#include "pairs.inc"\n')
for cfu in (1,0):
    exe=d/f'pairs{cfu}'
    subprocess.run([*v.CXX,*v.FLAGS,f'-DMODEL_SIZE={v.MODEL.stat().st_size}',
                    '-DATTENTION_TABLE=1',f'-DATTENTION_CFU={cfu}',
                    '-DATTENTION_VECTOR_TEST=1',f'-DFULL_VECTOR_SET={int(full)}',
                    '-I'+str(Path(__file__).resolve().parent),
                    v.SW/'project/tflm_ops.cc',source,*objects,'-o',exe],check=True)
    vec=d/'vectors.txt'
    subprocess.run([exe,v.MODEL],cwd=d,check=True)
print('vectors',len(vec.read_text().splitlines()),hashlib.sha256(vec.read_bytes()).hexdigest())
