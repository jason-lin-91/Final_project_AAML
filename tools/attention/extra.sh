#!/bin/bash
# Run from the repository root after experiments.py builds v1 objects.
set -eu
cd tools/attention
python3 -B - <<'PY'
import verify as v
obj = sorted((v.BUILD/'common').glob('*.o'))
v.check_inputs()
v.check(obj, "run experiments.py first")
work = v.BUILD/'v2'
work.mkdir(exist_ok=True)
with (work/'extra-build.log').open('w') as log:
    for name, units in [('closure', []), ('norm_test', [v.SW/'project/tflm_ops.cc', *obj])]:
        exe = work/name
        v.run([*v.CXX, *v.FLAGS, f'-DMODEL_SIZE={v.MODEL.stat().st_size}',
               v.HERE/(name+'.cc'), *units, '-o', exe], log)
        with (work/(name+'.log')).open('w') as out:
            body = v.run([exe, v.MODEL], out)
            print(body, flush=True)
            v.check('PASS' in body, name)
PY
