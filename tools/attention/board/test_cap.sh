#!/bin/bash
set -eu
# Run on the Mac after experiments.py has prepared model_data.h.
cd tools/attention
python3 -B - <<'PY'
import tempfile
from pathlib import Path
import subprocess
import verify as v
with tempfile.TemporaryDirectory() as directory:
    exe = Path(directory)/'cap_test'
    subprocess.run([*v.CXX,*v.FLAGS,'-fsanitize=address,undefined','-fno-sanitize-recover=all',
        '-DATTENTION_AUDIT=1','-DATTENTION_LUT=1','-DATTENTION_LAYOUT=1',
        v.HERE/'board/cap_test.cc','-o',exe],check=True)
    subprocess.run([exe],check=True)
PY
