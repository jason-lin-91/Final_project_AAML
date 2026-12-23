"""Exercise FC and BatchMatMul status handling on a host, without a board."""
from pathlib import Path
import subprocess
import tempfile

here = Path(__file__).resolve().parent
root = here.parents[2]
sw = root / 'Platform/sw'
t = root / 'tflite-micro'
includes = [sw / 'tflm_patches', sw / 'app', t, t / 'third_party/gemmlowp',
            t / 'third_party/flatbuffers/include', t / 'third_party/ruy']
with tempfile.TemporaryDirectory() as name:
    tmp = Path(name)
    # Keep full host addresses, as in combined.py. No other ISA edits.
    isa = (sw / 'app/npu_isa.h').read_text()
    cast = '(uint32_t)(uintptr_t)'
    if isa.count(cast) != 4:
        raise ValueError('unexpected address fields')
    (tmp / 'npu_isa.h').write_text(isa.replace(cast, '(uintptr_t)'))
    test = tmp / 'gemm_status'
    subprocess.run(['c++', '-std=c++11', '-O2', '-fno-rtti', '-fno-exceptions',
                    '-fsanitize=address,undefined', '-fno-sanitize-recover=all',
                    '-DUSE_NPU=1', *['-I' + str(p) for p in [tmp, *includes]],
                    here / 'guards/gemm_status.cc', '-o', test], check=True)
    subprocess.run([test], check=True)
    for kernel in ['fc', 'bmm']:
        result = subprocess.run([test, kernel], text=True, stdout=subprocess.PIPE)
        if result.returncode != 73 or 'NPU ERROR: BUSY after WAIT' not in result.stdout:
            raise RuntimeError(f'{kernel} did not halt safely: {result}')
    print('PASS FC and BMM halt on BUSY after WAIT instead of racing the DMA')
