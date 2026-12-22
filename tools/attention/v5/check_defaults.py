"""Check a fresh snapshot against the measured pair, without using a board."""
from collections import Counter
import hashlib
import io
import os
from pathlib import Path
import subprocess
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[3]
EVIDENCE = ROOT/'tools/attention/evidence/sw-pair'
PROJECT = 'Platform/sw/project.mk'
PAIR = ('ATTENTION_PACK_SUM', 'ATTENTION_QK')


def check(ok, message):
    if not ok:
        raise ValueError(message)


def commands(directory, *args):
    env = {k: os.environ[k] for k in ('PATH', 'HOME', 'TMPDIR') if k in os.environ}
    text = subprocess.check_output(['make', '-n', '-C', 'Platform', 'run', *args],
                                   cwd=directory, env=env, text=True)
    return [line for line in text.splitlines() if line.startswith('riscv64-unknown-elf-')]


def main():
    with tarfile.open(EVIDENCE/'review.tar.gz') as review:
        measured = review.extractfile('pair/source/'+PROJECT).read()
        lines = review.extractfile('pair/both/source.sha256').read().decode().splitlines()
        archive = review.extractfile('pair/both/raw-board.tar.gz').read()
        with tarfile.open(fileobj=io.BytesIO(archive)) as board:
            raw = board.extractfile('build.log').read().decode()
    manifest = {name: h for h, name in (line.split('  ', 1) for line in lines)}
    check(len(manifest) == 880, 'Unexpected number of board inputs')
    check(hashlib.sha256(measured).hexdigest() == manifest[PROJECT], 'Measured config drift')
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp).resolve()
        # Copy only the build inputs, including the original course runner.
        for name, h in manifest.items():
            check(not Path(name).is_absolute() and '..' not in Path(name).parts, name)
            path = d/name
            data = (ROOT/name).read_bytes()
            if name != PROJECT:
                check(hashlib.sha256(data).hexdigest() == h, 'Changed source '+name)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        print('879 build inputs match the board. Comparing the remaining project.mk.')
        subprocess.run(['make','-s','-C','Platform/sw','prepare-src'], cwd=d, check=True)
        default = commands(d)
        units = [s for s in default if ' -c ' in s]
        link = [s for s in default if ' -T runtime/linker.ld ' in s]
        check(len(units) == 171 and len(link) == 1 and len(default) == 173, 'Incomplete build')
        for i, j in ((0, 0), (1, 0), (0, 1), (1, 1)):
            flags = [f'{k}={v}' for k, v in zip(PAIR, (i, j))]
            expected = list(default)
            for k, flag in zip(PAIR, flags):
                expected = [s.replace('-D'+k+'=1', '-D'+flag) for s in expected]
            check(commands(d, *flags) == expected, 'Explicit option drift '+str(flags))
        for name in ['attention', 'attention_layout', 'attention_norm']:
            builds = [s for s in units if ' -c project/'+name+'.cc ' in s]
            check(len(builds) == 1 and all('-D'+k+'=1' in builds[0].split() for k in PAIR),
                  'Default options absent from '+name)
        (d/PROJECT).write_bytes(measured)
        explicit = commands(d, *(k+'=1' for k in PAIR))
        check(default == explicit, 'Default differs from measured explicit pair')
        print('Mac dry-run PASS: 171 compiles, link and objcopy identical to explicit pair.')
        oldroot = next(s.split('=',1)[1] for s in raw.splitlines() if s.startswith('BUILD_DIR='))
        old = [s.replace(oldroot, str(d/'Platform/build/sw')) for s in raw.splitlines()
               if s.startswith('riscv64-unknown-elf-')]
        oldlink = [s for s in old if ' -T runtime/linker.ld ' in s]
        check(len(oldlink) == 1 and Counter(default)-Counter(link) == Counter(old)-Counter(oldlink),
              'Board compiler or objcopy command mismatch')
        def link_parts(cmd):
            args = cmd.split()
            return [s for s in args if not s.endswith('.o')], Counter(s for s in args if s.endswith('.o'))
        check(link_parts(link[0]) == link_parts(oldlink[0]), 'Board link flags or input mismatch')
        print('Board build log PASS: same compile commands, objcopy, link flags and object set.')
        print('Link order identical across hosts:', oldlink == link)
        print('No new firmware or board timing.')


if __name__ == '__main__':
    main()
