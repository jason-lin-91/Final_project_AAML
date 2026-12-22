"""Check current defaults, then replay the archived dry-run at its source revision."""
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


HISTORICAL = 'da7d5e27ef7911775d00005934ba75343070f895'


def check_defaults(manifest, measured, raw, current):
    check(len(manifest) == 880, 'Unexpected number of board inputs')
    check(hashlib.sha256(measured).hexdigest() == manifest[PROJECT], 'Measured config drift')
    if current:
        tracked = subprocess.check_output(
            ['git', 'ls-files', 'Platform', 'tflite-micro', 'tools/attention/inputs.sha256'],
            cwd=ROOT, text=True).splitlines()
        check(set(tracked) == set(manifest), 'Build input set changed')
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp).resolve()
        # Copy only the build inputs, including the original course runner.
        for name, h in manifest.items():
            check(not Path(name).is_absolute() and '..' not in Path(name).parts, name)
            path = d/name
            data = (ROOT/name).read_bytes()
            if current:
                check(hashlib.sha256(data).hexdigest() == CHANGES.get(name, h),
                      'Changed source '+name)
            elif name == PROJECT or hashlib.sha256(data).hexdigest() != h:
                data = subprocess.check_output(['git','show',HISTORICAL+':'+name],cwd=ROOT)
                if name != PROJECT:
                    check(hashlib.sha256(data).hexdigest() == h, 'Historical drift '+name)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        print('Verified 880 build inputs for', 'current tree' if current else HISTORICAL)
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
        if current:
            prefix = '-ffile-prefix-map=' + str(d/'Platform') + '=Platform'
            check(all(prefix in line.split() for line in units), 'Missing path mapping')
            pair = ('ATTENTION_OVERLAP', 'ATTENTION_NORM_STATS')
            for key in pair:
                check(all('-D'+key+'=1' in line.split() for line in units
                          if ' -c project/' in line), 'V6 default '+key)
            for i, j in ((0, 0), (1, 0), (0, 1), (1, 1)):
                flags = [f'{k}={v}' for k, v in zip(pair, (i, j))]
                expected = list(default)
                for k, flag in zip(pair, flags):
                    expected = [s.replace('-D'+k+'=1', '-D'+flag) for s in expected]
                if not i:
                    # Keep the exact measured V6 off command lines, including
                    # undefined (zero) kernel macros. Only app builds use =0.
                    expected = [s.replace(' -DATTENTION_OVERLAP=0', '')
                                if '/build/sw/src/' in s and ' -c ' in s
                                and '-DATTENTION_FIXED=1' not in s else s for s in expected]
                actual = commands(d, *flags)
                if not i:
                    now = (d/PROJECT).read_bytes()
                    (d/PROJECT).write_bytes(subprocess.check_output(
                        ['git','show','14362fbfd57bfc6a80af67476538ec0e309c703d:'+PROJECT],cwd=ROOT))
                    check(actual == commands(d, *flags), 'V6 measured off build changed')
                    (d/PROJECT).write_bytes(now)
                check(actual == expected, 'V6 option drift '+str(flags))
                for kernel in ('fully_connected', 'batch_matmul'):
                    rows = [s for s in actual if '/kernels/'+kernel+'.cc ' in s and ' -c ' in s]
                    check(len(rows) == 1, 'kernel missing ' + kernel)
                    opts = [x for x in rows[0].split() if x.startswith('-DATTENTION_OVERLAP=')]
                    check(opts == (['-D'+flags[0]] if i else []), 'kernel option drift '+str((kernel, opts, flags)))
            print('Verified FC and BMM object flags for every V6 setting.')
            print('Current defaults PASS: V5 + V6 overrides, 171 compilations and path mapping.')
            return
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


# Pin the changed inputs independently. Never overwrite the old measurement manifest.
CHANGES = {name: h for h,name in (line.split('  ',1) for line in
           (Path(__file__).with_name('reviewed.sha256')).read_text().splitlines())}

CHANGES.update({name: h for h,name in (line.split('  ',1) for line in
                (ROOT/'tools/attention/v6/inputs.sha256').read_text().splitlines())})


def main():
    with tarfile.open(EVIDENCE/'review.tar.gz') as review:
        measured = review.extractfile('pair/source/'+PROJECT).read()
        lines = review.extractfile('pair/both/source.sha256').read().decode().splitlines()
        archive = review.extractfile('pair/both/raw-board.tar.gz').read()
        with tarfile.open(fileobj=io.BytesIO(archive)) as board:
            raw = board.extractfile('build.log').read().decode()
    manifest = {name: h for h, name in (line.split('  ', 1) for line in lines)}
    check_defaults(manifest, measured, raw, current=True)
    check_defaults(manifest, measured, raw, current=False)


if __name__ == '__main__':
    main()
