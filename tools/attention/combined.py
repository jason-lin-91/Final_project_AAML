"""Check the Non-GEMM base, integrated control and input fusion on the Mac.

Run python3 -B tools/attention/combined.py --out Platform/build/check-1
from the repository root. Each run rebuilds all kernel objects. No board use.
"""
import argparse
import json
from pathlib import Path
import re
import subprocess
import tempfile

from v4 import mac_verify as mac

v, exp = mac.v, mac.exp
TEAM = 'd362173806efd727d628664b0cc18f5f4861b2f0'


def check_patches(objects):
    def git(*args):
        return subprocess.check_output(['git', *args], cwd=v.ROOT, text=True)
    paths = git('diff', '--name-only', v.BASE, TEAM, '--', 'Platform/sw/tflm_patches').splitlines()
    deps = '\n'.join(o.with_suffix('.d').read_text() for o in objects)
    v.check(len(paths) == 8, 'unexpected peer patch list')
    for name in paths:
        v.check(name in deps and git('hash-object', name) == git('rev-parse', TEAM + ':' + name),
                'missing or different peer kernel ' + name)
    return paths


def isa_build(tmp, out, cfg, audit, log):
    # Exercise the real npu_gemm command packing on a 64-bit host. Only the
    # local header copy retains full pointer width. Never link this to RV32.
    isa = (v.SW / 'app/npu_isa.h').read_text()
    cast = '(uint32_t)(uintptr_t)'
    v.check(isa.count(cast) == 4, 'unexpected address fields')
    (tmp / 'npu_isa.h').write_text(isa.replace(cast, '(uintptr_t)'))
    objects = [p for p in mac.COMMON if not p.name.endswith(
        ('-batch_matmul.o', '-fully_connected.o', '-software_cfu.o'))]
    v.check(len(objects) == 148, 'unexpected kernel list')
    sources = [mac.PROJECT / name for name in (
        'tflm_ops.cc', 'attention.cc', 'attention_lut.cc', 'attention_layout.cc', 'attention_norm.cc')]
    sources += [tmp / 'audit_v4.cc' if audit else v.HERE / 'runner.cc', v.HERE / 'profile/host.cc',
                v.PATCH / 'tensorflow/lite/micro/kernels/batch_matmul.cc',
                v.T / 'tensorflow/lite/micro/kernels/fully_connected.cc']
    flags = [x for x in v.FLAGS if x not in ('-DUSE_NPU=0', '-DCFU_SOFTWARE_DEFINED')]
    v.run([*v.CXX, '-I' + str(tmp), *flags, '-DUSE_NPU=1', '-DATTENTION_ISA_TEST=1',
           f'-DATTENTION_AUDIT={int(audit)}', f'-DMODEL_SIZE={v.MODEL.stat().st_size}',
           *['-DATTENTION_' + x + '=1' for x in cfg], *sources, *objects, '-o', out], log)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--jobs', type=int, default=4)
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(exist_ok=False, parents=True)
    v.check_inputs()
    v.FLAGS.append('-MMD')
    mac.COMMON = v.kernels(args.jobs)
    v.FLAGS.pop()
    v.check(len(mac.COMMON) == 151, 'unexpected object count')
    summary = dict(peer=TEAM, patches=check_patches(mac.COMMON), trace_sha256=exp.TRACE_HASH,
                   gemm_cap_bytes=262144, results={})

    def run(label, *cmd):
        with (out / (label + '.log')).open('w') as log:
            return v.run(cmd, log)

    summary['compiler'] = run('compiler', 'c++', '--version').splitlines()[0]
    summary['host'] = run('platform', 'uname', '-sm').strip()
    with tempfile.TemporaryDirectory(dir=v.BUILD) as folder, (out / 'build.log').open('w') as log:
        tmp = Path(folder)
        trace = tmp / 'peer.trace'
        mac.audit_overlay(tmp / 'audit_v4.cc')
        # An unaccelerated project resolver with the peer kernels must reproduce
        # the pre-existing original-model digest before we use it as a reference.
        mac.build(tmp / 'peer', mac.PROJECT, (), True, log)
        ref = run('peer', tmp / 'peer', v.MODEL, trace, 'record', 25, -1)
        v.check(v.digest(trace) == exp.TRACE_HASH, 'peer output differs from original trace')
        scores = mac.outputs(ref, 1)
        summary['results']['peer'] = exp.verify_trace(ref, ())
        print('Peer kernels reproduce the pinned 25 x 358 trace', flush=True)
        for embed in (0, 1):
            name = 'embed' if embed else 'control'
            cfg = mac.VARIANTS['cfu'] + (('EMBED',) if embed else ())
            isa_build(tmp, tmp / 'runner', cfg, False, log)
            body = run(name + '-runner', tmp / 'runner', v.MODEL)
            v.check(mac.outputs(body, 2) == scores * 2, name + ' repeated runner scores')
            v.check(re.findall(r'^ROUND (\d+)$', body, re.M) == ['1', '2'], 'round numbers')
            v.check([p.count('GEMM_CMD ') for p in body.split('ROUND ')[1:]] == [350, 350],
                    'GEMM command count')
            print(name, 'runner 2 x 5 PASS', flush=True)

            def audit(label, binary, mode='compare', cases=25, poison=-1, isa=False):
                raw = run(name + '-' + label, tmp / binary, v.MODEL, trace, mode, cases, poison)
                active = mode == 'compare'
                data = exp.verify_trace(raw, cfg if active else (), cases)
                v.check(mac.outputs(raw, 1) == scores, label + ' checker')
                v.check(data['live'] == (11086301 if active else 21907421), label + ' bytes')
                v.check(raw.count(' poison=' + str(poison) + '\n') == cases, label + ' poison')
                v.check(raw.count('GEMM_CMD ') == (cases * 70 if isa else 0), label + ' commands')
                v.check('runtime error:' not in raw, label + ' sanitizer')
                counts = re.findall(r'^NORM_PATH sample=(\d+) table=(\d+) cfu=(\d+)$', raw, re.M)
                v.check(counts == [(str(i), '0', str((i+1)*(14+embed) if active else 0))
                                   for i in range(cases)], label + ' dispatch')
                return data

            isa_build(tmp, tmp / 'isa', cfg, True, log)
            data = audit('isa', 'isa', isa=True)
            print(name, '25 x 358 PASS, internal bytes/sample', data['internal'], flush=True)
            mac.build(tmp / 'audit', mac.PROJECT, cfg, True, log)
            for poison in (51, 204):
                v.check(audit(f'poison-{poison:02x}', 'audit', poison=poison) == data,
                        'dispatch differs under poison')
            audit('drift', 'audit', mode='drift', cases=5)
            mac.build(tmp / 'san', mac.PROJECT, cfg, True, log, sanitize=True)
            audit('san', 'san', cases=5, poison=51)
            summary['results'][name] = dict(options=cfg, runner_rounds=2, gemm_per_round=350,
                isa_audit=data, poison_25=[51,204], drift=5, project_asan_ubsan=5)
            print(name, '2 x 25 poison, 5 guard, 5 ASan/UBSan PASS', flush=True)
        v.check(v.digest(trace) == exp.TRACE_HASH, 'reference changed')
    v.check_inputs()
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')


if __name__ == '__main__':
    main()
