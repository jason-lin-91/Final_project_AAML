"""After combined.py, count the teammate's actual Invoke fast paths on Mac.

This is a separate host diagnostic. Only temporary header copies get probes.
No timer, board code, model bytes or original kernel sources are changed.
"""
import argparse
import collections
import json
from pathlib import Path
import re
import tempfile

from combined import mac, v, exp, check_patches

# Match inside the optimized branch, after all size/rank fallback tests.
SITES = {
    'integer_ops/add.h': ('ADD', '  int32_t lut1[256], lut2[256];', 2),
    'integer_ops/mul.h': ('MUL', '  if (out_size >= kFastLutMinElements) {', 1),
    'integer_ops/fast_sqdiff.h': ('SQUARED_DIFFERENCE', '  int32_t lut1[256], lut2[256];', 1),
    'sub.h': ('SUB', '  int32_t lut1[256], lut2[256];', 1),
    'reduce.h': ('REDUCE', '      for (int r = 0; r < rows; ++r) {', 1),
    'softmax.h': ('SOFTMAX', '  constexpr int kLutSize = 256;', 1),
}


def probe(tmp, log):
    paths = []
    for name, (label, anchor, count) in SITES.items():
        rel = Path('tensorflow/lite/kernels/internal/reference') / name
        orig = v.PATCH / rel
        raw = orig.read_text()
        v.check(raw.count(anchor) == count, 'unexpected patch ' + name)
        target = tmp / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text('void report_peer_hit(const char*);\n' +
                          raw.replace(anchor, f'  ::report_peer_hit("{label}");\n' + anchor))
        paths.append(str(orig))
    # Rebuild the affected translation units only. Keep all common objects intact.
    flags = ['-I' + str(tmp), *v.FLAGS]
    objects = []
    for obj in mac.COMMON:
        deps = obj.with_suffix('.d').read_text()
        if any(p in deps for p in paths):
            src = Path(deps.splitlines()[1].strip().removesuffix(' \\'))
            v.check(src.is_file() and src.suffix == '.cc', 'unexpected dependency ' + str(src))
            obj = tmp / obj.name
            v.run([*v.CXX, *flags, '-c', src, '-o', obj], log)
        objects.append(obj)
    observer = (v.HERE / 'audit.cc').read_text()
    call = '  auto result = original[code](ctx, node);'
    v.check(observer.count(call) == 1, 'missing audit dispatch')
    harness = tmp / 'observer.cc'
    harness.write_text('static bool in_eval;\n' +
                       observer.replace(call, '  in_eval = true;\n' + call + '\n  in_eval = false;') +
                       r'''
void report_peer_hit(const char* name) {
  if (in_eval) std::printf("PEER_HIT %d %d %s\n", sample, op, name);
}
''')
    return flags, objects, harness


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    out = parser.parse_args().out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    v.check_inputs()
    check_patches(mac.COMMON)
    results = {}
    with tempfile.TemporaryDirectory(dir=v.BUILD) as folder, (out / 'build.log').open('w') as log:
        tmp = Path(folder)
        flags, objects, harness = probe(tmp, log)
        trace = tmp / 'reference.trace'
        sources = [mac.PROJECT / file for file in ('tflm_ops.cc', 'attention.cc',
                   'attention_lut.cc', 'attention_layout.cc', 'attention_norm.cc')]
        control = mac.VARIANTS['cfu']
        for name, config in [('peer', ()), ('control', control), ('embed', control + ('EMBED',))]:
            exe = tmp / name
            v.run([*v.CXX, *flags, '-DATTENTION_AUDIT=1', f'-DMODEL_SIZE={v.MODEL.stat().st_size}',
                   *['-DATTENTION_' + k + '=1' for k in config],
                   *sources, harness, *objects, '-o', exe], log)
            with (out / (name + '.log')).open('w') as raw:
                body = v.run([exe, v.MODEL, trace, 'compare' if config else 'record', 25, -1], raw)
            v.check(v.digest(trace) == exp.TRACE_HASH, 'diagnostic trace drift')
            exp.verify_trace(body, config)
            rows = re.findall(r'^PEER_HIT (\d+) (\d+) (\w+)$', body, re.M)
            visits = [[(int(op), kind) for s, op, kind in rows if int(s) == case]
                      for case in range(25)]
            v.check(all(row == visits[0] for row in visits), 'input-dependent call pattern')
            calls = collections.Counter(kind for op, kind in visits[0])
            if not config:
                v.check(set(calls) == {site[0] for site in SITES.values()}, 'missing peer probe')
            results[name] = dict(per_invoke=dict(calls), nodes=visits[0])
            print(name, dict(calls), flush=True)
    (out / 'visits.json').write_text(json.dumps(results, indent=2) + '\n')


if __name__ == '__main__':
    main()
