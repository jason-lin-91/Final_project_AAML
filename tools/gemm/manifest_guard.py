"""Bind diagnostic UART headers to the files staged from a clean Git revision."""
import ast
from functools import lru_cache
import hashlib
import json
import re
import subprocess

from pc_suite import BASE, ROOT

STAGED = {'base', 'config', 'features', 'dump', 'overlay_head', 'overlay_changes',
          'overlay_sha256', 'tools_sha256'}
HOST = {'target', 'scalar', 'compiler'}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def unique_fields(items):
    result = {}
    for key, value in items:
        require(key not in result, f'duplicate manifest key {key!r}')
        result[key] = value
    return result


def git(*args):
    return subprocess.check_output(['git', '--no-replace-objects', *args], cwd=ROOT,
                                   stderr=subprocess.PIPE)


def overlay_name(node, patch):
    # Accept the two forms in OVERLAY: string literals and f'{PATCH}/...'.
    # Never run code from a supplied revision or read paths from the manifest.
    if isinstance(node, ast.Constant):
        return node.value
    require(isinstance(node, ast.JoinedStr) and len(node.values) == 2,
            'unknown overlay declaration')
    prefix, suffix = node.values
    require(isinstance(prefix, ast.FormattedValue) and isinstance(prefix.value, ast.Name)
            and prefix.value.id == 'PATCH' and isinstance(suffix, ast.Constant),
            'unknown overlay path')
    return patch + suffix.value


@lru_cache(maxsize=8)
def sources(head):
    """Derive required paths from this immutable commit, including older layouts."""
    require(git('cat-file', '-t', head) == b'commit\n', 'overlay HEAD is not a commit')
    git('merge-base', '--is-ancestor', BASE, head)

    def blob(path):
        return git('cat-file', 'blob', f'{head}:{path}')

    module = ast.parse(blob('tools/gemm/board_suite.py'))
    declarations = {node.targets[0].id: node.value for node in module.body
                    if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)}
    configs = ast.literal_eval(declarations['CONFIGS'])
    patch = ast.literal_eval(declarations['PATCH'])
    overlay = [overlay_name(node, patch) for node in declarations['OVERLAY'].elts]
    tools = ['board_suite.py', 'board_trace.cc', 'board_trace.h']
    if 'planned' in configs:
        tools.append('live_table.py')
    overlay_hashes = {p: hashlib.sha256(blob('Platform/sw/' + p)).hexdigest() for p in overlay}
    tool_hashes = {p: hashlib.sha256(blob('tools/gemm/' + p)).hexdigest() for p in tools}
    return configs, overlay_hashes, tool_hashes


def check_plan(head, data):
    import live_table
    # Mirror live_table.signature over Git objects too. The comparator consumes
    # the local proof, so require its inputs to match the exact staged revision.
    h = hashlib.sha256(bytes.fromhex(data['overlay_sha256']['app/gemm_plan.h']))
    for name in ('lut.csv', 'mask.csv', 'prefix.csv'):
        proof = git('cat-file', 'blob', f'{head}:tools/gemm/evidence/integration/proof/{name}')
        h.update(hashlib.sha256(proof).digest())
    require(data['plan_sha256'] == h.hexdigest() == live_table.signature(), 'plan SHA-256 mismatch')


def verify(path, reference_path, candidate_path, config, pair, pos, target):
    """Raise ValueError unless both parsed logs agree with the manifest and Git."""
    # board_suite imports this verifier. Use its canonical switch definitions at call time.
    from board_suite import CONFIGS, switches, switch_line
    try:
        data = json.loads(path.read_text(), object_pairs_hook=unique_fields)
        keys = STAGED | ({'plan_sha256'} if config == 'planned' else set())
        require(target in ('host', 'riscv') and config in CONFIGS, 'bad target or config')
        require(isinstance(data, dict) and data.keys() == keys | {'pair_id'} |
                (HOST if target == 'host' else set()), 'missing or unexpected manifest fields')
        # board_smoke appends these after staging. They are outside the pair ID.
        if target == 'host':
            require(data['target'] == target and type(data['scalar']) is bool and
                    isinstance(data['compiler'], str) and data['compiler'].strip(),
                    'invalid host metadata')
        require(data['base'] == BASE and data['config'] == config, 'wrong base or configuration')
        require(data['overlay_changes'] == [], 'dirty overlay in manifest')
        require(data['dump'] == list(pos) and all(type(v) is int for v in data['dump']),
                'dump location mismatch')
        require(data['features'] == switches(config) and
                all(type(v) is int for v in data['features'].values()), 'feature mismatch')
        head = data['overlay_head']
        require(isinstance(head, str) and re.fullmatch('[0-9a-f]{40}', head), 'invalid overlay HEAD')
        encoded = json.dumps({k: data[k] for k in keys}, sort_keys=True).encode()
        require(pair == data['pair_id'] == hashlib.sha256(encoded).hexdigest()[:16],
                'manifest pair ID mismatch')
        for log, role, name in [(reference_path, 'reference', 'original'),
                                (candidate_path, 'candidate', config)]:
            source = f'TRACE_SOURCE base={BASE}'
            if role == 'candidate':
                source += f' overlay_head={head} overlay_dirty=0'
            lines = log.read_text(errors='replace').splitlines()
            expected = [f'GEMM_BOARD {pair} {role} {target} {name} dump={pos[0]},{pos[1]}',
                        source, 'TRACE_SWITCHES ' + switch_line(name)]
            headers = [s for s in lines if s.startswith(('GEMM_BOARD', 'TRACE_SOURCE', 'TRACE_SWITCHES'))]
            require(headers == expected, f'{role} headers disagree with clean manifest')
        configs, overlay, tools = sources(head)
        require(configs.get(config) == CONFIGS[config], 'config absent or changed at overlay HEAD')
        require(data['overlay_sha256'] == overlay, 'overlay paths or SHA-256 differ from Git')
        require(data['tools_sha256'] == tools, 'tool paths or SHA-256 differ from Git')
        if config == 'planned':
            check_plan(head, data)
    except subprocess.CalledProcessError as exc:
        raise ValueError(f'{path}: cannot verify Git revision or source files') from exc
    except (OSError, KeyError, AttributeError, TypeError, SyntaxError, ValueError) as exc:
        raise ValueError(f'{path}: {exc}') from exc
