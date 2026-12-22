"""Compare identical op boundaries in two archived board profiles, no new timing."""
from pathlib import Path
import hashlib
import re
import tarfile

ROOT = Path(__file__).resolve().parents[1]/'evidence'
HZ = 65_000_000
POST = {42*layer + start + k for layer in range(7)
        for start in (35, 48) for k in range(11)}
INPUT = set(range(6, 17))


def read_profile(path, name, digest):
    with tarfile.open(path) as f:
        raw = f.extractfile(name).read()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError('Unexpected board log')
    text = raw.decode(errors='replace').replace('\r', '')
    if (text.count('ALL OUTPUTS PASS.') != 5 or text.count('[PASS]') != 10 or
            text.count('Total PASS: 5\nTotal FAIL: 0') != 1 or
            not re.search(r'^PROFILE_BEGIN nodes=1790 jobs=\d+ errors=0$', text, re.M) or
            text.count('PROFILE_END') != 1):
        raise ValueError('Incomplete run')
    totals = [int(n) for n in re.findall(r'^Cycles: (\d+)\nTime \(65000000 Hz\):', text, re.M)]
    if len(totals) != 6 or sum(totals[:5]) != totals[5]:
        raise ValueError('Bad totals')
    ops = [list(map(int, line.split()[1:])) for line in text.splitlines() if line.startswith('OP ')]
    if [r[0] for r in ops] != list(range(1790)) or any(len(r) != 9 for r in ops):
        raise ValueError('Missing events')
    for s in range(5):
        if not 0 < sum(r[1] for r in ops[s*358:(s+1)*358]) <= totals[s]:
            raise ValueError('Out of bounds')
    return totals[5], ops


def main():
    for rev, path, name, digest in [
        ('baf9cfa', ROOT/'profile/profile.tar.gz', 'board.log',
         '098aae8670c3ece9dd1b923fac4189376c664774b9f20fda6ff5005431071902'),
        ('efb3480', ROOT/'v5/board/review.tar.gz', 'evidence/profile/board.log',
         '17187f6f49d4141d3924dc1e7e832ed47250c2f91963e5acd53590e607f12616')]:
        total, ops = read_profile(path, name, digest)
        print(rev, 'five public invokes', total, 'cycles', f'{total/HZ:.6f}s')
        for label, group in [('input', INPUT), ('post', POST), ('all', POST | INPUT)]:
            ticks = sum(row[1] for row in ops if row[0] % 358 in group)
            print(label, len(group)*5, 'events', ticks, 'cycles', f'{ticks/HZ:.6f}s',
                  f'{100*ticks/total:.4f}%')
    print('Historical versions differ in software and hardware. Includes skipped-node calls.')


if __name__ == '__main__':
    main()
