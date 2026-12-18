"""Exercise the record guards on copies of the host or target log."""
import sys
from pathlib import Path
from analyze import decode, output_rows, read

text = read(Path(sys.argv[1]))
output_rows(text)
ops, jobs, _ = decode(text)
assert len(ops)==1790 and len(jobs)==455
def replace_row(marker, pos, value):
    line=next(x for x in text.splitlines() if x.startswith(marker))
    words=line.split()
    words[pos]=value
    return text.replace(line,' '.join(words),1)
for label,bad in [
    ('order',replace_row('OP 0 ',1,'1')),
    ('dimensions',replace_row('JOB 28 ',2,'1')),
    ('end',text.replace('PROFILE_END','')),
    ('command count',text.replace('jobs=455','jobs=454')),
    ('hardware status',replace_row('JOB 28 ',-1,'256')),
    ('missing op',text.replace('OP 35 ','OMIT 35 ',1)),
    ('overlapping times',replace_row('OP 46 ',2,'1')),
    ('invalid phase',replace_row('OP 0 ',3,'1')),
    ('missing golden',text.replace('public_test_3: ALL OUTPUTS PASS.', 'missing')),
    ('failed output',text.replace(' [PASS]', ' [FAIL]',1)),
    ('damaged output',text.replace('Output[0]: Actual=', 'Output[0]: Actual=\0',1))
]:
    try:
        output_rows(bad)
        decode(bad)
    except ValueError:
        print('rejected',label)
    else:
        raise ValueError('accepted invalid record: '+label)
print('PASS marker and corruption tests')
