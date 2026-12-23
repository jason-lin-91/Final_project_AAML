"""Test SET_CTRL isolation and the sensitivity of the archived AXI monitor.

Only temporary copies of the controller are fault-injected. Run the V5
monitor with reserved bit 3 set and switch bit 4 during busy. Also reuse
V4's independent Python oracle with alternating jobs and no reset.
"""
import hashlib
from pathlib import Path
import runpy
import subprocess
import tarfile
import tempfile

from check import ARCHIVE, HERE, HW, MODULES, bench, check, replace

# name, enable, old, replacement, expected failure message
FAULTS = [
    ('reserved_ctrl', 0, 'job_overlap       <= reg_ctrl[4]',
     'job_overlap       <= reg_ctrl[3]', 'job mode not latched'),
    ('live_ctrl', 0, 'job_overlap || wr_state', 'reg_ctrl[4] || wr_state',
     'unexpected overlap'),
    ('early_drain', 1, 'G_DRAIN: if (wr_state == W_IDLE) begin',
     'G_DRAIN: begin', 'store ownership violated'),
    ('lost_row_count', 1, "4'd1 < wr_m_valid", "4'd1 < cur_m_valid",
     'WAIT returned before final B or count incorrect'),
    ('lost_bresp', 1, 'if (M_AXI_BRESP[1]) err_r[2]', "if (1'b0) err_r[2]",
     'status mismatch'),
    ('early_read', 1, 'else if (wr_state == W_IDLE) begin', 'else begin',
     'store ownership violated'),
]


def chunked(tmp):
    cap = HERE.parents[1]/'v4/cap'
    runpy.run_path(str(cap/'run.py'))['fixture'](tmp)
    src = (cap/'cap_tb.sv').read_text()
    src = replace(src, 'integer chunk,', 'integer first, chunk,')
    src = replace(src, '    send(9,5,0);', '''    if (!$value$plusargs("first=%d",first))
      $fatal(1,"missing initial mode");''')
    src = replace(src, '      words=0;', '''      words=0;
      send(9, 5 | ((jobs[0]^first[0]) << 4), 0);''')
    src = replace(src, "      send('h12,0,0);", """      send('h12,0,0);
      if (dut.job_overlap !== (jobs[0]^first[0])) $fatal(1,"stale job mode");""")
    (tmp/'cap_tb.sv').write_text(src)
    for kib in (64, 128, 256):
        subprocess.run(['iverilog', '-g2012', '-Wall', '-s', 'cap_tb', '-o', 'sim',
                        '-Pcap_tb.CAP='+str(kib*1024), 'cap_tb.sv', *(HW/f for f in MODULES)],
                       check=True, cwd=tmp)
        for first in (0, 1):
            out = subprocess.check_output(['vvp', 'sim', '+first='+str(first)],
                                          cwd=tmp, text=True, timeout=180)
            check(out.startswith('PASS cap='), out)
            print('first='+str(first), out.splitlines()[0], flush=True)


def main(tmp):
    check(hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() ==
          'd2d350482ef157c13434905690cbddd0731b4d33fa17a5e3666157aec4c45711',
          'V5 archive drift')
    with tarfile.open(ARCHIVE) as t:
        src = bench(t.extractfile('rtl/write_tb.sv').read().decode())
        (tmp/'fixture.cc').write_bytes(t.extractfile('rtl/fixture.cc').read())
    check(src.count('HAS_BIAS?5:7') == 2, 'SET_CTRL command count')
    src = src.replace('HAS_BIAS?5:7', 'HAS_BIAS?13:15')
    src = replace(src, "    send('h12,0,0);", """    send('h11,0,0);
    if (result!==1) $fatal(1,"busy status mismatch");
    send('h12,0,0);
    if (use_overlap !== (overlap>0)) $fatal(1,"unexpected overlap");""")
    src = replace(src, "    send('h00,0,0);", """    send('h00,0,0);
    if (dut.reg_ctrl!==5'd5) $fatal(1,"bad reset control");""")
    (tmp/'tb.sv').write_text(src)
    dut = (HW/MODULES[0]).read_text()
    print('RTL', hashlib.sha256(dut.encode()).hexdigest())
    subprocess.run(['c++', '-std=c++17', '-O3', '-o', 'fixture', 'fixture.cc'],
                   check=True, cwd=tmp)
    subprocess.run([tmp/'fixture', '17','13','125','0','1','9'], check=True, cwd=tmp)
    (tmp/'ram.hex').write_bytes(b''.join((tmp/(s+'.hex')).read_bytes()
                                        for s in ('a','b','c','bias')))
    for name, enable, old, new, expected in [
            ('original', 0, None, None, None), ('original', 1, None, None, None), *FAULTS]:
        (tmp/'dut.v').write_text(replace(dut, old, new) if old else dut)
        subprocess.run(['iverilog', '-g2012', '-Wall', '-s', 'write_tb', '-o', 'sim',
                        '-DPIPE', 'tb.sv', 'dut.v', *(HW/f for f in MODULES[1:])],
                       cwd=tmp, check=True)
        proc = subprocess.run(['vvp', 'sim', '+delay=32', '+mode=1', '+fault=3',
                               '+enable='+str(enable)], cwd=tmp, text=True, timeout=15,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if expected:
            check(proc.returncode != 0 and expected in proc.stdout, (name, proc.stdout))
            print(name, 'rejected', expected)
        else:
            check(proc.returncode == 0 and 'PASS M=' in proc.stdout, (name, proc.stdout))
            print('bit3=1 bit4='+str(enable), proc.stdout.splitlines()[0])
    print('PASS both bit 4 settings with bit 3 set, rejected', len(FAULTS), 'faults')
    chunked(tmp)


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as tmpdir:
        main(Path(tmpdir))
