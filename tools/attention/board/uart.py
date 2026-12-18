"""Own one PTY. Do not replay a menu selection after disconnects."""
import hashlib
from pathlib import Path
import subprocess
import sys
import pexpect

if Path('sent').exists():
    raise SystemExit('This directory already issued t')
setup = 'ip link set lo up; mount -t sysfs -o ro sysfs /sys; exec /usr/bin/make "$@"'
args = ['-Urnm', 'bash', '-ec', setup, '--', '-C', 'Platform', 'run', *sys.argv[1:]]
child = pexpect.spawn('/usr/bin/unshare', args, timeout=3600, encoding=None, echo=False)
child.logfile_read = sys.stdout.buffer
child.expect_exact(b'>> Jump to 0x60000000')
child.expect_exact(b'main>', timeout=180)
try:
    model = Path('Platform/sw/models/bert_medium_int8.tflite').read_bytes()
    app = Path('Platform/build/sw/main.bin').read_bytes()
    if app.count(model) != 1:
        raise RuntimeError('embedded model differs')
    symbols = subprocess.check_output(['riscv64-unknown-elf-nm','-C','Platform/build/sw/main.elf'])
    for name in [b'attention::norm_start(', b'attention::layout_context(',
                 b'attention::lut_row(', b'attention::install(']:
        if name not in symbols:
            raise RuntimeError('missing linked code '+str(name))
    Path('firmware.txt').write_text('app SHA256 '+hashlib.sha256(app).hexdigest()+
        '\nembedded model SHA256 '+hashlib.sha256(model).hexdigest()+'\n')
    with Path('sent').open('x') as flag:
        flag.write('t\n')
    child.send(b't')
    child.expect_exact(b'main>',timeout=7200)
finally:
    if child.isalive():
        child.send(b'\x03')
        child.expect(pexpect.EOF,timeout=60)
child.close()
if child.exitstatus != 0:
    raise SystemExit('unexpected official make run exit')
print(Path('firmware.txt').read_text(), flush=True)
