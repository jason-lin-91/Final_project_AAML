"""Recheck the stored RTL runs or rerun extra geometry tests in a clean folder."""
from pathlib import Path
import argparse, hashlib, tarfile, shutil, subprocess, sys, tempfile

here = Path(__file__).resolve().parent
repo = here.parents[2]
bundle = here.parent/'evidence/v5/experiments.tar.gz'
ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument('--small',action='store_true',help='simulate reduced QK shapes')
ap.add_argument('--full',action='store_true',help='rerun all 16 pairs, capacity and negative controls')
ap.add_argument('--out',type=Path,help='nonexistent directory in which to keep the extracted data')
opts=ap.parse_args()
if not __debug__:
    raise ValueError('Assertions must be enabled')
assert hashlib.sha256(bundle.read_bytes()).hexdigest()=='d2d350482ef157c13434905690cbddd0731b4d33fa17a5e3666157aec4c45711'

def run(d):
    work=d/'GEMM-kernels-v5'
    work.mkdir()
    (d/'Final_project_AAML-nongemm').symlink_to(repo, target_is_directory=True)
    with tarfile.open(bundle) as t:
        for f in t:
            if not f.isfile() or '..' in Path(f.name).parts or Path(f.name).is_absolute():
                raise ValueError(f.name)
            t.extract(f,work)
    rtl=work/'rtl'
    def shell(*args, cwd=rtl):
        subprocess.run(args,check=True,cwd=cwd)
    shell(sys.executable,'-B','verify.py')
    ffn=work/'ffn'
    archived=(ffn/'report.log').read_bytes()
    assert subprocess.check_output([sys.executable,'-B','report.py'],cwd=ffn)==archived
    print('PASS FFN accounting',flush=True)
    # Apply to a disposable copy, never to the user's checkout.
    path=Path('Platform/hw/srcs/npu_gemm_v1.v')
    copy=d/'check'
    (copy/path.parent).mkdir(parents=True)
    shutil.copyfile(repo/path,copy/path)
    shell('git','apply',here/'overlap.patch',cwd=copy)
    assert (copy/path).read_bytes()==(rtl/'npu_gemm_v1.v').read_bytes()
    print('PASS patch equals simulated RTL',flush=True)
    if opts.small:
        src=(rtl/'run.py').read_text()
        idx="cases={"
        assert src.count(idx)==1
        cases = {f'row{m}':(m,125,64,0,0,m+33,0,0,0) for m in (1,4,59,124)}
        new=src.replace(idx,idx+'\n **'+repr(cases)+',')
        (rtl/'small.py').write_text(new)
        shell(sys.executable,'-B','small.py','small','--cases',*cases,'-j','3')
    if opts.full:
        shell('bash','rerun.sh')

if opts.out:
    folder=opts.out.resolve()
    folder.mkdir()
    run(folder)
else:
    with tempfile.TemporaryDirectory() as temp:
        run(Path(temp))
