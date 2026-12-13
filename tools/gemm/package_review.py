#!/usr/bin/env python3
"""Export only committed GEMM code, reviewed sources, and the associated evidence."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[2]
OLD = '9c7c49134a853b80d116131ead5d10c6efea70f6'
BASE = '5ace82fd26a976fe0d868329087c823f4afa19cc'


def git(*args):
    return subprocess.check_output(['git','--no-replace-objects',*args],cwd=ROOT)


def main(out):
    head = git('rev-parse','HEAD').decode().strip()
    git('merge-base','--is-ancestor',OLD,head)
    if git('status','--porcelain','--','tools/gemm','Platform/sw','AGENTS.md'):
        raise ValueError('commit the reviewed changes before exporting')
    name = 'GEMM-review-'+head[:7]
    if out is None:
        out = ROOT.parent/name
    out.mkdir(parents=True,exist_ok=False)
    dest = out/(name+'.zip')
    files = {}

    def add(path, raw):
        if path in files or Path(path).is_absolute() or '..' in Path(path).parts:
            raise ValueError(path)
        files[path] = raw

    def export(ref, prefix, paths, exclude=()):
        names = git('ls-tree','-r','--name-only',ref,'--',*paths).decode().splitlines()
        for path in names:
            if any(path.startswith(pattern) for pattern in exclude):
                continue
            add(prefix+path,git('cat-file','blob',ref+':'+path))
    common = ['AGENTS.md','Platform/sw/app','Platform/sw/project/tflm_ops.cc',
              'Platform/sw/main.cc','Platform/sw/Makefile','Platform/sw/tflm_patches']
    graph = ['tflite-micro/tensorflow/lite/'+p for p in (
        'micro/micro_graph.cc','micro/micro_context.h','micro/micro_allocator.h',
        'micro/kernels/mul.cc','micro/kernels/mul.h','micro/kernels/fully_connected_common.cc',
        'kernels/internal/reference/integer_ops/mul.h','kernels/internal/common.h')]
    export(head,'',common+graph+['tools/gemm'],['tools/gemm/evidence/'])
    export(head,'',['tools/gemm/evidence/'+p for p in [
        'integration','guard','mock-board-host','mock-unit','interface_examples.json',
        'mock-pc/reference.csv','mock-pc/balanced.log','mock-pc/group64.log',
        'fast/mock-pc/packed32.log','fast/mock-pc/rows32.log','fast/mock-pc/reduce32.log']])
    export(OLD,'before-9c7c491/',common+['tools/gemm/'+n for n in [
        'board_suite.py','board_trace.cc','board_trace.h','suite_main.cc','TEAM_HANDOFF.md',
        'host_bench.py','pc_suite.py','recheck_planner.py','GUARD.md']])
    export(BASE,'reference-5ace82f/',graph+['Platform/sw/app/tflm_runner.cc',
        'Platform/sw/Makefile','Platform/sw/tflm_patches'])
    add('changes.patch',git('diff','--no-ext-diff',OLD,head,'--','AGENTS.md','Platform/sw',
                            'tools/gemm',':(exclude)tools/gemm/evidence'))
    add('COMMITS.txt',git('log','--format=%H %s',OLD+'..'+head))
    add('README.md',f"""# AAML GEMM 離線複核包

目前版本 `{head}`，審查前 `{OLD}`，TFLM 參考 `{BASE}`。

先看 [整合報告](tools/gemm/INTEGRATION.md) 和 [複審 prompt](tools/gemm/CLAUDE_REVIEW.md)。
解壓後在本目錄執行 `python3 -B tools/gemm/verify_review.py`。只需 Python 3.9+ 標準函式庫。
請先核對外部 ZIP 的 SHA-256。包內 REVIEW-SHA256.txt 列出其餘每個檔案。

- Platform、tflite-micro 和 tools/gemm 收錄本次相關原始碼與重跑工具。before-9c7c491、reference-5ace82f 提供舊版對照。changes.patch 排除量測資料。
- [本輪原始資料](tools/gemm/evidence/integration)含主機原始輸出、每個 op 的時間、版本、計數、負測及 Prepare 證明。舊版 Mac 原始計時在 tools/gemm/evidence/guard/planner/raw.txt.gz。tar.gz 包含原始 CSV 或子測試日誌。
- 可離線核對計時、工作量、派工、原始碼 SHA、有效區域、診斷雜湊與驗收記錄。Git 祖先關係、從模型重建證明、重跑推論與逐 byte 驗證需要原 repo。未收錄 .git、模型、測資、二進位執行檔、暫存 tensor trace 或組員 RTL。歷史文件中與本次無關的連結可能只在原 repo 可用。
- 僅供本機複核。原始 log 含本機目錄與建置資訊。未傳送到外部服務。
""".encode())
    hashes = ''.join(hashlib.sha256(data).hexdigest()+'  '+path+'\n' for path,data in sorted(files.items()))
    add('REVIEW-SHA256.txt',hashes.encode())
    with zipfile.ZipFile(dest,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for key,value in sorted(files.items()):
            z.writestr(key,value)
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(dest) as z:
        if z.testzip() is not None:
            raise ValueError('bad ZIP')
        z.extractall(tmp)
        with (out/'verify.log').open('w') as log:
            subprocess.run([sys.executable,'-B','tools/gemm/verify_review.py'],cwd=tmp,check=True,
                           stdout=log,stderr=subprocess.STDOUT)
    sha = hashlib.sha256(dest.read_bytes()).hexdigest()
    (out/'SHA256SUMS').write_text(sha+'  '+dest.name+'\n')
    print('PASS',len(files),'files, rechecked in clean temporary directory',dest,sha)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,help='new export directory, outside the tracked source')
    main(parser.parse_args().out)
