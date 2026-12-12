#!/usr/bin/env python3
"""Build and run the original public-fixture baseline on the host."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import re
import shlex
import subprocess
import tempfile


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SW = ROOT / "Platform/sw"
TFLM = ROOT / "tflite-micro"
PATCH = SW / "tflm_patches"
MODEL = SW / "models/bert_medium_int8.tflite"


def check_inputs():
    for line in (HERE / "baseline_inputs.sha256").read_text().splitlines():
        expected, name = line.split(maxsplit=1)
        actual = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        if actual != expected:
            raise RuntimeError(f"{name}: expected SHA-256 {expected}, got {actual}")
        print(f"{name}: SHA-256 PASS ({actual})", flush=True)


def run(command):
    result = subprocess.run(command, cwd=ROOT, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT)
    return result.returncode, f"$ {shlex.join(command)}\n{result.stdout}"


def build_and_check(build, log, jobs):
    excludes = re.compile(
        r"_test\.cc$|_benchmark\.cc$|arc_mli|ethosu|/tools/|/examples/|"
        r"/fft2d/|/testdata/|_test_common\.cc$|/test_helper|"
        r"mock_micro_graph\.cc$|kernel_runner\.cc$|all_ops_resolver\.cc$"
    )
    source_tree = {
        source.relative_to(TFLM): source
        for source in TFLM.rglob("*") if source.suffix in (".cc", ".c")
    }
    source_tree.update({
        source.relative_to(PATCH): source
        for source in PATCH.rglob("*.cc")
    })
    sources = [
        source for rel, source in sorted(source_tree.items())
        if not excludes.search(rel.as_posix())
    ]
    sources += [
        TFLM / "third_party/fft2d/fft4g.c",
        SW / "app/model_io.cc",
        SW / "app/software_cfu.cc",
        SW / "models/bert_stream_fe_profile.cc",
        SW / "project/tflm_ops.cc",
        HERE / "public_baseline.cc",
    ]
    includes = [
        PATCH, SW / "app", SW / "models", SW / "project", TFLM,
        TFLM / "third_party/flatbuffers/include", TFLM / "third_party/gemmlowp",
        TFLM / "third_party/ruy",
    ]
    flags = ["-O2", "-g", "-ffp-contract=off"] + [f"-I{p}" for p in includes]
    cxx = shlex.split(os.environ.get("CXX", "c++"))
    cc = shlex.split(os.environ.get("CC", "cc"))
    objects = [str(build / f"{index}.o") for index in range(len(sources))]
    commands = []
    for source, obj in zip(sources, objects):
        if source.suffix == ".c":
            command = cc + ["-std=c11"]
        else:
            command = cxx + ["-std=c++11", "-fno-rtti", "-fno-exceptions"]
        commands.append(command + flags + ["-c", str(source), "-o", obj])

    with log.open("w") as out, ThreadPoolExecutor(max_workers=jobs) as pool:
        for tool in (cc, cxx):
            _, transcript = run(tool + ["--version"])
            out.write(transcript)
        failed = False
        for status, transcript in pool.map(run, commands):
            out.write(transcript)
            failed |= status != 0
        if failed:
            return "BUILD FAIL"
        exe = str(build / "public-baseline")
        status, transcript = run(cxx + objects + ["-o", exe])
        out.write(transcript)
        if status:
            return "LINK FAIL"
        status, transcript = run([exe, str(MODEL)])
        out.write(transcript)
        print(transcript, end="")
        if status:
            return "FAIL" if status == 1 else "RUN FAIL"
        if "Total PASS: 5\nTotal FAIL: 0" not in transcript:
            return "OFFICIAL CHECK FAIL"
        return "PASS"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, default=ROOT / "Platform/build/gemm/pc.log")
    parser.add_argument("--jobs", type=int, default=min(os.cpu_count() or 1, 8))
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    check_inputs()
    log = args.log.resolve()
    log.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="gemm-pc-") as directory:
        status = build_and_check(Path(directory), log, args.jobs)
    print(f"\nPC check                         Result\n"
          f"Public fixture baseline          {status}\n"
          f"Raw log                          {log}")
    return 0 if status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
