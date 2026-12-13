#!/usr/bin/env bash
# Run from the repository root with a fresh, writable output directory.
set -euo pipefail
repo=$(git rev-parse --show-toplevel)
target=${1:?output directory}
mkdir "$target"
target=$(cd "$target" && pwd -P)
mkdir "$target/src" "$target/check"
src="$target/src"
rev=9c7c49134a853b80d116131ead5d10c6efea70f6
{
echo "source=$rev"
echo "started_utc=$(date -u +%FT%TZ)"
uname -smr
git -C "$repo" archive "$rev" AGENTS.md Platform/sw tflite-micro \
  tools/gemm/{pc_suite.py,check_pc.py,host_bench.py,baseline_inputs.sha256,suite_main.cc} | tar -xf - -C "$src"
# pc_suite archives the reference itself. Resolve its pathspecs from this isolated root.
export GIT_DIR="$(git -C "$repo" rev-parse --absolute-git-dir)"
export GIT_WORK_TREE="$src"
export CC="${CC:-cc} -DGM_SCALAR_ONLY=1"
export CXX="${CXX:-c++} -DGM_SCALAR_ONLY=1"
echo "CC=$CC CXX=$CXX"
cd "$src"
python3 -B tools/gemm/pc_suite.py --out "$target/check" --jobs "${JOBS:-4}" --parallel 1 \
  --cases 5 --configs pure,off,int8,tile
cat "$target/check/summary.csv"
echo "completed_utc=$(date -u +%FT%TZ)"
} 2>&1 | tee "$target/build.log"
