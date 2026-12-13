#!/usr/bin/env bash
# Reproduce the archived implementation, never the current working tree.
# Use "prepare", then "check", then "time" once the host is idle.
set -euo pipefail
repo=$(git rev-parse --show-toplevel)
cd "$repo"
work="$repo/Platform/build/claude-timing/linux"
here=tools/gemm/scalar
case "${1:-}" in
  prepare)
    mkdir -p "$(dirname "$work")"
    mkdir "$work"
    git archive -o "$work/source.tar" 9c7c49134a853b80d116131ead5d10c6efea70f6 \
      AGENTS.md Platform/sw tflite-micro \
      tools/gemm/{pc_suite.py,check_pc.py,host_bench.py,baseline_inputs.sha256,suite_main.cc}
    git archive -o "$work/baseline.tar" 5ace82fd26a976fe0d868329087c823f4afa19cc \
      Platform/sw tflite-micro
    cp "$here"/{linux.py,measure.py,l3.cc,l3.sh} "$work/"
    cd "$work"
    shasum -a 256 source.tar baseline.tar linux.py measure.py l3.cc l3.sh > inputs.sha256
    ;;
  check|time)
    stage=$1
    test ! -e "$work/$stage.log"
    docker run --rm --network none --platform linux/arm64 --pull=never \
      --mount "type=bind,source=$work,target=/work" gcc:11 \
      python3 -B -u /work/linux.py "$stage" 2>&1 | tee "$work/$stage.log"
    ;;
  *) echo 'Usage: bash tools/gemm/scalar/linux.sh prepare|check|time' >&2; exit 2 ;;
esac
