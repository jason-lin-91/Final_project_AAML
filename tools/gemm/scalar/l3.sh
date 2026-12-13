#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd -P)
root=$(cd "${1:?supply build.sh output directory}" && pwd -P)
cd "$root/src"
flags=(-std=c++11 -O3 -ffp-contract=off -DCFU_SOFTWARE_DEFINED -DGEMM_MOCK=1
       -IPlatform/sw/app -isystem tflite-micro -isystem tflite-micro/third_party/gemmlowp
       -isystem tflite-micro/third_party/flatbuffers/include -isystem tflite-micro/third_party/ruy)
mkdir "$root/l3"
{
  set -x
  "${CXX:-c++}" --version
  for mode in scalar neon; do
    extra=(-UGM_SCALAR_ONLY)
    if [[ "$mode" == scalar ]]; then
      extra=(-DGM_SCALAR_ONLY=1)
    elif [[ "$(uname -s)" == Linux ]]; then
      extra+=(-march=armv8.2-a+dotprod)
    fi
    "${CXX:-c++}" "${flags[@]}" "${extra[@]}" \
        "$here/l3.cc" Platform/sw/app/{gemm_mock,software_cfu}.cc -o "$root/l3/$mode"
    "$root/l3/$mode"
  done
} 2>&1 | tee "$root/l3.log"
