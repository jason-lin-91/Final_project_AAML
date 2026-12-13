#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
out=${1:-Platform/build/gemm-results}
build=Platform/build/gemm-suite
"${CXX:-c++}" -std=c++11 -O2 -ffp-contract=off -Itflite-micro \
  -Itflite-micro/third_party/{flatbuffers/include,gemmlowp,ruy} \
  tools/gemm/trace_element.cc -o "$build/element"
"$build/element" Platform/sw/models/bert_medium_int8.tflite \
  "$build/traces/$(cat "$out/mock-pc/trace_id.txt")/outputs.bin" >"$out/element.txt"
tail -1 "$out/element.txt"
