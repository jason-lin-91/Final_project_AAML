#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
D=${1:-Platform/build/gemm-proof/output}
mkdir -p "$D"
python3 -B tools/gemm/proof/capture.py "$D" 2>&1 | tee "$D/capture.log"
B=Platform/build/gemm-proof/5ace82fd26a976fe0d868329087c823f4afa19cc
shasum -a256 -c tools/gemm/baseline_inputs.sha256
diff -q "$B/Platform/sw/models/bert_medium_int8.tflite" Platform/sw/models/bert_medium_int8.tflite
c++ -std=c++17 -O2 -ffp-contract=off -I"$B/Platform/sw/tflm_patches" -I"$B/tflite-micro" -I"$B/tflite-micro/third_party/flatbuffers/include" -I"$B/tflite-micro/third_party/gemmlowp" -I"$B/tflite-micro/third_party/ruy" tools/gemm/proof/proof.cc -o Platform/build/gemm-proof/proof
Platform/build/gemm-proof/proof Platform/sw/models/bert_medium_int8.tflite "$D/run.log" "$D/lut.csv" "$D/mask.csv" | tee "$D/proof.log"
python3 -B tools/gemm/proof/check_trace.py "$D" | tee "$D/trace_check.log"
