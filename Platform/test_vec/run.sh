#!/bin/bash
# Host-side checks for the vector unit and the Non-GEMM kernels (needs g++ and
# iverilog). Run from anywhere:  bash Platform/test_vec/run.sh
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
SW=$ROOT/Platform/sw
HW=$ROOT/Platform/hw/srcs
T=$ROOT/tflite-micro
TP=$ROOT/Platform/build/sw/src/third_party   # created by the SW build
OUT=$(mktemp -d)
trap 'rm -rf "$OUT"' EXIT
cd "$OUT"

echo "== RTL (npu_vec.v) vs C model =="
g++ -O2 -std=c++11 -I "$SW/app" "$HERE/rtl_gen.cc" -o gen
./gen > vec.txt
iverilog -g2012 -o tb.vvp "$HERE/rtl_tb.v" "$HW/npu_vec.v" "$HW/npu_requant.v"
vvp tb.vvp

echo "== patched kernels vs original TFLM reference =="
INC="-I $T -I $TP/flatbuffers/include -I $TP/gemmlowp -I $TP/ruy"
QU=$T/tensorflow/lite/kernels/internal/quantization_util.cc
g++ -O2 -std=c++17 -w -DTF_LITE_STATIC_MEMORY $INC "$HERE/kernel_test.cc" "$QU" -o k_ref
g++ -O2 -std=c++17 -w -DTF_LITE_STATIC_MEMORY -DPATCHED -I "$SW/tflm_patches" \
    -I "$SW/app" $INC "$HERE/kernel_test.cc" "$QU" -o k_new
./k_ref ref.bin
./k_new new.bin
cmp ref.bin new.bin && echo "kernel outputs identical"

echo "== transpose / memcpy =="
g++ -O2 -std=c++11 -I "$SW/app" "$HERE/transpose_test.cc" -o ttest && ./ttest
g++ -O3 -std=c++11 -fno-builtin -DFAST_MEMCPY_NAME=fm "$HERE/memcpy_test.cc" \
    "$SW/app/fast_memcpy.cc" -o mtest && ./mtest
