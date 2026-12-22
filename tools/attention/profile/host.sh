#!/bin/bash
# Run from the repo after overlay.py and after the ordinary host v1 build.
# Use full-width pointers only in the host decoder.
set -euo pipefail
d=$1
p="$d/overlay/Platform/sw"
b="Platform/build/attention"
s="Platform/sw"
t="tflite-micro"
mkdir -p "$d/host"
sed 's/(uint32_t)(uintptr_t)/(uintptr_t)/g' "$p/app/npu_isa.h" > "$d/host/npu_isa.h"
objs=()
for path in "$b"/common/*.o; do
  case "$path" in
    *-batch_matmul.o|*-fully_connected.o|*-software_cfu.o) ;;
    *) objs+=("$path");;
  esac
done
c++ -std=c++11 -O3 -ffp-contract=off -fno-rtti -fno-exceptions \
  -DUSE_NPU=1 -DTFLM_MODEL_ENABLED=1 -DTENSOR_ARENA_SIZE=8000000 \
  -DATTENTION_FIXED=1 -DATTENTION_LUT=1 -DATTENTION_TAIL=1 -DATTENTION_LAYOUT=1 -DATTENTION_NORM=1 \
  -I"$d/host" -I"$p/app" -I"$p/tflm_patches" -I"$s/tflm_patches" -I"$s/app" -I"$s/project" -I"$s/models" -I"$b" \
  -I"$t" -I"$t/third_party/flatbuffers/include" -I"$t/third_party/gemmlowp" -I"$t/third_party/ruy" \
  "$p"/project/*.cc "$s/project/attention_lut.cc" tools/attention/profile/host.cc \
  "$s"/tflm_patches/tensorflow/lite/micro/kernels/batch_matmul.cc \
  "$t"/tensorflow/lite/micro/kernels/fully_connected.cc "${objs[@]}" -o "$d/host/test"
"$d/host/test" "$s/models/bert_medium_int8.tflite" > "$d/host.log"
grep -E 'PROFILE_|^Total (PASS|FAIL)' "$d/host.log"
grep -qx 'PROFILE_BEGIN nodes=1790 jobs=455 errors=0' "$d/host.log"
grep -qx 'Total PASS: 5' "$d/host.log"
grep -qx 'Total FAIL: 0' "$d/host.log"
