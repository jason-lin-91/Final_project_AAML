#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"/../../..
out=$(mktemp -d "${TMPDIR:-/tmp}/attention-check.XXXXXXXX")
t=tflite-micro
c++ -std=c++11 -O2 -fno-rtti -fno-exceptions -fsanitize=address,undefined \
  -fno-sanitize-recover=all -DTFLM_MODEL_ENABLED=1 -DATTENTION_LAYOUT=1 \
  -DATTENTION_LUT=1 -DATTENTION_QK=1 -DUSE_NPU=1 -IPlatform/sw/project \
  -IPlatform/sw/app -I"$t" -I"$t/third_party/flatbuffers/include" \
  -I"$t/third_party/ruy" -I"$t/third_party/gemmlowp" \
  tools/attention/v5/guards/guard_test.cc Platform/sw/project/attention_layout.cc \
  -o "$out/guard"
"$out/guard"
