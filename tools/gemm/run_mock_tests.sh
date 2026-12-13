#!/usr/bin/env bash
# Isolated PC tests. No project build files or board dependencies.
set -euo pipefail
cd "$(dirname "$0")/../.."
build=${GEMM_UNIT_BUILD:-Platform/build/gemm-unit}
out=${1:-"$build/results"}
mkdir -p "$build" "$out"
cxx=${CXX:-c++}
flags=(-std=c++11 -Wall -Wextra -Werror -IPlatform/sw/app -isystem tflite-micro
       -isystem tflite-micro/third_party/gemmlowp
       -isystem tflite-micro/third_party/flatbuffers/include
       -isystem tflite-micro/third_party/ruy -DCFU_SOFTWARE_DEFINED)
src=(Platform/sw/app/gemm_mock.cc Platform/sw/app/software_cfu.cc)
test_mode() {
  local mode=$1
  shift
  echo "Testing $mode with -DGEMM_MOCK=1 $*" >&2
  "$cxx" "${flags[@]}" -DGEMM_MOCK=1 "$@" "${src[@]}" tools/gemm/mock_test.cc -o "$build/$mode"
  "$build/$mode"
  "$build/$mode" --vectors > "$build/$mode.json"
  cmp "$build/host.json" "$build/$mode.json"
}

{
  "$cxx" --version
  echo "Base flags ${flags[*]}"
  shasum -a 256 tools/gemm/{run_mock_tests.sh,mock_test.cc,evidence/interface_examples.json} \
    Platform/sw/app/{cfu.h,gemm_mock.h,gemm_mock.cc,software_cfu.cc}
  shasum -a 256 -c tools/gemm/baseline_inputs.sha256
  "$cxx" "${flags[@]}" -O3 "${src[@]}" -x c++ -o "$build/off" - <<'CPP'
#include <cassert>
#include "cfu.h"
int main() {
  uint32_t value = 42;
  assert(cfu_op0(5, 100, 200) == 305);
  assert(cfu_op1(0, &value, 0) == 42);
  assert(cfu_op2(0, &value, 55) == 0 && value == 55);
  assert(cfu_op7(3, 0, 0) == 0);
}
CPP
  "$build/off"
  echo "PASS: default-off CFU"
  test_mode host -O3
  test_mode scalar -O3 -DGM_SCALAR_ONLY=1
  test_mode sanitized -O1 -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer
  python3 - "$build/host.json" <<'PY'
import json
import sys
from pathlib import Path

cases = json.loads(Path(sys.argv[1]).read_text())
ref = json.loads(Path('tools/gemm/evidence/interface_examples.json').read_text())
if len(cases) != 2 or len(ref) != 2:
    raise ValueError("expected FC and BMM vectors")
for actual, expected in zip(cases, ref):
    expected.pop('partial_after_first_4')
    expected.pop('acc_after_bias_i32')
    expected['L1_rd_signed_i32'] = expected['L2_row_major_MN_i32'] = expected.pop('dot_before_bias_i32')
    expected['L3_row_major_MN_i8'] = expected.pop('reference_Y_row_major_MN_i8')
    if actual != expected:
        raise ValueError((actual, expected))
    print("PASS:", actual["op"], "input parameters, L1/L2 dot + L3 quantized output")
PY
  cp "$build/host.json" "$out/vectors.json"
} 2>&1 | tee "$out/host.log"
