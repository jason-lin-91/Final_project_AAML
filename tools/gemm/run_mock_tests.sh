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
  "$cxx" "${flags[@]}" -DGEMM_MOCK=1 "$@" "${src[@]}" tools/gemm/wire_test.cc -o "$build/$mode-wire"
  "$build/$mode-wire" > "$build/$mode-wire.jsonl"
  cmp "$build/host-wire.jsonl" "$build/$mode-wire.jsonl"
}

{
  "$cxx" --version
  echo "Base flags ${flags[*]}"
  shasum -a 256 tools/gemm/{run_mock_tests.sh,mock_test.cc,wire_test.cc,evidence/interface_examples.json} \
    Platform/sw/app/{cfu.h,gemm_wire.h,gemm_mock.h,gemm_mock.cc,software_cfu.cc}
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
  python3 - "$build/host.json" "$build/host-wire.jsonl" "$out/wire.json" <<'PY'
import json
import struct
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

# Check every word and payload independently of the C++ header. Export both
# the byte image and decoded values so RTL tests can compare either form.
names = ('version mode a_addr b_addr dst_addr m n k stride_a_bytes stride_b_bytes '
         'stride_dst_bytes za zb bias_addr has_bias multiplier shift zy lo hi '
         'flags slot load_bytes reserved').split()
data = [json.loads(line) for line in Path(sys.argv[2]).read_text().splitlines()]
if len(data) != 8:
    raise ValueError("expected two sets of L1/L2/L3 and both loads")

def packed(values, kind='b'):
    return struct.pack('<' + kind * len(values), *values).hex()

for i, item in enumerate(data):
    case = cases[i // 3] if i < 6 else cases[0]
    mode = i % 3 + 1 if i < 6 else i - 2
    a, b = case['A_row_major_MK'], case['B_row_major_NK']
    words = [1, mode, 0x20000000] + [0] * 21
    if mode <= 3:
        m, n = (1, 1) if mode == 1 else (case['M'], case['N'])
        k = case['K']
        words[3:13] = [0x30000000, 0x40000000, m, n, k, k, k,
                       n * (1 if mode == 3 else 4), case['zA'], case['zB']]
        bias = (case['bias'] or []) if mode == 3 else []
        if mode == 3:
            words[13:20] = [0x50000000 if bias else 0, int(bool(bias)),
                            case['multiplier'], case['shift'], case['zY'], *case['clamp']]
        expected = dict(op=case['op'], a=packed(a[:m*k]), b=packed(b[:n*k]),
                        bias_le=packed(bias, 'i'))
        if mode == 3:
            expected['dst_le'] = packed(case['L3_row_major_MN_i8'])
        else:
            expected['rd_le' if mode == 1 else 'dst_le'] = packed(
                case['L2_row_major_MN_i32'][:m*n], 'i')
    else:
        src = a if mode == 4 else b
        words[21:23] = [mode - 4, len(src)]
        expected = dict(op='LOAD_A' if mode == 4 else 'LOAD_WEIGHTS',
                        a=packed(src), b='', bias_le='', slot_data=packed(src))
    expected.update(funct3=7, funct7=0, rs1=0x10000000, rs2=96,
                    descriptor_le=packed([w & 0xffffffff for w in words], 'I'))
    if item != expected:
        raise ValueError((i, item, expected))
    item['fields'] = dict(zip(names, words))
Path(sys.argv[3]).write_text(json.dumps(data, indent=2) + '\n')
print("PASS: 8 little-endian 96-byte descriptors, register values, payloads and results")
PY
  cp "$build/host.json" "$out/vectors.json"
  (cd "$out" && shasum -a 256 vectors.json wire.json)
} 2>&1 | tee "$out/host.log"
