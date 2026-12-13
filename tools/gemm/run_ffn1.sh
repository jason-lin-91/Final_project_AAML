#!/usr/bin/env bash
# Host mock only. No board commands. Run the timing phase serially.
set -euo pipefail
cd "$(dirname "$0")/../.."
out=${1:-Platform/build/gemm-ffn1}
if [[ $# -gt 2 || ( -n ${2:-} && $2 != --guard ) ]]; then
  echo "usage: $0 [output-dir [--guard]]" >&2
  exit 2
fi
mkdir -p "$out/mock-unit" Platform/build
bash tools/gemm/run_mock_tests.sh "$out/mock-unit"
bash tools/gemm/run_driver_tests.sh 2>&1 | tee "$out/mock-unit/driver.log"
cases=pure,off,fast64,resident,lanes,wide4,wide,clamp,center,skip,stream,residual,mix,portable,chain
san=wide,stream,mix,portable,chain
if [[ ${2:-} == --guard ]]; then
  for name in bench board account; do
    python3 -B "tools/gemm/${name}_guard_test.py" -v 2>&1 | tee "$out/mock-unit/$name.log"
  done
  cases+=,handoff,handoff_planner,wide_planner,mix_planner,chain_planner
  san+=,handoff,handoff_planner,wide_planner,mix_planner,chain_planner
fi
faults=fault_shift,fault_tail,fault_bias,fault_sync
python3 tools/gemm/pc_suite.py --out "$out/mock-pc" --configs "$faults,$cases" --parallel "${PARALLEL:-3}"
trace="Platform/build/gemm-suite/traces/$(cat "$out/mock-pc/trace_id.txt")/outputs.bin"
python3 tools/gemm/ffn1_audit.py --trace "$trace" --manifest "$out/mock-pc/reference.csv" --out "$out/zeros.csv"
python3 tools/gemm/ffn1_mode.py --trace "$trace" --manifest "$out/mock-pc/reference.csv" --out "$out/mode.csv"
"${CXX:-c++}" -std=c++11 -O3 -Itflite-micro -Itflite-micro/third_party/flatbuffers/include \
  tools/gemm/ffn1_bound.cc -o Platform/build/ffn1_bound
Platform/build/ffn1_bound "$trace" > "$out/bound.csv"
python3 tools/gemm/pc_suite.py --out "$out/mock-san" --cases 5 --sanitize --configs "$san" --parallel 2 --jobs 4
if [[ ${2:-} == --guard ]]; then
  python3 tools/gemm/guard_inputs.py "$out" --jobs 3
  python3 tools/gemm/ffn1_account.py "$out" --guard 2>&1 | tee "$out/account.log"
  mkdir -p "$out/scalar"
  python3 tools/gemm/board_smoke.py --config handoff --scalar --jobs 6 --out "$out/scalar" 2>&1 | tee "$out/scalar/build.log"
  python3 tools/gemm/host_bench.py "$out" --planner
  python3 tools/gemm/recheck_planner.py "$out" | tee "$out/planner/recheck.log"
  exit 0
fi
python3 tools/gemm/ffn1_account.py "$out"
python3 tools/gemm/host_bench.py "$out" --ffn1
python3 tools/gemm/host_bench.py "$out" --confirm-ffn1
mkdir -p "$out/scalar"
python3 tools/gemm/board_smoke.py --config portable --scalar --out "$out/scalar" 2>&1 | tee "$out/scalar/build.log"
