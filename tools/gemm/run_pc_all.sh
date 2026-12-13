#!/usr/bin/env bash
# Run from any directory. All artifacts go under Platform/build unless requested.
set -euo pipefail
cd "$(dirname "$0")/../.."
out=${1:-Platform/build/gemm-results}
mkdir -p "$out"/{mock-unit,mock-pc,mock-san}
bash tools/gemm/run_mock_tests.sh "$out/mock-unit"
bash tools/gemm/run_driver_tests.sh 2>&1 | tee "$out/mock-unit/driver.log"
configs=$(python3 -B -c 'import sys; sys.path.insert(0,"tools/gemm"); import pc_suite as p; print(p.DEFAULT.rsplit(",",1)[0]+","+p.FAULTS+",all")')
python3 tools/gemm/pc_suite.py --out "$out/mock-pc" --parallel "${PARALLEL:-3}" --configs "$configs"
cat "$out/mock-pc/summary.csv"
python3 tools/gemm/sparsity.py --manifest "$out/mock-pc/reference.csv" \
  --trace "Platform/build/gemm-suite/traces/$(cat "$out/mock-pc/trace_id.txt")/outputs.bin" \
  --out "$out/sparsity.csv"
python3 tools/gemm/pc_suite.py --sanitize --cases 5 --configs all,sprint,group16 \
  --out "$out/mock-san"
cat "$out/mock-san/summary.csv"
python3 tools/gemm/account.py "$out"
python3 tools/gemm/explore.py "$out"
bash tools/gemm/run_element.sh "$out"
python3 tools/gemm/small_tile.py "$out"
