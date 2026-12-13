#!/usr/bin/env bash
# Host only. No probe execution, network, Docker, flashing, or changes to project.mk.
set -euo pipefail
cd "$(dirname "$0")/../.."
E=${1:-Platform/build/gemm-integration-$(date +%Y%m%dT%H%M%S)}
mkdir -p "$(dirname "$E")"
mkdir "$E"
mkdir "$E/unit"
exec > >(tee "$E/run.log") 2>&1
export PYTHONDONTWRITEBYTECODE=1
shasum -a 256 -c tools/gemm/baseline_inputs.sha256
bash tools/gemm/run_driver_tests.sh | tee "$E/unit/driver-final.log"
bash tools/gemm/run_mock_tests.sh "$E/wire"
for name in bench_guard board_guard account_guard manifest; do
  python3 "tools/gemm/${name}_test.py" -v 2>&1 | tee "$E/unit/$name.log"
done
python3 tools/gemm/recheck_planner.py tools/gemm/evidence/guard
bash tools/gemm/proof/proof.sh "$E/proof"
for name in lut mask prefix; do
  cmp "tools/gemm/evidence/integration/proof/$name.csv" "$E/proof/$name.csv"
done
configs=$(PYTHONPATH=tools/gemm python3 -c 'from verify_plans import RUN; print(",".join(RUN))')
python3 tools/gemm/pc_suite.py --cases 25 --out "$E/pc" --parallel 3 --jobs 4 --configs "$configs"
python3 tools/gemm/verify_plans.py "$E" | tee "$E/plans.log"
python3 tools/gemm/plan_negative.py "$E/pc" | tee "$E/unit/live-bytes.log"
python3 tools/gemm/native_flow.py --pc "$E/pc" --out "$E/native-final" --jobs 3
python3 tools/gemm/board_smoke.py --config planned --scalar --jobs 3 --out "$E/planned"
python3 tools/gemm/verify_planned.py "$E/planned" | tee "$E/planned/verify.log"
python3 tools/gemm/compare_profiles.py "$E/profiles"
python3 -B tools/gemm/cost/model.py --pc "$E/profiles" --profiles minimal,minimal_l3,minimal_plan,minimal_sparse,minimal_unique,handoff,handoff_l3 --compare minimal minimal_l3 --compare minimal_plan minimal_sparse --compare minimal_sparse minimal_unique --compare minimal_unique handoff --compare handoff handoff_l3 >"$E/profiles/cost.csv" 2>"$E/profiles/cost.log"
python3 -B tools/gemm/cost/model.py --pc "$E/pc" --compare minimal handoff >"$E/cost.csv" 2>"$E/cost.log"
printf 'PASS host integration. Logs in %s\n' "$E"
