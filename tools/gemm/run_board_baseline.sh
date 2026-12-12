#!/usr/bin/env bash
# Transfer the original TFLM checkout and run the course's board flow.
set -euo pipefail

repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
baseline=5ace82fd26a976fe0d868329087c823f4afa19cc
board_dir="final-baseline-$(date -u +%Y%m%dT%H%M%SZ)-$$"
host=labpc2

if [[ ! -t 0 ]]; then
  printf '%s\n' "Run from an interactive Terminal for the course UART menu." >&2
  exit 2
fi

printf 'Transferring %s to %s:~/aaml/%s\n' "$baseline" "$host" "$board_dir"
git -C "$repo" archive "$baseline" Platform tflite-micro |
  ssh -T "$host" "set -eu
    mkdir -p \"\$HOME/aaml\"
    mkdir \"\$HOME/aaml/$board_dir\"
    tar -xf - -C \"\$HOME/aaml/$board_dir\""

board_commands="$(cat <<'REMOTE'
set -eo pipefail
cd "$HOME/aaml/$1"
{
  printf "Source commit: %s\n" "$2"
  printf "Configuration: BERT INT8, software CFU, 8000000-byte arena\n"
  vivado_setup="$HOME/tools/Xilinx/Vivado/2024.1/settings64.sh"
  riscv_tools="$HOME/tools/riscv64-unknown-elf-gcc-10.1.0-2020.08.2-x86_64-linux-ubuntu14/bin"
  if [[ -f "$vivado_setup" ]]; then
    source "$vivado_setup"
  fi
  if [[ -d "$riscv_tools" ]]; then
    export PATH="$riscv_tools:$PATH"
  fi
  command -v vivado
  python3 -c "import serial"
  export PYTHONUNBUFFERED=1
  model_options=(
    MODEL_FILE=bert_medium_int8.tflite
    MODEL_PROFILE=bert_stream_fe
    TENSOR_ARENA_SIZE=8000000
    USE_SOFTWARE_CFU=1
  )
  make -C Platform/sw check-env "${model_options[@]}"
  make -C Platform prog
  printf "\nWhen main> appears, press t to run the five public fixtures.\n"
  printf "After the summary, press Ctrl-C to exit the UART terminal.\n"
  make -C Platform run "${model_options[@]}"
} 2>&1 | tee board-baseline.log
REMOTE
)"
printf 'Board transcript: %s:~/aaml/%s/board-baseline.log\n' "$host" "$board_dir"
ssh -t "$host" "bash -c $(printf '%q' "$board_commands") -- '$board_dir' '$baseline'"
