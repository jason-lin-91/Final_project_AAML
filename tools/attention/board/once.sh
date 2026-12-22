#!/bin/bash
# Run from a fresh labpc2 source archive only after Mac validation.
set -eo pipefail
test -f source.sha256 && test -d Platform
test -n "$1" && test ! -e sent && test ! -e started
exec 9>"$HOME/aaml/.board-210319BE75FD.lock"
flock -n 9 || { echo 'Board lock in use'; exit 1; }
(set -C; echo "$1" > started)
trap 'echo "$?" > exit.code' EXIT
exec > >(tee -a board.log) 2>&1
echo "Source commit $1"
date -Is
sha256sum -c source.sha256
sha256sum -c tools/attention/inputs.sha256
source "$HOME/tools/Xilinx/Vivado/2024.1/settings64.sh"
export PATH="$HOME/tools/riscv64-unknown-elf-gcc-10.1.0-2020.08.2-x86_64-linux-ubuntu14/bin:$PATH"
export PYTHONUNBUFFERED=1 AAML_BOARD_SOURCE="$PWD"
command -v vivado
riscv64-unknown-elf-g++ --version | head -1
grep '^#define PLATFORM_CLOCK_HZ' Platform/sw/app/platform_config.h
flags="-DATTENTION_FIXED=1 -DATTENTION_LUT=1 -DATTENTION_TAIL=1 -DATTENTION_LAYOUT=1 -DATTENTION_NORM=1 -DUSE_NPU=1"
opts=(MODEL_FILE=bert_medium_int8.tflite MODEL_PROFILE=bert_stream_fe TENSOR_ARENA_SIZE=8000000
      USE_SOFTWARE_CFU=0 "APP_DEFINES=$flags"
      "ARCH_FLAGS=-march=rv32im -mabi=ilp32 -mcmodel=medany -ffp-contract=off")
printf 'make option %s\n' "${opts[@]}"
# The official Makefile has a kill_server prerequisite. Refuse to start
# if a server not created in this fresh session is still running.
check_idle() {
  python3 - <<'PY'
import serial.tools.list_ports, os
ports = [p for p in serial.tools.list_ports.comports() if 'USB' in p.device or 'Digilent' in p.description]
print('UART discovery',[(p.device,p.serial_number) for p in ports])
assert ports and ports[0].serial_number == '210319BE75FD' and ports[0].device == '/dev/ttyUSB1'
assert os.access(ports[0].device,os.R_OK|os.W_OK)
PY
  if fuser /dev/ttyUSB* 2>/dev/null; then echo 'Serial port busy'; exit 1; fi
  for pid in $(pgrep -x 'vivado|hw_server|vivado_lab|xsdb|xsct' || true); do
    if ! grep -zFxq "AAML_BOARD_SOURCE=$PWD" "/proc/$pid/environ" 2>/dev/null; then
      echo "Unrelated board process $pid"; exit 1
    fi
  done
}
check_idle
make -C Platform/sw check-env "${opts[@]}"
if [[ -n "${2:-}" ]]; then
  # Resume only after verified programming and a software build failure.
  test ! -e attempt-2/sent
  grep -Fq 'is programmed with a design that has 1 JTAG AXI core' attempt-2/jtag_server.log
  grep -Fq 'attention_norm.o] Error' attempt-2/board.log
  grep -Fq "$2  Platform/build/out.bit" attempt-2/board.log
  echo "$2  Platform/build/out.bit" | sha256sum -c -
  echo 'STAGE resuming after make prog, no UART input issued'
else
  echo 'STAGE make prog'
  make -C Platform prog
fi
sha256sum Platform/build/out.bit
check_idle
echo 'STAGE make run'
# Keep the official uploader's JTAG service inside a private loopback network.
python3 tools/attention/board/uart.py "${opts[@]}"
date -Is
echo 'STAGE complete'
