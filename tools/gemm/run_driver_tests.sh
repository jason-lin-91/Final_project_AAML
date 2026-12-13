#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
build=Platform/build/gemm-unit
mkdir -p "$build"
"${CXX:-c++}" -std=c++11 -Wall -Wextra -Werror -O1 -g \
  -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer \
  -IPlatform/sw/app -isystem tflite-micro -isystem tflite-micro/third_party/gemmlowp \
  -isystem tflite-micro/third_party/flatbuffers/include -isystem tflite-micro/third_party/ruy \
  -DCFU_SOFTWARE_DEFINED -DGEMM_MOCK=1 \
  Platform/sw/app/{gemm_mock,gemm_driver,software_cfu}.cc tools/gemm/driver_test.cc \
  -o "$build/driver_test"
"$build/driver_test"
