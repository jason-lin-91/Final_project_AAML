# Official Platform make run defaults. Match the a96905b board measurement.
MODEL_FILE := bert_medium_int8.tflite
MODEL_PROFILE := bert_stream_fe
TENSOR_ARENA_SIZE := 8000000
USE_SOFTWARE_CFU := 0

APP_DEFINES := -DATTENTION_FIXED=1 -DATTENTION_LUT=1 -DATTENTION_TAIL=1 \
               -DATTENTION_LAYOUT=1 -DATTENTION_NORM=1 -DUSE_NPU=1

# sw/Makefile assigns ARCH_FLAGS after reading this file. Keep its RV32 ABI
# and disable contraction for both the app and TFLM, as in the measured build.
ifneq ($(origin ARCH_FLAGS),command line)
override ARCH_FLAGS := -march=rv32im -mabi=ilp32 -mcmodel=medany -ffp-contract=off
endif
