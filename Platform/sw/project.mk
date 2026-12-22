# Official Platform make run defaults. Keep the five v3 optimizations.
MODEL_FILE := bert_medium_int8.tflite
MODEL_PROFILE := bert_stream_fe
TENSOR_ARENA_SIZE := 8000000
USE_SOFTWARE_CFU := 0

ATTENTION_TABLE ?= 1
ATTENTION_CFU ?= 1
ATTENTION_EMBED ?= 1
# Default to the measured pair. Use explicit 0 overrides for ablations.
ATTENTION_PACK_SUM ?= 1
ATTENTION_QK ?= 1
# V6 ablations share the same hardware. Each software build starts clean.
ATTENTION_OVERLAP ?= 1
ATTENTION_NORM_STATS ?= 1
# TFLM kernels use CXXFLAGS without APP_DEFINES. APP_CXXFLAGS is expanded
# globally, so the object-specific variable below only adds the kernel flag.
ifeq ($(ATTENTION_OVERLAP),1)
%.o: CXXFLAGS += -DATTENTION_OVERLAP=1
endif
APP_DEFINES := -DATTENTION_FIXED=1 -DATTENTION_LUT=1 -DATTENTION_TAIL=1 \
               -DATTENTION_LAYOUT=1 -DATTENTION_NORM=1 -DUSE_NPU=1 \
               -DATTENTION_OVERLAP=$(ATTENTION_OVERLAP) -DATTENTION_NORM_STATS=$(ATTENTION_NORM_STATS) \
               -DATTENTION_EMBED=$(ATTENTION_EMBED) \
               -DATTENTION_PACK_SUM=$(ATTENTION_PACK_SUM) -DATTENTION_QK=$(ATTENTION_QK) \
               -DATTENTION_TABLE=$(ATTENTION_TABLE) -DATTENTION_CFU=$(ATTENTION_CFU)

# sw/Makefile assigns ARCH_FLAGS after reading this file. Keep its RV32 ABI
# and disable contraction for both the app and TFLM, as in the measured build.
ifneq ($(origin ARCH_FLAGS),command line)
# TFLM diagnostics use __FILE__. Keep host checkout paths out of main.bin.
override ARCH_FLAGS := -march=rv32im -mabi=ilp32 -mcmodel=medany -ffp-contract=off \
                       -ffile-prefix-map=$(abspath ..)=Platform
endif
