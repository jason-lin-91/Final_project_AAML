# Opt-in software-only L2 profile. Copy to Platform/sw/project.mk in a clean build.
MODEL_FILE := bert_medium_int8.tflite
MODEL_PROFILE := bert_stream_fe
TENSOR_ARENA_SIZE := 8000000
USE_SOFTWARE_CFU := 1
GEMM_FLAGS := -DGEMM_MOCK=1 -DGEMM_LEVEL=2 -DGEMM_TILE=64 -DGEMM_FOLD=1
APP_DEFINES += $(GEMM_FLAGS)
%.o: CXXFLAGS += $(GEMM_FLAGS)
