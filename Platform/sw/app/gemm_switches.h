#ifndef PLATFORM_SW_APP_GEMM_SWITCHES_H_
#define PLATFORM_SW_APP_GEMM_SWITCHES_H_
// GEMM_MOCK gates all code, including the two reference-header hooks.
// GEMM_LEVEL 0 = off, 1 = dot, 2 = int32 tile, 3 = int8 tile.
#ifndef GEMM_RESIDENT_512
#define GEMM_RESIDENT_512 0
#endif
#ifndef GEMM_LANES
#define GEMM_LANES 0
#endif
#ifndef GEMM_FFN1_RESIDENT
#define GEMM_FFN1_RESIDENT 0
#endif
#ifndef GEMM_FFN1_CLAMP
#define GEMM_FFN1_CLAMP 0
#endif
#ifndef GEMM_FFN1_CENTER
#define GEMM_FFN1_CENTER 0
#endif
#ifndef GEMM_FFN1_SKIP
#define GEMM_FFN1_SKIP 0
#endif
#ifndef GEMM_UNIQUE
#define GEMM_UNIQUE 0
#endif
#ifndef GEMM_CONSTANT
#define GEMM_CONSTANT 0
#endif
#ifndef GEMM_PANEL
#define GEMM_PANEL 0
#endif
#ifndef GEMM_AUTO_TRACE
#define GEMM_AUTO_TRACE 0
#endif
#ifndef GEMM_LEVEL
#define GEMM_LEVEL 0
#endif
#ifndef GEMM_TILE
#define GEMM_TILE 32
#endif
#ifndef GEMM_FOLD
#define GEMM_FOLD 0
#endif
#ifndef GEMM_REUSE
#define GEMM_REUSE 0
#endif
#ifndef GEMM_QKV
#define GEMM_QKV 0
#endif
#ifndef GEMM_FFN
#define GEMM_FFN 0
#endif
#ifndef GEMM_BMM_DIRECT
#define GEMM_BMM_DIRECT 0
#endif
#ifndef GEMM_PLAN
#define GEMM_PLAN 0
#endif
#ifndef GEMM_SPARSE_ROWS
#define GEMM_SPARSE_ROWS 125
#endif
#ifndef GEMM_SPARSE
#define GEMM_SPARSE 0
#endif
#ifndef GEMM_WEIGHTS
#define GEMM_WEIGHTS 0
#endif
#endif
