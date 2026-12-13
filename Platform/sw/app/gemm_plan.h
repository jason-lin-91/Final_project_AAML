#ifndef PLATFORM_SW_APP_GEMM_PLAN_H_
#define PLATFORM_SW_APP_GEMM_PLAN_H_

// Opt-in experiment on the SHA-pinned single-subgraph model. See
// tools/gemm/proof for the quantization and consumer proofs. No sample data.
namespace gemm {
namespace live {
constexpr int kConstantMul[] = {24, 108, 150, 234, 276, 318};
inline bool ignored(int op) {
  for (int mul : kConstantMul)
    if (op >= mul-7 && op < mul) return true;
  return false;
}
inline int keep_rows(int op) {
  for (int mul : kConstantMul)
    if (op == mul-7 || op == mul-4 || op == mul-1) return 0;
  if (op == 328 || op == 340 || op == 341) return 1;
  return -1;
}
inline bool bmm(int op) {
  for (int mul : kConstantMul) if (op == mul-1) return true;
  return false;
}
inline int cols(int op) { return bmm(op) ? 125 : (op == 340 ? 2048 : 512); }
// Only payload bytes may be masked. Tensor ID, type, shape and size still match.
inline int prefix(int op, int bytes) {
  if (ignored(op)) return 0;
  if (op >= 328 && op <= 352) return bytes % 125 == 0 ? bytes / 125 : -1;
  return bytes;
}
}  // namespace live
}  // namespace gemm
#endif
