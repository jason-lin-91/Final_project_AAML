# GEMM driver work

- Preserve byte-for-byte TFLM operator outputs. Stop the implementation if the original PC inference fails the five-public-case baseline gate.
- Keep `tflite-micro/` read-only. Put any TFLM overrides under `Platform/sw/tflm_patches/`.
- Keep changes scoped to GEMM and its validation. Leave NPU RTL, other kernels, `build_SoC.tcl`, timing constraints, AXI settings, cycle counters, and the existing make prog, make run, and menu flows alone. Add separate validation scripts as needed.
- Commit on the GEMM work branch. Do not push or change main.
- Give each feature an independent, default-off build switch. All-off must preserve the original behavior.
- Record the original checker, golden and model SHA-256 digests before development. Do not change a checker, golden or tolerance to make a test pass. Record any authorized change and its reason.
- Fix routine failures. After three consecutive unsuccessful fixes for the same item, record the raw errors and skip it. For a board-only mismatch, record the first differing operator and values and stop after three unsuccessful fixes.
- Record tests and raw logs. Label work not performed as 未做, missing measurements as 待量, and estimates as 估算. Run board verification of the GEMM driver only after all PC checks pass. The user separately requested a board run of the original TFLM baseline. Software mock board cycles are not accelerator performance.
