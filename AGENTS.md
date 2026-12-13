# GEMM driver work

- Preserve byte-for-byte TFLM operator outputs. Stop if the original PC inference fails any of the five course checker cases. Preserve the extra rounded-public-float byte comparison as a separate diagnostic. Validate each candidate byte-for-byte against the original TFLM operator outputs, with the explicit dead-row test exception below.
- Keep `tflite-micro/` read-only. Put any TFLM overrides under `Platform/sw/tflm_patches/`.
- Keep changes scoped to GEMM and its validation. Leave NPU RTL, other kernels, `build_SoC.tcl`, timing constraints, AXI settings, cycle counters, and the existing make prog, make run, and menu flows alone. Add separate validation scripts as needed.
- Commit on the GEMM work branch. Do not push or change main.
- Give each feature an independent, default-off build switch. All-off must preserve the original behavior.
- Record the original checker, golden and model SHA-256 digests before development. Do not change a checker, golden or tolerance to make a test pass. Record any authorized change and its reason.
- Fix routine failures. After three consecutive unsuccessful fixes for the same item, record the raw errors and skip it. For a board-only mismatch, record the first differing operator and values and stop after three unsuccessful fixes.
- Record tests and raw logs. Label work not performed as 未做, missing measurements as 待量, and estimates as 估算. Run board verification of the GEMM driver only after all PC checks pass. The user separately requested a board run of the original TFLM baseline. Software mock board cycles are not accelerator performance.

## GEMM integration review after 9c7c491

- Use explicit project.mk switches for opt-in software validation. Keep the official runner, MicroGraph, model, menu and evaluation commands unchanged. Do not rely on diagnostic hooks for node identity, configuration or sample resets. Default-off remains the stock path.
- Validate two five-sample runs in one process. Use the unmodified runner and graph with a separate observer for operator evidence. Record the original checker independently of dispatch. No board execution or integration with RTL in this round.
- Freeze host microkernel tuning. Report Mac NEON FC+BMM operator time alongside all-operator time, separately from Invoke. Verify performance claims against raw measurements and name the specific compiler, ISA and configuration.
- The first proposed RTL handoff is minimal (L2, tile 64, fold only). Verify the same matrices before enabling the input-dependent reductions in handoff. Both profiles are software mocks.
- Keep the fixed 32-bit command layout and its offset tests in sync. Only a synchronous software decoder is allowed in this mock. Host address identifiers, cache ownership checks and instruction numbers cannot establish hardware compatibility.
- Full byte comparison is mandatory for all unmasked work and all exact-preservation tests. For explicitly requested dead-row experiments only, require a pinned-graph proof, metadata equality, exact bytes of every live output and the unchanged course checker. Never use a trace as an inference input outside the isolated preservation test. Leave unproved layers fully active. Keep separate logs of the scope and number of ignored bytes.
- Offline board comparisons require a clean overlay, a matching manifest and the corresponding Git sources. A table-enabled diagnostic also needs the pinned proof and live-prefix hashes. Record any masked comparison explicitly. Do not treat host, mock, hash instrumentation or CPU cost estimates as board performance.
