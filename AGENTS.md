# GEMM attention experiments on v1

Work on codex/gemm-attention-v1 based on origin/main 4453172. Commit locally only. No push, merge, board execution or edits to main, RTL, AXI, official runner, MicroGraph, tflite-micro, checker, test cases or models. Mac validation only. This branch replaces the old mock plan with three independent, default-off extensions around GEMM using project operator registration. Keep the v1 kernels and official evaluation flow intact. No per-test answers or trace-fed inference. CPU work within the exact attention or final first-row regions is in scope.

Verify input hashes and original five public samples first. Validate all live bytes and metadata against reference, with explicit scope for removed intermediates and provably unused rows. Check two consecutive rounds of five and extra generated inputs. Document guards, setup, raw results and failures under tools/attention. Board times are unmeasured. Keep checkpoints in tools/attention/STATUS.md.
