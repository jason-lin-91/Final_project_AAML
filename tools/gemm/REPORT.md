# GEMM driver 進度回報

2026-12-12。原版 TFLM 的 Mac 編譯與五筆公開推論完成，課程原有 checker 5/5 通過。
A1 與公開 golden 的 float32 逐 byte 檢查為 0/5。依派工停在 A1。
B、C、25 筆逐 op 驗證與板測均未做。模型與原有 checker、golden 的 SHA-256 均相符。

## A1 結果與重跑

在 repo 根目錄執行 `python3 tools/gemm/check_pc.py`。腳本需要 Python 3.8 以上和 C/C++ compiler，會從暫存目錄乾淨編譯，呼叫既有 fixture 載入和 profile checker，再額外比較每筆輸出的原始 bytes。同一個 interpreter 在第一筆推論前配置 8,000,000-byte arena，保留 checkout 內課程原有的 TFLM patches。此輪在 arm64 Mac 用 Apple Clang 與 `-O2 -ffp-contract=off`。腳本目前以逐 byte 檢查作為 A1 門檻，所以會回傳 1。

| 檢查 | 結果 |
| --- | --- |
| 模型、fixtures/golden、profile checker、runner SHA-256 | 通過 |
| 原版模型編譯及 Invoke | 5/5 |
| 原版 profile checker，既有絕對容許值 0.0001 | 5/5 |
| 原版模型輸出與公開 float32 golden 逐 byte | 0/5，十個 float 的 bits 均不同 |

第一個差異是 `public_test_0` 的 output[0]。原版 `0.0766530782`（`0x3d9cfc4a`），golden `0.0766530037`（`0x3d9cfc40`），絕對差約 7.45 × 10⁻⁸。最大差異出現在 `public_test_2` 的 output[0]。原版 `0.0170340165`（`0x3c8b8aec`），golden `0.0170329995`（`0x3c8b88ca`），絕對差約 1.017 × 10⁻⁶。公開 fixture 中的 float 常值只寫到小數第六位，課程規格頁的示範也顯示 case 2 的第一個值為 Actual 0.017034、Golden 0.017033。這次只量了模型末端輸出，第一個逐 op 差異未做定位。[公開 fixture](../../Platform/sw/models/public_testbench.h#L114) · [原 checker](../../Platform/sw/models/bert_stream_fe_profile.cc#L89) · [課程規格](https://nycu-caslab.github.io/AAML2026/project/final_project.html#golden-test) · [完整推論輸出](evidence/public-baseline.txt)

**需要澤勳決定。** 若 A1 以現有課程 checker 的通過條件驗收，後續可由這份原版 TFLM 生成 25 筆逐 op 的 byte 基準，所有 GEMM 版本對它比對。若公開 golden 也必須逐 byte 相同，維持現行停止點。

## 原版板測嘗試

依澤勳追加的指示，嘗試把原始 commit `5ace82f` 的軟硬體送往 `labpc2`，使用既有 `make prog`、`make run` 和選單 `t` 跑 BERT 公開測資。啟用 `USE_SOFTWARE_CFU=1`，使用 8,000,000-byte arena。SSH 在傳輸前回報 `Operation not permitted`，板測未做，板上 cycles 待量。[SSH 原始輸出](evidence/board-baseline-ssh.log)

在能 SSH 到 `labpc2` 的 Mac Terminal，從本 repo 執行 `bash tools/gemm/run_board_baseline.sh`。腳本會顯示板測 log 的遠端路徑。`main>` 出現後按 `t`。已用模擬的 SSH 和板上工具驗證指令順序、參數及 log 擷取，實際 Vivado 和 FPGA 執行待驗證。[上板腳本](run_board_baseline.sh)

## 各項狀態

| 項目 | 狀態 |
| --- | --- |
| A1 官方 checker | 通過 |
| A1 公開 golden 逐 byte | 失敗 |
| A2 25 筆逐 op 基準，A3 板上 checksum，A4 韌體版本與開關 | 未做 |
| B1 合約，B2 三級 Mock，B3 記帳與同步檢查，B4 RTL vectors | 未做 |
| C1 內積切塊，C2 矩陣塊，C3 zero point 折 bias，C4 int8 寫回 | 未做 |
| C5 Q/K/V 輸入重用，C6 FFN 串接，C7 少算介面 | 未做 |
| 開關組合、反向測試、動態路徑計數、ASan/UBSan | 未做 |
| 板測及板上原始 log | 未做 |
| 指令數、傳輸 bytes、MAC 數 | 待量 |
| 指定 FC 的逐項手算例 | 未做 |

## 已知事實的查核

| 事項 | 驗證結果 |
| --- | --- |
| `cfu_raw_op` 的軟體路徑及三個現有示範 | 確認。`USE_SOFTWARE_CFU=1` 定義 `CFU_SOFTWARE_DEFINED`。非 RISC-V 的硬體巨集也回落到 `software_cfu_raw`。見 [Makefile](../../Platform/sw/Makefile#L71)、[cfu.h](../../Platform/sw/app/cfu.h#L29)、[software_cfu.cc](../../Platform/sw/app/software_cfu.cc#L3)。 |
| INT8 FC 呼叫 `reference/integer_ops/fully_connected.h` | 確認，INT8 weights 路徑呼叫 `reference_integer_ops::FullyConnected`。課程點名的兩個 reference header 由 patches 覆蓋的工作未做。見 [fully_connected.cc](../../tflite-micro/tensorflow/lite/micro/kernels/fully_connected.cc#L109)、[patch 複製規則](../../Platform/sw/Makefile#L279)。 |
| BATCH_MATMUL 的實際 kernel、傳參與 transpose | 確認，現有 patch 先傳 rhs 再傳 lhs。`!adj_y` 時準備轉置後的 rhs，`adj_x` 時轉置 lhs。見 [batch_matmul.cc 的 reference 呼叫](../../Platform/sw/tflm_patches/tensorflow/lite/micro/kernels/batch_matmul.cc#L417)、[Eval transpose](../../Platform/sw/tflm_patches/tensorflow/lite/micro/kernels/batch_matmul.cc#L504)。 |
| 預設 double rounding | 確認原 Makefile 的 defines 與 Mac build 均未開啟 `TFLITE_SINGLE_ROUNDING`。見 [Makefile](../../Platform/sw/Makefile#L63)、[common.h](../../tflite-micro/tensorflow/lite/kernels/internal/common.h#L237)。 |
| FC weights per-channel，現行 kernel 用單一 multiplier | 確認。模型有 358 個 op，50 個 FC 的 weight 都有多個 scale，另有 16 個 BATCH_MATMUL。FC kernel 的量化資料只計算一個 multiplier 和 shift。見 [model-audit.txt](evidence/model-audit.txt)、[fully_connected_common.cc](../../tflite-micro/tensorflow/lite/micro/kernels/fully_connected_common.cc#L55)。 |
| 計時只包 `Invoke()`，`AllocateTensors()` 一次 | 確認。助教允許在 Prepare 前處理屬派工提供的資訊，本輪未獨立驗證。見 [tflm_runner.cc 配置](../../Platform/sw/app/tflm_runner.cc#L53)、[tflm_runner.cc 計時](../../Platform/sw/app/tflm_runner.cc#L75)。 |
| hidden 的長度及 attention mask 連續前綴 | 課程公開規格確認模型長度 125。Hidden 測資長度與 mask 承諾未獨立驗證。 |
| Q/K/V 的輸出 scale 和 zero point | 確認。從模型 graph 依共同 input 辨識八組 Q/K/V，八組內的三個 output scale 彼此不同，zero point 也彼此不同。見 [model-audit.txt](evidence/model-audit.txt)。 |

## 原始紀錄與檔案

- [第一次連結紀錄](evidence/pc-first-link.log.gz) 出現 `micro_test::did_test_fail` 和 `tflite::AllOpsResolver::AllOpsResolver()` 未解析。修正 host 編譯清單，排除測試專用元件。
- [第二次連結紀錄](evidence/pc-second-link.log.gz) 出現 `tflite::testing::IntArrayFromInts(int*)` 未解析，來源為 `MockMicroGraph`。[編譯清單修正前重跑的紀錄](evidence/pc.log.gz) 觀察到同一錯誤。排除測試用 `mock_micro_graph.cc` 和 `kernel_runner.cc` 後，編譯與連結成功。[完整成功建置及推論紀錄](evidence/pc-baseline.log.gz)
- 新增 `AGENTS.md`、`tools/gemm/check_pc.py`、`tools/gemm/public_baseline.cc`、`tools/gemm/baseline_inputs.sha256`、此報告及上列 `tools/gemm/evidence/` 原始紀錄。原始 checkout 為 `5ace82fd26a976fe0d868329087c823f4afa19cc`。
