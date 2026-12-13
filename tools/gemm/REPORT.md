# GEMM driver 驗證報告

## 第四輪 · 2026-12-13

**Mac GEMM 本輪實測 11.16×。第一次硬體對接改用 L2 的 handoff。** 原版 `5ace82f`，修正前 `dd8620a`，driver 與 mock `3f65893`，診斷派工檢查 `dabf313`，獨立計時複核 `a7ecb90`。五筆 FC+BMM 中位數從 1,054.97 ms 降到 94.54 ms。全算 planner 與未註冊 callback 的 wide 都做 11,096,170,880 次有效乘加。兩者逐輪互有勝負，不能認定查表零成本。[原始數據複核](evidence/guard/planner/recheck.log) · [本輪條件與限制](GUARD.md) · [第一次對接](TEAM_HANDOFF.md)

[20 組 × 25 筆](evidence/guard/mock-pc/summary.csv)逐 op 對照、4 項故障、[10 組 sanitizer](evidence/guard/mock-san/summary.csv)、[9 組額外測資](evidence/guard/stress/summary.csv)、[離線韌體 handoff](evidence/guard/scalar/recheck.log)均通過。沒有合併或修改 RTL。真實少算表、RTL、RISC-V 與候選上板未做，板上倍率待量。下一步是獨立複審，之後再向組員確認介面與容量。

## 第三輪 · 2026-12-13

**第三輪選用 wide。硬體對接請以第四輪為準。** 工作分支實作 `21fa820`，原版參考 `5ace82f`。五筆 GEMM 的中位數從 pure 的 1,164.65 ms 降到 99.19 ms，為 **11.74×**。同批 fast64 為 124.84 ms，這次再快 **1.26×**，12 輪勝 11 輪。第一批七輪篩選看見的最高 15.01× 有順序與主機波動疑慮，主結果採[四組各位置平衡的 12 輪](evidence/ffn1/confirm/summary.csv)。[全部數據、兩種跳零與重跑](FFN1.md)

[15 種正常設定](evidence/ffn1/mock-pc/summary.csv)各 25 筆 × 358 個 op 逐 byte 比對、四項錯誤攔截、[五組 sanitizer](evidence/ffn1/mock-san/summary.csv)均通過。另跑[純 C++ 主機診斷](evidence/ffn1/scalar/build.log)，5/5 通過。兩個版本的 TFLM 均出現相同的格式警告，未修改。這輪只做 GEMM 軟體 mock，未連線、未上板、未動 NPU.v、未 merge 或 push。板上 GEMM 和 Invoke 倍率待量。下一步等硬體端確認可重用的槽位、回傳格式與是否真能跳零，再於整合分支用同一批測資測量。[分工方式](TEAM_HANDOFF.md)

## 第二輪 · 2026-12-13

第二輪 `1f45218` 的 fast64 在 Mac 單工實測 GEMM 為 pure 的 **10.78×**，較同輪 group32 快 **4.76×**。公開五筆有效 MAC 減 32.22%，FPGA 倍率待量。[完整條件、代價及重跑](FAST.md)
[15 種設定](evidence/fast/mock-pc/summary.csv)各 25 筆逐 byte 比對、四項故障和[四組 sanitizer](evidence/fast/mock-san/summary.csv)均通過。關閉主機 SIMD 的 [reduce64 診斷版](evidence/fast/scalar/build.log)在 host 通過五筆，計數與 fast64 一致。未連線、未改 RTL、未 merge 或 push。需等 NPU 可用後同板比較 group64 和 reduce64。

## 第一輪 · 2026-12-13

**PC 的 22 種正常設定各通過 25 筆，每筆 358 個算子逐 byte 相同。** 原始碼為工作分支 `c317676`，原版為 `5ace82f`。詳見[效能結果](RESULTS.md)、[互動比較](evidence/compare.html)、[論文筆記](PAPERS.md)和[重跑說明](README.md)。
[Mac 單工計時](evidence/host/summary.csv)的 group32 相對 pure，五筆 GEMM 中位數從 3.347 秒降至 1.394 秒，約 2.40×。
公開五筆以 64 列一組做 FFN 精確跳零，對照 32×32 int8 mock，少 22.84% 乘加、77.65% 已列帳的邏輯資料量。[完整記帳](evidence/account.csv)
原版板測 5/5，合計 263,304,313,514 Invoke cycles。新版本僅做軟體 mock 與離線驗證，未動 NPU.v、未合併、未 push。**板上 GEMM 與整體倍率待量。**

## A1 結果與重跑

在 repo 根目錄執行 `python3 tools/gemm/check_pc.py`。腳本需要 Python 3.8 以上和 C/C++ compiler，會從暫存目錄乾淨編譯，呼叫既有 fixture 載入和 profile checker，再額外比較每筆輸出的原始 bytes。同一個 interpreter 在第一筆推論前配置 8,000,000-byte arena，保留 checkout 內課程原有的 TFLM patches。此輪在 arm64 Mac 用 Apple Clang 與 `-O2 -ffp-contract=off`。腳本目前以逐 byte 檢查作為 A1 門檻，所以會回傳 1。

| 檢查 | 結果 |
| --- | --- |
| 模型、fixtures/golden、profile checker、runner SHA-256 | 通過 |
| 原版模型編譯及 Invoke | 5/5 |
| 原版 profile checker，既有絕對容許值 0.0001 | 5/5 |
| 原版模型輸出與公開 float32 golden 逐 byte | 0/5，十個 float 的 bits 均不同 |

第一個差異是 `public_test_0` 的 output[0]。原版 `0.0766530782`（`0x3d9cfc4a`），golden `0.0766530037`（`0x3d9cfc40`），絕對差約 7.45 × 10⁻⁸。最大差異出現在 `public_test_2` 的 output[0]。原版 `0.0170340165`（`0x3c8b8aec`），golden `0.0170329995`（`0x3c8b88ca`），絕對差約 1.017 × 10⁻⁶。公開 fixture 中的 float 常值只寫到小數第六位，課程規格頁的示範也顯示 case 2 的第一個值為 Actual 0.017034、Golden 0.017033。公開 golden 只提供最終輸出，無逐 op 資料可溯源。[公開 fixture](../../Platform/sw/models/public_testbench.h#L114) · [原 checker](../../Platform/sw/models/bert_stream_fe_profile.cc#L104) · [課程規格](https://nycu-caslab.github.io/AAML2026/project/final_project.html#golden-test) · [完整推論輸出](evidence/public-baseline.txt)

**本輪採用的驗收方式。** 保留上述 0/5 和失敗紀錄，未放寬任何 tolerance。以五筆課程 checker 驗原版能否進入開發，再以每個算子的原版 bytes 驗證候選。模型、公開測資、checker 與 runner 的校驗見[雜湊清單](baseline_inputs.sha256)與[驗證紀錄](evidence/mock-unit/host.log)。

## 原版板測（2026-12-13，台北時間）

**五筆公開測資全部 PASS，總計 263,304,313,514 Invoke cycles。** 65 MHz 下約 4,050.836 秒，平均每筆 810.167 秒。只計 [Invoke](../../Platform/sw/app/tflm_runner.cc#L82) 的時間。實際硬體加速倍率待量。[UART 文字摘錄](evidence/final-baseline-20261212T155844Z-27746/uart.txt)可直接閱讀，[完整原始 log](evidence/final-baseline-20261212T155844Z-27746/board-baseline.log)保留上板、重試與傳輸紀錄。

| 測資 | 課程 golden | Invoke cycles | 秒，依 cycles 換算 |
|---|---|---:|---:|
| [public_test_0](evidence/final-baseline-20261212T155844Z-27746/board-baseline.log#L1637) | PASS | 52,662,757,035 | 810.196 |
| [public_test_1](evidence/final-baseline-20261212T155844Z-27746/board-baseline.log#L1651) | PASS | 52,663,791,728 | 810.212 |
| [public_test_2](evidence/final-baseline-20261212T155844Z-27746/board-baseline.log#L1665) | PASS | 52,662,286,710 | 810.189 |
| [public_test_3](evidence/final-baseline-20261212T155844Z-27746/board-baseline.log#L1679) | PASS | 52,660,629,276 | 810.164 |
| [public_test_4](evidence/final-baseline-20261212T155844Z-27746/board-baseline.log#L1693) | PASS | 52,654,848,765 | 810.075 |
| [板上總計](evidence/final-baseline-20261212T155844Z-27746/board-baseline.log#L1700) | 5 PASS / 0 FAIL | 263,304,313,514 | 4,050.836 |

- 來源為 [`5ace82fd26a976fe0d868329087c823f4afa19cc`](evidence/final-baseline-20261212T155844Z-27746/board-baseline.log#L1493)，使用 [`9194373` 的腳本](run_board_baseline.sh)，`bert_medium_int8.tflite`、`bert_stream_fe`、8,000,000 bytes arena、[`USE_SOFTWARE_CFU=1`](evidence/final-baseline-20261212T155844Z-27746/board-baseline.log#L1591)。[四項輸入雜湊](evidence/final-baseline-20261212T155844Z-27746/build-verification.txt#L4)和[預先紀錄](baseline_inputs.sha256)核對過。重連後 [out.bit 與 main.bin](evidence/final-baseline-20261212T155844Z-27746/usb-port-recovery.log#L21) 也核對一致。
- [官方燒錄成功](evidence/final-baseline-20261212T155844Z-27746/board-baseline.log#L1564)後由 `make run` 重新編譯並上傳，看到 [`main>` 後只送一次 `t`](evidence/final-baseline-20261212T155844Z-27746/board-baseline.log#L1619)。逐筆核對兩個輸出、狀態及時脈，五筆獨立相加與板上 summary 一致。每筆時間和總時間機器輸出均為截斷的整數 ms。04:19 返回選單後 Ctrl-C 正常離開，本次工作啟動的 Vivado、JTAG 相關程序已結束，USB 與 UART 已釋放。
- 遠端 `labpc2:~/aaml/final-baseline-20261212T155844Z-27746/board-baseline.log` 與本機原檔共 4,465,814 bytes，SHA-256 均為 `a4356462a75cac3e933767773b763698ab96641f181daf9047db1764d633a228`。原始 log 混用換行及傳輸進度控制字元，僅對此檔停用 Git 文字轉換。UART 摘錄從功能驗證標題至總時間，只將 CRLF 轉成 LF。
- 板上採[課程原始容許值](../../Platform/sw/models/bert_stream_fe_profile.cc#L104)。例如 [public_test_2](evidence/final-baseline-20261212T155844Z-27746/board-baseline.log#L1665) 顯示 0.017034 與 0.017033，判定 PASS。這份結果不解除上方 A1 的額外逐 byte 停止點，也未測新硬體。後續可看[效能方案](PERFORMANCE.md)與[分工、介面和合併順序](TEAM_HANDOFF.md)。

### 重試歷程

- 第一次沙箱內 SSH 回報 `ssh: connect to host 140.113.213.93 port 22: Operation not permitted`，沙箱外同一指令回傳 `hsun-MS-7C02`。在 PTY 執行腳本，遠端用 tmux 防斷線。前兩次在隔離網路環境中，Vivado 讀取主機資訊時中止。保留 [第一次 log](evidence/final-baseline-20261212T155103Z-27539/board-baseline.log)、[第一次 crash](evidence/final-baseline-20261212T155103Z-27539/hs_err_pid2662029.log)、[第二次 log](evidence/final-baseline-20261212T155544Z-27673/board-baseline.log)、[第二次 crash](evidence/final-baseline-20261212T155544Z-27673/hs_err_pid2663761.log)。
- `make prog` 改回原生環境，僅在 `make run` 以臨時 network namespace 限制 [JTAG 服務](../../Platform/hw/jtag_server.tcl) 只能透過 localhost 使用。未修改官方檔案。原設計有 [BD 位寬警告](evidence/final-baseline-20261212T155844Z-27746/board-baseline.log#L136)，Vivado 2024.1 [產生 bitstream](evidence/final-baseline-20261212T155844Z-27746/board-baseline.log#L1311)，[WNS 0.601 ns](evidence/final-baseline-20261212T155844Z-27746/board-baseline.log#L1365)。[第一次燒錄](evidence/final-baseline-20261212T155844Z-27746/board-baseline.log#L1414)與[第一次重試](evidence/final-baseline-20261212T155844Z-27746/board-baseline.log#L1489)出現 `ERROR: [Labtoolstcl 44-469] There is no current hw_target.`。等待連線期間另行執行同參數的 [sw_build](evidence/final-baseline-20261212T155844Z-27746/sw-build.log)，[退出碼 0](evidence/final-baseline-20261212T155844Z-27746/sw-build.exit)，已核對原版模型完整嵌入。
- [兩次 USB 重連](evidence/final-baseline-20261212T155844Z-27746/usb-reconnect.log)過程有 [can't set config #1, error -32](evidence/final-baseline-20261212T155844Z-27746/usb-reconnect-2.log#L34)。使用者執行單埠重連後，[03:02:54 恢復同一 Digilent 序號及 UART](evidence/final-baseline-20261212T155844Z-27746/usb-port-recovery.log#L3)。既有目錄採腳本內同一套命令再次執行 `make prog`、`make run`，以 `tee -a` 追加紀錄。確認最終原檔開頭逐 byte 保留 `f1b672f` 的兩次燒錄失敗紀錄，成功輪從[第 1493 行](evidence/final-baseline-20261212T155844Z-27746/board-baseline.log#L1493)開始。

## 2026-12-13　GEMM mock 驗收

使用 `bash tools/gemm/run_pc_all.sh tools/gemm/evidence` 完成主套件。參考來源用本機 Git archive 抽取原版，和候選分開建置。先驗 5 筆公開測資，再依 [固定種子 0x41414d4c 和 20 種長度](suite_main.cc#L29) 產生合成輸入。每次都比對輸入內容、輸出 ID、型別、維度與每一個 byte。先後使用同一個 interpreter，能抓到上一筆殘留的資料。[比較實作](suite_main.cc#L44)及[建置腳本](pc_suite.py)

| 項目 | 實際結果 |
|---|---|
| A1 原版課程 checker | Mac 與原版板測各 5/5。[Mac](evidence/mock-pc/reference.log)、[原版 UART](evidence/final-baseline-20261212T155844Z-27746/uart.txt)。與公開文字常數額外逐 byte 檢查仍為 0/5 |
| A2 逐 op 基準 | 8,950 個輸出及 50 個輸入 [SHA-256 清單](evidence/mock-pc/reference.csv)，輸出另附 FNV-1a32 |
| A3、A4 診斷韌體 | [all 純 C++](evidence/mock-board-host/all/build.log)、[sprint](evidence/mock-board-host/sprint/build.log) 的 staged host 原版和候選各 5/5，各 1,790 條 hash 和 metadata 相符。七個[合成反測](evidence/mock-board-host/negative.log)抓到問題。真實 RISC-V 編譯與新板測未做 |
| B1–B4 | [指令、上限、同步與記帳合約](MOCK.md)，[三級向量](evidence/mock-unit/vectors.json)與[原生、scalar、sanitizer 測試](evidence/mock-unit/host.log)通過。RTL 驗證未做 |
| C1–C4 | [dot](evidence/mock-pc/dot.log)、[tile](evidence/mock-pc/tile.log)、[fold](evidence/mock-pc/fold.log)、[int8](evidence/mock-pc/int8.log) 各 25/25。含 [Prepare 安全界線與真實 FC 手算](README.md) |
| C5–C7 | [QKV](evidence/mock-pc/qkv.log)每筆 8 次載入與 16 次重用。[FFN](evidence/mock-pc/ffn.log)每筆 8 對串接，後續 8 次取回先前算好的結果。[plan](evidence/mock-pc/plan.log)預設全算。三者各 25/25。[手寫測試表](evidence/mock-unit/driver.log)在三級各驗全跳、只算第 0 列、第 1 列和無效表回退 |
| 其他組合 | [21 種正常設定與 4 個故障](evidence/mock-pc/summary.csv)，另驗 [all8](evidence/mock-pc/all8.log) 25/25，合計 196,900 個候選 op 輸出。pure 未編入 mock，off 不派工。啟用版每筆命中 50 FC、16 BMM。all 優先串接，sparse 另由 sprint、group 系列驗證 |
| 安全與可重現性 | [ASan + UBSan](evidence/mock-san/summary.csv) 的 all、sprint、group16 各 5/5，與 release 計數相同。未省略 sanitizer 錯誤。原 TFLM 的 printf 格式編譯警告保留在[建置紀錄](evidence/mock-pc/candidate-build.log) |
| 乘加交叉檢查 | [獨立讀取原版 trace](sparsity.py)逐筆逐層推算，和[候選命令計數](evidence/by-sample.csv)相符。[驗證程式](account.py)會檢查所有 25 筆的實算加略過 MAC 均為 3,273,991,168 |
| 仍待確認 | [組員合約](TEAM_HANDOFF.md)的片內容量、stride 單位、指令、同步與時序。現階段沒有需澤勳批准的合併操作 |

套件每次執行時的逐 op 時間另外封裝為 [PC 原檔](evidence/mock-pc/profiles.tar.gz)與 [sanitizer 原檔](evidence/mock-san/profiles.tar.gz)，已解開逐個核對。該輪部分案例平行執行，時間只供診斷。倍率使用獨立的[單工實驗](host_bench.py)。

### 四項刻意故障

故障限測試程式啟用，退出非零才符合預期。全部在 sample 0、op 17 命中，正常重跑的 [all](evidence/mock-pc/all.log) 完成 25 筆。

| 注入 | 原始錯誤摘要 |
|---|---|
| [shift +1](evidence/mock-pc/fault_shift.log) | tensor 167 byte 0，0xf8 → 0xf3，退出 3 |
| [漏 bias](evidence/mock-pc/fault_bias.log) | tensor 167 byte 3，0xf0 → 0xef，退出 3 |
| [少算最後一項 K](evidence/mock-pc/fault_tail.log) | tensor 167 byte 3，0xf0 → 0xef，退出 3 |
| [撤掉輸入同步](evidence/mock-pc/fault_sync.log) | `GEMM_ERROR fault_sync sample=0 op=17 submit missing publish`，退出 4 |

### 本輪改動

- `Platform/sw/app/` 新增 gemm_driver、gemm_mock、gemm_switches，並在 software_cfu.cc 加入預設關閉的 dispatch。
- `Platform/sw/tflm_patches/` 只動 FC、BMM 的兩個 micro kernel 與兩個 reference header，保留原路徑。同步在 repo 的 [AGENTS.md](../../AGENTS.md) 說明原版 checker 與逐 op 診斷的門檻。未變更 tflite-micro、原 Makefile、runner、模型、checker、golden、硬體或官方流程。
- `tools/gemm/` 加入 PC harness、driver / mock 測試、原版 trace 分析、記帳與比較、[診斷工具](BOARD_CHECK.md)、論文筆記和證據。完整程式清單可用 `git show --stat c317676` 查看。兩個 host 韌體驗證發生在 commit 之前，manifest 如實記為 fac2bbb 加未提交檔，已核對[all](evidence/mock-board-host/all/manifest.json)與[sprint](evidence/mock-board-host/sprint/manifest.json)列出的全部 10 個 overlay 和 3 個診斷工具 SHA-256 與 c317676 一致。

## 已知事實的查核

| 事項 | 驗證結果 |
| --- | --- |
| `cfu_raw_op` 的軟體路徑及三個現有示範 | 確認。`USE_SOFTWARE_CFU=1` 定義 `CFU_SOFTWARE_DEFINED`。非 RISC-V 的硬體巨集也回落到 `software_cfu_raw`。見 [Makefile](../../Platform/sw/Makefile#L71)、[cfu.h](../../Platform/sw/app/cfu.h#L29)、[software_cfu.cc](../../Platform/sw/app/software_cfu.cc#L3)。 |
| INT8 FC 呼叫 `reference/integer_ops/fully_connected.h` | 確認，INT8 weights 路徑呼叫 `reference_integer_ops::FullyConnected`。本輪在 patches 加入 [GemmFc](../../Platform/sw/tflm_patches/tensorflow/lite/kernels/internal/reference/fully_connected.h#L34)、[GemmBmm](../../Platform/sw/tflm_patches/tensorflow/lite/kernels/internal/reference/batch_matmul.h#L34) 並由驗證版呼叫。見 [fully_connected.cc](../../tflite-micro/tensorflow/lite/micro/kernels/fully_connected.cc#L109)、[patch 複製規則](../../Platform/sw/Makefile#L279)。 |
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

## 第五輪進行中

從 9c7c491 驗證外部審查。依序處理正式 runner 生命週期、最小 L2、固定命令格式、少算表及驗證、來源核對與效能限制。只做本機，無 RTL、上板、merge 或 push。暫存 Platform/build/integration，保留 tools/gemm/evidence/integration。原始四檔 SHA 核對成功。正式流程的選用設定由 project.mk 提供，保持全關預設。

舊版只在第一筆重設確實於第二筆 op 17 FC index 停止，舊版亦接受 dirty 及換 HEAD。新的 minimal 25 筆逐 op 通過，每筆命令固定 1,545。正式 runner 純版在同一程序兩輪 5/5，觀測建置中。下一步讓 mock 只接收固定格式。原版 9c7c491 的 Linux 測試在本機 Docker gcc:11 斷網隔離副本執行，輸出 Platform/build/claude-timing/linux。

固定格式已接到 mock，核心測試通過，補強欄位拒絕測試中。第一輪 counters、observed 的 2 × 5 逐筆驗證通過，off 編譯中。第 4 項開始，bash tools/gemm/proof/proof.sh tools/gemm/evidence/integration/proof 取得 Prepare 參數與活資料範圍，測試暫存 Platform/build/gemm-proof。全算及保留正確值一律全比，僅垃圾值與不複製實驗依已證明的下游範圍比對。

初版 handoff_dead 的跳算、遮罩與 checker 已進入整模型驗證。開始 6 組 × 5 種表和回歸組的 pc_suite.py，主控台 Platform/build/integration/release.log，原始紀錄 tools/gemm/evidence/integration/pc。未做上板。

Wire 已通過 host、scalar、ASan+UBSan，正式圖測試關閉版和開啟版各 3580 op 全比成功。六個 MUL 常數由原版 Prepare 全 256 值及 graph 消費者分析證實，mask 限制於測試。用整合後的來源重新驗收 python3 tools/gemm/native_flow.py --pc tools/gemm/evidence/integration/pc --out tools/gemm/evidence/integration/native-final --jobs 3，主控台 Platform/build/integration/native-final.log。
