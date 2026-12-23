# BERT-Medium 加速器

**V6 預設版 2c9b8de 實板 5/5，五筆 Invoke 累計 622,700,666 cycles ÷ 65 MHz = 9.580 秒。** [四輪原始紀錄與限制](tools/attention/evidence/v6/README.md)。同硬體兩項關閉為 11.470 秒，合開少 16.47%。未測隱藏資料。

[V6](tools/attention/v6/README.md) 預設在寫回上一塊矩陣時開始算下一塊，並在硬體上統計正規化的逐列資料。[課程評測](https://nycu-caslab.github.io/AAML2026/project/final_project.html#submission) 使用標準 make 目標。應用程式與 TFLM 物件各自取得預設設定。完整寫回重疊單開尚未獨立測量。

**前一版 410101d 已上板。公開五筆 5/5，750,231,923 cycles ÷ 65 MHz = 11.542 秒。** 這是一輪正式 Invoke 計時，未測隱藏資料。[逐筆數據、SHA 對照與原始板測記錄](tools/attention/evidence/final-default/README.md)。本輪重新合成的 out.bit SHA-256 為 `2a3da125891eda0dffef08465bb9eb3ff5df7daa9d6eacf3ca20bfdf47aff5b5`。

本分支以組員的 `feat/non-gemm-acceleration`（`d362173`）為基底，保留其八個通用 kernel 檔案，接上 `6fa56dc` 的矩陣運算、Attention、14 段正規化和 256 KiB NPU。正式 runner 保持課程原版，沒有逐算子計時探針。組員的 [Non-GEMM 開發紀錄](docs/non_gemm_history.md) 和[上一版個人實驗](tools/attention/v4/README.md)各有獨立的測量條件，[整合版及係數重用的板測與限制](tools/attention/v5/README.md)分別列出各次實測。

## 執行

在乾淨副本載入課程工具鏈並確認板子空閒，從專案根目錄執行

```sh
cd Platform
make prog && make run
```

`make prog` 燒錄硬體，`make run` 編譯並載入軟體。看到 `main>` 輸入一次 `t` 跑五筆。V5 與 V6 的加速均已預設啟用，不必加參數。設定在 [project.mk](Platform/sw/project.mk)，使用原始 BERT-Medium INT8、8,000,000 bytes arena 與 65 MHz。評測口徑是五筆 Invoke 累計 cycles 除以 65,000,000。

## 啟動與錯誤處理

- 記憶體配置有一項調整。[連結腳本](Platform/sw/runtime/linker.ld)把小型靜態變數（含 libc 的 .sbss）併入原有的啟動清零範圍。保留原 DDR、heap、stack 容量、模型與評分流程。
- 註冊時用模型長度和 CRC 檢查專用路徑。模型不匹配會顯示警告，沿用一般 kernel（其中可含 NPU）。這項防護不能修復已損壞的模型。
- 上板時另列 model_check_cycles，以及 extra_prepare_cycles。後者只累計已掛接算子執行額外準備邏輯的週期，不含原算子 Prepare 或完整 AllocateTensors。410101d 分別為 11.520 秒與 5.352 秒，均在 Invoke 前完成。
- 一般全連接與批次矩陣乘法在每個分塊 WAIT 後讀 STATUS。閒置且回報錯誤時，CPU 從輸入重算受影響的矩陣。若仍為 BUSY，停止執行以免並行寫入。阻塞中的 WAIT 指令本身仍無軟體逾時。專用 Attention 路徑保持原有報錯方式。
- project.mk 將編譯器記入的 Platform 絕對路徑縮成相對路徑，避免不同工作目錄改變 TFLM 的診斷字串。工具鏈與物件連結順序仍可能影響二進位內容。

## 計算與初始化

預設 `ATTENTION_EMBED=1` 將輸入相加到正規化的 11 個算子（op 6–16）也改為逐列融合，共 15 段。兩個輸入都讀取各自的 125 列，Prepare 依這一段自己的量化參數建立表。第一個 ADD 執行整段計算，最後一個 ADD 才寫回輸出。若模型或參數不符合條件，則保留原有 kernel。要單獨看這項差異，在另一份乾淨副本改用 `make prog && make run ATTENTION_EMBED=0`，其餘設定一致。

八層中有六層可以共用每個位置的注意力結果，另兩層使用計數查表。分類尾端只計算需要的首列。保留全部位置對 Attention 的貢獻。投影後的殘差和正規化合併逐列計算，使用四路 INT8 指令，保留每一步捨入。

註冊時先檢查模型，Prepare 用量化參數驗證固定分數，透過 Softmax 與合成整數建立查表，依 gamma 分組建立縮放表。每筆推論在 Invoke 檢查遮罩及計算當筆平均與變異數。模型、權重、測資和評分程式保持原樣。

正規化使用同一列內的量化平均與反標準差作鍵，一段內有相同鍵的列共用縮放與偏移。逐欄的輸入乘法與最終加法逐次執行，每段只用本次有效的鍵。只在四路指令路徑使用，額外靜態空間 189 KiB。

## 整合驗證

在 Mac 上，[關閉與開啟輸入融合](tools/attention/evidence/combined/summary.json)各通過兩輪 5/5，另以 25 筆逐節點比對。兩版保留相同的八份組員修改。額外的[呼叫紀錄](tools/attention/evidence/combined/visits.json)顯示每次推論進入組員加速分支的次數從 23 降到 15。少掉的 8 次都在 op 6–16，改由整段融合完成。這個次數不能換算為秒數。各版收益有重疊，需在同一硬體實測兩個設定才可歸因。

從專案根目錄執行下列離線測試，使用一組新的輸出目錄。[記錄與範圍](tools/attention/evidence/combined/README.md)另列各項比對覆蓋率。

```sh
python3 -B tools/attention/v5/gemm_status.py
python3 -B tools/attention/combined.py --out Platform/build/combined-test
python3 -B tools/attention/peer_usage.py --out Platform/build/peer-test
python3 -B tools/attention/v4/pairs.py --embed --all
python3 -B tools/attention/v4/packed/run.py --vectors Platform/build/attention/v4-embed-all/vectors.txt
```

## V5 候選與分工

GEMM 計算矩陣乘積，LayerNorm 處理每列的平均、變異與縮放。組員的八份一般算子修改都保留。本分支另研究如何少送矩陣乘法、加速結果交給下一層時的正規化、讓上一次的寫回與下一次乘法並行。

[同硬體六輪驗證與簡報說法](tools/attention/v5/SW_PAIR.md)。`ATTENTION_PACK_SUM=1` 分組加總正規化的殘差，`ATTENTION_QK=1` 省去能事先證明結果的注意力分數列。兩項合開在 1e85551 實測五筆 **11.592 秒、5/5**，兩項關閉為 12.895 秒。現在的預設已對齊合開設定。[乾淨副本檢查](tools/attention/v5/check_defaults.py)核對預設與顯式開關。上述秒數屬於修正前的四組對照。[獨立硬體修改](tools/attention/v5/overlap.patch) 未套入 V5。V6 使用另加控制位元的版本。[方法與重跑](tools/attention/v5/README.md)。

---

> 以下為 Non-GEMM 分支（`feat/non-gemm-acceleration`）的紀錄，數字是合併前在該分支上量測的，不代表合併後的結果。

# Non-GEMM 加速工作紀錄（branch: `feat/non-gemm-acceleration`）

> 本節記錄「做了哪些改動」與「對應的改善」。**簡報請看 §0；§1–§7 是詳細紀錄。§1–§6 的數字為 2026-12-21～22 在 Arty A7-100T 上的實測**
> （NPU v1 bitstream、65 MHz、BERT-Medium INT8、5 筆 public test）。
> 原始資料：[`docs/profile_baseline_npu_v1.txt`](docs/profile_baseline_npu_v1.txt)。

## 0. 簡報摘要：Non-GEMM 的重大改動（PPT 用）

**分工：** 本分支只負責 Non-GEMM。GEMM（FC、BatchMatMul 的 NPU 硬體與 kernel）由其他組員負責，未修改。

### 投影片 1：問題

- 平台 Arty A7-100T（65 MHz、RV32IM），模型 BERT-Medium INT8。
- 有了 NPU v1 之後，單筆推論仍要 **55.05 s**，其中 **Non-GEMM 佔 52.8 s（95.8%）**。
- 瓶頸集中在 Softmax、Add、Mul、Mean、Sub、SquaredDifference。

### 投影片 2：原則

- 先量測再優化：自製 per-op cycle profiler，上板取得 358 個 op 的耗時。
- 不犧牲正確性：輸出和原版 TFLM 逐位元相同，每階段上板 5/5 PASS。

### 投影片 3：各階段與單筆推論時間

| 階段 | 重大改動 | 核心想法 | 單筆 (s) | 本階段減少 | commit |
|---|---|---|---:|---:|---|
| 0 | per-op profiler、baseline | 找出瓶頸 | 55.05 | — | `76496ec`、`a5d8ada` |
| 1 | Softmax 查表 | int8 的 `x − max` 只有 256 種值，`exp` 改查表 | 41.59 | −24% | `a732042` |
| 2 | Add / Mul fast path | broadcast 位移提到迴圈外；int8 輸入先建 256 項表 | 29.37 | −29% | `5069002` |
| 3 | Sub / SquaredDiff / Mean | 同上做法；Mean 改為連續累加 | 17.88 | −39% | `d362173` |
| 4 | 第二輪軟體優化 | requant 內聯、迴圈常數留在暫存器、Mul 乘積表 | 10.80 | −40% | `6d51fd4` |
| 5 | **硬體向量單元**（CFU `funct3=7`）+ `memcpy` | 一個指令處理 4 個 int8 | **5.32** | −51% | `0cb5d91` 及後續 |

階段 5 中，向量單元本身到 5.49 s，再加上自製 `memcpy` 到 5.32 s。

**總結：55.05 s → 5.32 s（10.3×）；相對純軟體（單筆約 809.8 s）約 152×。**

### 投影片 4：各 op 改善（秒／筆）

| op | 優化前 | 純軟體優化後 | 加向量單元後 |
|---|---:|---:|---:|
| Softmax | 14.78 | 1.15 | 0.36 |
| Add | 13.23 | 2.91 | 0.89 |
| Mul | 8.89 | 1.78 | 0.78 |
| Mean | 6.17 | 0.42 | 0.27 |
| Sub | 4.54 | 0.81 | 0.22 |
| SquaredDifference | 4.45 | 0.74 | 0.20 |
| Transpose | 0.49 | 0.49 | 0.27 |

### 投影片 5：硬體向量單元

- 4-lane int8：逐元素運算（Add／Sub／Mul／SquaredDiff）、Softmax、Mean、Transpose。
- 掛在 CPU 端（`Backend_top.v`）的獨立模組 `npu_vec.v`，**不改動 NPU／GEMM**。
- 只走暫存器，不碰 D-cache，不需要 cache 維護。
- 代價（相對 NPU v1）：+1,357 LUT、+927 Register、+5 DSP，BRAM 不變；65 MHz timing 通過。

### 投影片 6：驗證與學到的事

- RTL 模擬與 C model：403,815 個指令，0 mismatch；kernel 與上游 TFLM 逐位元比對。
- 失敗的嘗試：256×256 結果表（64 KB）大於 32 KB D-cache，實測反而變慢，已移除。
- 剩下的瓶頸：FC + BatchMatMul 約 2.1 s（GEMM 組負責）；Add／Mul 推測受記憶體流量限制（未單獨量測）。

---

## 1. 目前進度總覽

| 階段 | 狀態 | 結果 |
|---|---|---|
| Operator profiling | ✅ 完成（已上板實測） | 取得 358 個 op 的逐 op cycles |
| 瓶頸分析 | ✅ 完成 | Non-GEMM 佔 95.9%，且集中在 6 類 op |
| 軟體優化 ① Softmax（bit-exact LUT） | ✅ 完成（已上板實測） | 14.78 s → 1.34 s，單筆推論 **55.05 s → 41.59 s（−24.4%）**，5/5 PASS |
| 軟體優化 ② Add / Mul（LUT + broadcast fast path） | ✅ 完成（已上板實測） | Add 13.24 s → 5.41 s、Mul 8.81 s → 4.55 s，單筆 **41.59 s → 29.37 s（−29.4%）**，5/5 PASS |
| 軟體優化 ②b Sub / SquaredDiff（同類 fast path） | ✅ 完成（已上板實測） | Sub 4.53 s → 1.58 s、SquaredDiff 4.52 s → 1.50 s |
| 軟體優化 ③ Mean（最後一軸連續累加） | ✅ 完成（已上板實測） | 6.02 s → 0.48 s（約 12.5×） |
| 軟體優化 ④ 第二輪：requant 內聯、緊湊內層迴圈、Mul 乘積表、Softmax 輸出階段 | ✅ 完成（已上板實測） | 單筆 **17.88 s → 10.80 s**，5/5 PASS（Add 5.43→2.91 s、Mul 4.56→1.78 s、Sub 1.58→0.81 s、SquaredDiff 1.50→0.74 s、Softmax 1.34→1.15 s） |
| 嘗試後放棄：Add/Sub/SqDiff 的 256×256 結果表 | ❌ 實測更慢，已移除 | Add 3.39 → 3.73 s（見 §2 #10） |
| 硬體向量單元（CFU `funct3=7`）+ `memcpy` | ✅ 完成（2026-12-22 上板實測） | 單筆 **10.80 s → 5.32 s**，5/5 PASS，見 §7 |

**最新數字：單筆 5.32 s（§7）。** 以下 §1–§5 保留軟體優化階段（到 10.80 s）的紀錄。

**說明：已完成 Softmax、Add/Mul、Sub/SquaredDiff、Mean 四組軟體優化，以及第二輪的內層迴圈／乘積表優化（單筆 55.05 s → 41.59 s → 29.37 s → 17.88 s → **10.80 s**，累計 −80.4%，相對 NPU v1 **5.10×**，相對純軟體 75×）。其餘項目是依實測數據排出的待辦，改善欄位在完成並實測後才會填入，未實測的一律標「待測」。**

## 2. 已完成的改動

| # | 改動 | 檔案 | 目的 | 對正確性／效能的影響 |
|---|---|---|---|---|
| 1 | 新增 per-op cycle profiler（`-DOP_PROFILE=1` 才啟用） | `Platform/sw/app/op_profiler.h`（新）、`Platform/sw/app/tflm_runner.cc` | 以 TFLM `MicroProfilerInterface` 量測每個 op 的 cycles，輸出依類型彙總與逐 op index 兩份表 | 未定義旗標時行為與原本完全相同；開啟時每個 op 多 2 次 `mcycle` 讀取，量測到的總時間 55.05 s 與未開 profiler 的 54.8 s 相符，開銷可忽略 |
| 2 | 修正 profiler 輸出的 32-bit 溢位 | `Platform/sw/app/op_profiler.h` | 彙總表 cycles 欄位超過 2^32 會溢位（首次上板時發現） | 只影響輸出格式；已重新編譯通過，**修正後的版本尚未再上板**（本節數字取自逐 op 的 64-bit 行重新彙總） |
| 3 | 實測數據存檔 | `docs/profile_baseline_npu_v1.txt`、`docs/profile_softmax_lut.txt` | 保留 baseline 與每次優化後的逐 op 數據 | — |
| 4 | **Softmax（int8）bit-exact LUT** | `Platform/sw/tflm_patches/tensorflow/lite/kernels/internal/reference/softmax.h`（新，覆蓋 TFLM 原檔） | 原實作對每個元素呼叫兩次 gemmlowp `exp_on_negative_values`（sum 一次、output 一次）。int8 輸入下 `x − row_max` 只有 256 種值（−255…0），因此每次呼叫先建 256 項表（exp 原始值與累加用的 Rescale 值），逐元素改查表；加總改為純 int32 加法（與 `FixedPointAccum` 的 `+` 等價）。其餘（倒數、乘法、捨入、飽和）完全沿用原程式 | **每筆 55.05 s → 41.59 s；Softmax 14.78 s → 1.34 s（約 11×；每次呼叫 120.1 → 10.9 Mcycles）**。輸出與原版逐位元相同（見下）；板上 5/5 PASS |
| 6 | **Add / Mul（int8）bit-exact fast path** | `Platform/sw/tflm_patches/tensorflow/lite/kernels/internal/reference/integer_ops/{add.h,mul.h,fast_broadcast.h}`（覆蓋／新增 TFLM 檔） | 原實作每個元素：(a) `BroadcastAdd4DSlow` 逐元素重算兩個輸入的 broadcast 偏移（`SubscriptToIndex`，各 4 次乘法）；(b) Add 每個元素做 3 次 requantize。改為：① `ForEachBroadcast4D` 把偏移提到最內層迴圈外，只走 stride；② Add 的兩個輸入因為是 int8，先各建一張 256 項「輸入縮放值」表，每元素只剩 1 次輸出 requant；③ 其中一個輸入是 scalar 時（attention 的 scale 與 scalar add），直接建 256 項「最終 int8 輸出」表，每元素一次查表；④ 小於 512 元素的 tensor 走原路徑（建表不划算） | **每筆 41.59 s → 29.37 s**。attention 的 `MUL`(scale) 18.7 → 2.3 Mcycles、`ADD`(mask) 30.7 → 10.4、`ADD`(scalar) 35.6 → 2.7；LayerNorm 的 broadcast `MUL` 約 9.5 → 5.2–6.3；殘差 `ADD` 9.8 → 7.3。Add 合計 13.24 → 5.41 s、Mul 8.81 → 4.55 s。輸出與原版逐位元相同；板上 5/5 PASS |
| 7 | **Sub / SquaredDifference（int8）bit-exact fast path** | `.../reference/sub.h`（新增 int8 overload）、`.../micro/kernels/squared_difference.cc`、`.../reference/integer_ops/fast_sqdiff.h`（新） | 兩者原本都走 `BroadcastQuantSubSlow`／`BroadcastBinaryFunction4DSlow` + 函式指標，每元素 3 次 requant。改法與 Add 相同：輸入縮放 256 項表、hoist broadcast stride、scalar 輸出表 | **Sub 4.53 → 1.58 s（每次 16.4 → 5.7 Mcycles）；SquaredDiff 4.52 → 1.50 s（17.3 → 5.8 Mcycles）**。逐位元相同 |
| 8 | **Mean（最後一軸）連續累加** | `.../reference/reduce.h`（`ReduceSumImpl` 加 fast path） | 原本 `Reduce<>` 對每個輸入元素都做 `NextIndex`＋`ReducedOutputOffset`（約 184 cycles/元素）。當只沿最後一軸 reduce（LayerNorm 的 Mean）時，輸出元素 r 就是輸入第 r 列之和，直接連續累加 int32；其他軸組合走原路徑。整數加法與順序無關，結果相同 | **Mean 6.02 → 0.48 s（每次 11.5 → 0.91 Mcycles，約 12.5×）**。逐位元相同 |
| 9 | **requant 內聯＋內層迴圈特化**（Add／Sub／SquaredDiff／Mul） | `.../integer_ops/fast_broadcast.h`（新增 `RqOut`、`BroadcastApply4D`）、`add.h`、`sub.h`、`fast_sqdiff.h`、`mul.h` | 第一輪之後 Add/Mul 仍約 70–85 cycles/元素。看編譯後組語發現內層迴圈約 45 個指令，其中約 14 個是每個元素都重新從記憶體載入的迴圈不變量（`int8_t` 即 `char` 型別的寫入可能 alias 任何物件，編譯器不敢把 requant 參數留在暫存器），另有 `MultiplyByQuantizedMultiplier` 的多重分支被內聯進來。改為：① `RqOut` 把 multiplier／exp／mask／offset／clamp 預先算好，`SaturatingRoundingDoublingHighMul` 化簡為 `(x*M + 2^30) >> 31`（M>0 時與原實作逐位元相同：負數的 nudge＋截斷除法等於 floor）；② `BroadcastApply4D` 依最內層 stride（0／1）特化成四種純迴圈；③ lambda 以值捕獲、迴圈內複製一份，使不變量留在暫存器（內層迴圈降到約 27 個指令、無額外 load）。shift>0 或 M≤0 時退回原函式 | Add 5.43 → **2.91 s**、Sub 1.58 → **0.81 s**、SquaredDiff 1.50 → **0.74 s**（Mul 的改善見 #11），輸出與原版逐位元相同 |
| 10 | **（已放棄）Add/Sub/SqDiff 256×256 結果表** | 曾實作於 `fast_table2d.h`，**已從 branch 移除** | 想法：輸出對 `s1[a]+s2[b]` 單調，只有 ≤256 個輸出階層，用門檻值＋指標走訪填滿 64 KB 表，之後每元素只剩一次查表。host 上對 400 組隨機參數 × 65,536 格 × 3 種運算全部與原函式一致（bad=0） | **實測更慢**：Add 3.39 → 3.73 s、Sub 1.34 → 1.24 s（小進步）、SquaredDiff 無變化。原因：64 KB 的表大於 32 KB dcache，查表變成 cache miss，抵消了省下的 requant。因此整個移除，保留上一版（run11）的做法 |
| 11 | **Mul 乘積表**（int8×int8 → 輸出） | `.../integer_ops/mul.h`（新增 `BuildProductTable`、int8 同 shape `Mul` overload） | Mul 的 `(off1+a)*(off2+b)` 最多約 13 萬種值，且輸出對乘積單調。用真實 requant 以二分搜尋找出每段「輸出相同」的區間（約 255 段 × 17 次），整段填入表，之後每元素只是一次乘法＋一次查表。≥16,384 個輸出元素才使用，否則走 `RqOut`；表太大或 shift>0 退回原路徑。同 shape 的 `Mul`（LayerNorm 的 `[1,125,512]×[1,125,512]`，原本完全沒優化）也納入 | Mul 4.56 → **1.78 s**；輸出與原版逐位元相同 |
| 12 | **Softmax 輸出階段** | `.../reference/softmax.h` | 輸出迴圈每個元素用 gemmlowp 的通用 `SaturatingRoundingDoublingHighMul`＋`RoundingDivideByPOT`（含 `out_shift` 的變數處理）。因兩個運算元皆非負，改為與 #9 相同的化簡，並把每列常數（`shifted_scale`、mask、half）提到迴圈外；`out_shift` 不在 [0,31] 時退回原迴圈 | Softmax 1.34 → **1.15 s**；輸出與原版逐位元相同 |
| 5 | runner 在每筆 inference 前後 `fflush` | `Platform/sw/app/tflm_runner.cc` | stdout 為全緩衝，卡住時看不到進度 | 僅影響輸出時機 |

**Add/Mul 正確性驗證（host，bit-exact）：** 以原版與 patch 版的 `Add`、`BroadcastAdd4DSlow`、`BroadcastMul4DSlow` 逐位元比對，
涵蓋模型實際出現的 shape 組合（`[1,8,125,125]`＋`[1,1,1,125]`／scalar／同 shape、`[1,125,512]`＋`[1,125,1]`／`[512]`／同 shape、scalar 在左、`[2,3,5,7]`＋`[2,1,5,1]` 等 12 種），
每種 12 組隨機量化參數（輸入／輸出 multiplier 與 shift、offset −127…127、含正向 shift 的 Mul、隨機 activation clamp、含窄範圍輸入），
總計 39,382,080 bytes，`cmp` 完全一致（並確認測試實際編入 patch 版）。限制：測試未涵蓋 int16 路徑（本模型不使用）。

**Sub／SquaredDiff／Mean 正確性驗證（host，bit-exact）：** 原版 vs patch 版逐位元比對，共 10,702,176 bytes 完全一致。
Sub／SquaredDiff：9 種 shape 組合（`[1,125,512]`＋`[1,125,1]`／`[512]`／scalar／同 shape、`[1,1,1,125]` 同 shape、`[2,3,5,7]`＋`[2,1,5,1]`、`[1,8,125,125]`＋`[1,1,1,125]`，含 scalar 在左／在右）×12 組隨機量化參數與 clamp。
Mean：整數 `Mean<int8,int32>` 與量化 `QuantizedMeanOrSum`（scale、zero point 不同）各 6 組輸入（含全 127、全 −128），
8 種軸組合（最後一軸 keep/不 keep、軸 `-1`、中間軸、多軸、`[2,3,5,7]` 的 axis 3 與 {2,3}、`{0,2}` 等）；非最後一軸的組合會走原路徑，同樣比對一致。

**第二輪（#9–#12）正確性驗證（host，bit-exact）：** 沿用同一組測試並擴充——輸出 shift 隨機取 0…−31（含邊界與走 fallback 的值）、
新增 3 種 shape（`[1,64,16,8]`＋`[1,64,1,8]`、`[1,16,500]` 同 shape、`[1,2,7,1000]`＋`[1,2,1,1]`，用來覆蓋 512…16,383 元素的非乘積表路徑），迭代數加倍。
Add／Mul：81,662,592 bytes；Sub／SquaredDiff／Mean：22,458,432 bytes；Softmax：103,200 bytes，原版 vs patch 版 `cmp` 全部相同。
另外，被放棄的 2D 表在實驗期間也做過獨立驗證（400 組隨機參數 × 65,536 格 × Add／Sub／SqDiff，與直接 requant 比對全相同）；
其中 SquaredDiff 的 `d*d` 在 `left_shift=20` 時會溢位 int32（原實作同樣 wrap），這是測試參數造成的，模型實際用 `left_shift=7` 不會發生。

**Softmax 正確性驗證（host，bit-exact）：** 以原版與 patch 版 `reference_ops::Softmax<int8_t,int8_t>` 對同一批輸入逐位元比對：
6 組輸入 scale（0.02–0.9，經 `PreprocessSoftmaxScaling` 產生參數）× depth {125, 64, 7, 2, 1, 16} × 4 種輸入分佈（隨機、小範圍、全最小值、含極大值）× 每組 20 列，
輸出共 103,200 bytes，`cmp` 完全一致。板上 5 筆 public test 皆 PASS（golden tolerance 1e-4）。
限制：host 測試未涵蓋 int16 輸出與 depth ≥ 512 且全部相等的退化輸入（原版在該情況下自己就會 assert 失敗）；本模型僅用 int8→int8，depth 最大 125。

使用方式：

```bash
# Platform/sw/project.mk（已被 git 忽略）
APP_DEFINES += -DOP_PROFILE=1
MODEL_FILE = bert_medium_int8.tflite
MODEL_PROFILE = bert_stream_fe
TENSOR_ARENA_SIZE = 1048576     # 預設 256 KB 不夠，AllocateTensors 會失敗

cd Platform && make prog && make run     # 在 main> 選單按 t（RTL 有改動時 make prog 會重新合成）
```

> 注意：預設 `TENSOR_ARENA_SIZE=262144` 跑 BERT-Medium 會在 `BATCH_MATMUL` 的 Prepare 階段
> `Failed to allocate tail memory`（缺 35,496 bytes）。本次實測使用 1 MB。

## 3. Baseline 實測（NPU v1，優化前）

**正確性：5/5 PASS，0 FAIL。** 每筆約 55.0 s（3.58 G cycles @ 65 MHz），5 筆合計 275.3 s。

**硬體（`make prog` 結果）：** WNS +0.162 ns、WHS +0.011 ns；Slice LUT 33,456（52.8%）、
Slice Registers 37,233（29.4%）、BRAM 39/135（28.9%）、DSP 86/240（35.8%）。

**逐 op 類型耗時（每筆 inference）：**

| op | 次數 | 秒／筆 | 佔比 | 每次呼叫 (Mcycles) |
|---|---:|---:|---:|---:|
| SOFTMAX | 8 | 14.78 | 26.9% | 120.1 |
| ADD | 67 | 13.23 | 24.0% | 12.8 |
| MUL | 60 | 8.89 | 16.1% | 9.6 |
| MEAN | 34 | 6.17 | 11.2% | 11.8 |
| SUB | 18 | 4.54 | 8.2% | 16.4 |
| SQUARED_DIFFERENCE | 17 | 4.45 | 8.1% | 17.0 |
| FULLY_CONNECTED（NPU） | 50 | 1.50 | 2.7% | 2.0 |
| BATCH_MATMUL（NPU） | 16 | 0.79 | 1.4% | 3.2 |
| TRANSPOSE | 32 | 0.49 | 0.9% | 1.0 |
| 其餘（RESHAPE/RSQRT/TANH/GATHER…） | — | 0.22 | 0.4% | — |
| **合計** | 358 | **55.05** | 100% | |

GEMM（FC + BMM）合計 2.29 s（4.2%）；**Non-GEMM 為 52.8 s（95.8%）**。

**對原先假設的修正：**

- 模型**沒有 GELU**：FFN1 的 FC 是 fused ReLU，因此 GELU 加速不在待辦內。
- LayerNorm 在模型中被拆成 Mean／SquaredDiff／Mean／Add／Rsqrt／Mul×3／Sub／Add 共約 10 個 INT8 op（共 17 組），
  整組 LayerNorm（含殘差 Add）約佔 28 s，其中 Rsqrt 只有 0.03 s，大頭是逐元素 Add/Mul/Sub/SquaredDiff 與 Mean。
- 沒有浮點瓶頸：Cast／Quantize／Dequantize 各 1 個，合計 < 0.01 s。

**單一 op 熱點（第 1 層 encoder 為例，Mcycles／次）：**
Softmax 120.6（125,000 元素 → 約 960 cycles/元素）；attention 的 `MUL`(scale) 18.7、`ADD`(mask) 30.7、`ADD`(scalar) 35.6，
三者×8 層 ≈ 10.5 s；LayerNorm 的 `Mean` 11.8、`SquaredDifference` 17.9、`Sub` 18.2、殘差 `Add` 9.8。

## 4. 待辦優化（依實測佔比排序；改善欄位尚未量測）

| 優先 | 目標 | 優化前耗時 | 做法 | 預期方向 | 實測改善 |
|---|---|---:|---|---|---|
| 1 | Softmax（INT8） | 14.78 s | 256-entry LUT（bit-exact） | ✅ 已完成 | **1.34 s（−13.44 s）** |
| 2 | Attention scale/mask/scalar-add（MUL、ADD 的 broadcast 路徑） | 約 10.5 s | scalar → 256 項輸出表；mask 向量 broadcast → 預算 stride + 輸入縮放表 | ✅ 已完成 | 約 1.2 s（三個 op ×8 層：(2.3+10.4+2.7)×8 Mcycles ÷ 65 MHz） |
| 3a | LayerNorm 周邊 Add / Mul | 約 14 s | 同上 | ✅ 已完成 | 合計 Add/Mul 由 22.05 s → 9.96 s |
| 3b | LayerNorm 周邊 Sub / SquaredDiff | 9.05 s | 同 Add/Mul 的做法 | ✅ 已完成 | 合計 3.08 s（−5.97 s） |
| 4 | Mean（reduce） | 6.17 s | 最後一軸連續累加 | ✅ 已完成 | 0.48 s（−5.54 s） |
| 5 | Transpose | 0.49 s | 每個元素約 16 cycles，主要是 cache miss（輸入／輸出各 32 B line）；memcpy 化預期效果有限 | 影響小 | 未做 |
| 6 | CFU（如 requant multiply-shift-clamp 融合指令） | — | 僅在 1–4 完成後仍為瓶頸時才做 | — | 未開始 |

說明：「把 MUL→ADD→ADD 融合成單一 kernel」在 TFLM 內做不到（每個 op 是獨立 kernel，需改寫 .tflite graph），
因此改以各 op 的 fast path 取代。所有優化須維持 bit-exact（或在 golden tolerance 內）並通過 5/5 PASS 才算完成。

## 5. 目前整體數據（優化前後對照）

| 項目 | 單筆推論 | 5 筆合計 | 相對純軟體（單筆 809.8 s） | 相對 NPU v1 | 備註 |
|---|---:|---:|---:|---:|---|
| 純軟體 baseline | 約 809.8 s | 4,048.8 s | 1.0× | — | 隊友先前量測 |
| NPU v1（實測） | 55.05 s | 275.3 s | 14.7× | 1.00× | 5/5 PASS |
| + Softmax LUT（實測） | 41.59 s | 208.0 s | 19.5× | 1.32× | 5/5 PASS |
| + Add/Mul fast path（實測） | 29.37 s | 146.9 s | 27.6× | 1.87× | 5/5 PASS |
| + Sub/SqDiff fast path + Mean（實測） | 17.88 s | 89.4 s | 45.3× | 3.08× | 5/5 PASS（5.81 G cycles） |
| + requant 內聯（實測，中間版本） | 16.25 s | 81.3 s | 49.8× | 3.39× | 5/5 PASS |
| + 緊湊內層迴圈＋Mul 乘積表（實測，中間版本） | 12.56 s | 62.8 s | 64.5× | 4.38× | 5/5 PASS |
| （嘗試）+ 2D 結果表（實測，已放棄） | 12.82 s | 64.1 s | 63.2× | 4.29× | 5/5 PASS，比上一列慢 |
| + 迴圈不變量留在暫存器（實測，中間版本） | 11.00 s | 55.0 s | 73.6× | 5.00× | 5/5 PASS |
| **+ Softmax 輸出階段（實測，目前版本）** | **10.80 s** | **54.04 s** | **75.0×** | **5.10×** | **5/5 PASS**（3.51 G cycles） |

逐項貢獻（每筆，NPU v1 baseline → 目前）：Softmax 14.78 → 1.15 s（−13.63）；Add 13.23 → 2.91 s（−10.32）；Mul 8.89 → 1.78 s（−7.11）；
Mean 6.17 → 0.42 s（−5.75）；Sub 4.54 → 0.81 s（−3.73）；SquaredDiff 4.45 → 0.74 s（−3.71）；合計約 −44.3 s（FC／BMM 等 GEMM 側不變）。
原先設定的第一階段目標「單筆 < 10 s」**尚未達成**（目前 10.80 s，差 0.8 s；它是開發目標，不是已驗證的預測）。

**目前剩餘分布（每筆 10.80 s，來源 `docs/profile_final_nongemm.txt`）：** Add 2.91 s（26.9%）、Mul 1.78 s（16.5%）、FC（NPU）1.50 s、
Softmax 1.15 s、Sub 0.81 s、BMM（NPU）0.79 s、SquaredDiff 0.74 s、Transpose 0.49 s、Mean 0.42 s。
GEMM（FC＋BMM）2.29 s，約 21%；Non-GEMM 仍約 8.5 s。

**為什麼不再往下壓的判斷依據（實測）：**
- 連「只查一次 256 項表」的最簡單迴圈（attention 的 scalar `MUL`、`ADD`），每元素也要 18–21 cycles，這是記憶體（DDR 經 32 KB dcache、32 B line）的下限。
  所以 Add 現在約 45 cycles/元素（2.91 s ÷ 4.18 M 元素 × 65 MHz），其中約 20 可歸因於記憶體（以上述最簡單迴圈估計）、其餘是約 27 個指令的 requant 運算。
- 想用更大的表換掉 requant（2D 表）會被 dcache 容量吃掉，已實測證明更慢（§2 #10）。
- 乘法器是單週期 DSP（`DSP_Multiplier.v`），所以瓶頸不是 `mul`，而是指令數與記憶體。

**下一步候選（尚未實作）：**
- 要再 −0.8 s 達標，剩下的路是把 Add／Sub／SquaredDiff 的 requant（約 25 個指令）縮短，或降低記憶體流量
  （例如 LayerNorm 的 Sub→SquaredDiff→Mean→…→Mul→Add 融合以減少中間 tensor 寫回 DDR，但這需要改寫 .tflite graph）。
- CFU 範疇：requant（multiply-shift-clamp）融合指令，Add／Mul／Sub／SquaredDiff／Softmax 共用。
  需與 NPU v2 的 funct3/funct7 配置協調並重新合成（WHS 目前僅 +0.011 ns）。因為軟體剩餘的 Add 成本中有相當比例（依上面的估計約一半）是記憶體而非運算，CFU 能省的有限，
  是否值得投入需要先評估。

## 6. 實測注意事項

- **每次上傳前先重新燒錄現有 bitstream**（`vivado -mode batch -source hw/program.tcl -tclargs <絕對路徑>/build/out.bit`，不必重新合成）。
  本次共遇到 3 次上傳後亂碼、卡住，或 TFLM 報 `Missing registration for opcode_index <亂數>`（模型資料在 DDR 內被讀成亂碼），
  重燒後皆恢復正常；成功的幾次都是在重燒之後上傳。根本原因未查明（懷疑板子重複上傳後 DDR／狀態殘留），與程式碼改動無關。
- `make run` 的 `upload.py` 需要 tty 才能把鍵盤輸入轉給板子；在無 tty 的環境需用 pty 包起來，並在出現 `main>` 後送出 `t`。
- 預設 stdout 為全緩衝，只在重畫選單時 flush；逐筆進度需靠 `fflush`（已加入 runner）。

## 7. 硬體向量單元（CFU `funct3=7`，2026-12-22）

先量 CFU 指令本身的成本（約 5 cycles），遠低於軟體 requant 的 25–30 個指令，因此做了一個 4-lane int8 向量單元
（`Platform/hw/srcs/npu_vec.v`）。指令定義見 [`docs/INTERFACE.md`](docs/INTERFACE.md) §10，驅動與 C model 在 `Platform/sw/app/vec_isa.h`。
NPU 端（`NPU.v`、`npu_gemm_v1.v` 及其子模組）完全未改動：`funct3=7` 在 CPU 端的 `Backend_top.v` 就分出去，不會送到 NPU。舊 bitstream 的 ID 指令回傳 0，kernel 會走原本的軟體路徑（此 fallback 未上板實測）。

| 改動 | 使用的 op |
|---|---|
| 輸入 LUT → add / sub / mul / squared-diff → `npu_requant`，一個指令 4 個元素 | ADD、SUB、MUL、SQUARED_DIFFERENCE |
| Softmax 的 row max、exp 累加、輸出 requant | SOFTMAX |
| 4 個 int8 累加 | MEAN |
| 4×4 byte transpose；最後一軸不動時整列 `memcpy` | TRANSPOSE |
| 自訂 `memcpy`（來源與目的對齊不同時仍以 word 搬移，`app/fast_memcpy.cc`） | BMM driver 的 stride 125→128 搬移等 |

**上板結果（65 MHz，含 profiler，原始 log：[`docs/profile_vec_unit.txt`](docs/profile_vec_unit.txt)）：5/5 PASS，輸出值與前一版相同。**

| 秒／筆 | 10.80 s 版 | 目前 |
|---|---:|---:|
| ADD | 2.91 | 0.89 |
| MUL | 1.78 | 0.78 |
| FULLY_CONNECTED（NPU） | 1.50 | 1.50 |
| BATCH_MATMUL（NPU） | 0.79 | 0.62 |
| SOFTMAX | 1.15 | 0.36 |
| TRANSPOSE | 0.49 | 0.27 |
| MEAN | 0.42 | 0.27 |
| SUB | 0.81 | 0.22 |
| SQUARED_DIFFERENCE | 0.74 | 0.20 |
| RESHAPE 及其他 | 0.21 | 0.22 |
| **單筆合計** | **10.80** | **5.32** |

相對 NPU v1（55.05 s）為 10.3×，相對純軟體（單筆約 809.8 s）約 152×。5 筆合計 26.6 s。

**硬體：** WNS +0.343 ns、WHS +0.014 ns；Slice LUT 34,813（54.9%，+1,357）、Register 38,160（+927）、BRAM 39（不變）、DSP 91（+5）。差值皆相對 NPU v1 bitstream。

**驗證（`bash Platform/test_vec/run.sh`）：**
- RTL（iverilog）對 C model：403,815 個指令，0 mismatch。
- patched kernel 對上游原版 TFLM reference（host）：Add / Mul / Sub / SquaredDiff / Softmax / Mean 隨機測試輸出逐 byte 相同（含越界 guard）。
- Transpose 20,000 組、`memcpy` 33,344 組，0 錯誤。

**剩下可做、但本次沒做的：**
- FC 1.50 s 與 BMM 0.62 s 屬於 NPU GEMM（例如 16×16 array），需與 NPU v2 一起規劃。
- ADD / MUL 目前約 11–15 cycles/元素；推測主要受 DDR／dcache 流量限制（未單獨量測）。再降需要融合 LayerNorm 等子圖、減少中間 tensor 寫回。
