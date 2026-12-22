# Final Project: BERT-Medium Accelerator

## Additional Comment
Please specify any additional comment you want the TAs to know when grading your project.

---

# Non-GEMM 加速工作紀錄（branch: `feat/non-gemm-acceleration`）

> 本節記錄「做了哪些改動」與「對應的改善」。**所有數字皆為 2026-12-21 在 Arty A7-100T 上的實測**
> （NPU v1 bitstream、65 MHz、BERT-Medium INT8、5 筆 public test）。
> 原始資料：[`docs/profile_baseline_npu_v1.txt`](docs/profile_baseline_npu_v1.txt)。

## 1. 目前進度總覽

| 階段 | 狀態 | 結果 |
|---|---|---|
| Operator profiling | ✅ 完成（已上板實測） | 取得 358 個 op 的逐 op cycles |
| 瓶頸分析 | ✅ 完成 | Non-GEMM 佔 95.9%，且集中在 6 類 op |
| 軟體優化 ① Softmax（bit-exact LUT） | ✅ 完成（已上板實測） | 14.78 s → 1.34 s，單筆推論 **55.05 s → 41.59 s（−24.4%）**，5/5 PASS |
| 軟體優化 ② Add / Mul（LUT + broadcast fast path） | ✅ 完成（已上板實測） | Add 13.24 s → 5.41 s、Mul 8.81 s → 4.55 s，單筆 **41.59 s → 29.37 s（−29.4%）**，5/5 PASS |
| 軟體優化 ②b Sub / SquaredDiff（同類 fast path） | ✅ 完成（已上板實測） | Sub 4.53 s → 1.58 s、SquaredDiff 4.52 s → 1.50 s |
| 軟體優化 ③ Mean（最後一軸連續累加） | ✅ 完成（已上板實測） | 6.02 s → 0.48 s（約 12.5×） |
| CFU（Non-GEMM 硬體） | ⏳ 未開始 | 視軟體優化後的 profile 再決定 |

**說明：已完成 Softmax、Add/Mul、Sub/SquaredDiff、Mean 四組軟體優化（單筆 55.05 s → 41.59 s → 29.37 s → **17.88 s**，累計 −67.5%，相對 NPU v1 3.08×）。其餘項目是依實測數據排出的待辦，改善欄位在完成並實測後才會填入，未實測的一律標「待測」。**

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
| 5 | runner 在每筆 inference 前後 `fflush` | `Platform/sw/app/tflm_runner.cc` | stdout 為全緩衝，卡住時看不到進度 | 僅影響輸出時機 |

**Add/Mul 正確性驗證（host，bit-exact）：** 以原版與 patch 版的 `Add`、`BroadcastAdd4DSlow`、`BroadcastMul4DSlow` 逐位元比對，
涵蓋模型實際出現的 shape 組合（`[1,8,125,125]`＋`[1,1,1,125]`／scalar／同 shape、`[1,125,512]`＋`[1,125,1]`／`[512]`／同 shape、scalar 在左、`[2,3,5,7]`＋`[2,1,5,1]` 等 12 種），
每種 12 組隨機量化參數（輸入／輸出 multiplier 與 shift、offset −127…127、含正向 shift 的 Mul、隨機 activation clamp、含窄範圍輸入），
總計 39,382,080 bytes，`cmp` 完全一致（並確認測試實際編入 patch 版）。限制：測試未涵蓋 int16 路徑（本模型不使用）。

**Sub／SquaredDiff／Mean 正確性驗證（host，bit-exact）：** 原版 vs patch 版逐位元比對，共 10,702,176 bytes 完全一致。
Sub／SquaredDiff：9 種 shape 組合（`[1,125,512]`＋`[1,125,1]`／`[512]`／scalar／同 shape、`[1,1,1,125]` 同 shape、`[2,3,5,7]`＋`[2,1,5,1]`、`[1,8,125,125]`＋`[1,1,1,125]`，含 scalar 在左／在右）×12 組隨機量化參數與 clamp。
Mean：整數 `Mean<int8,int32>` 與量化 `QuantizedMeanOrSum`（scale、zero point 不同）各 6 組輸入（含全 127、全 −128），
8 種軸組合（最後一軸 keep/不 keep、軸 `-1`、中間軸、多軸、`[2,3,5,7]` 的 axis 3 與 {2,3}、`{0,2}` 等）；非最後一軸的組合會走原路徑，同樣比對一致。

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

cd Platform && make prog && make run     # 在 main> 選單按 t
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
| 5 | Transpose | 0.49 s | tiling | 影響小 | 待測 |
| 6 | CFU（如 requant multiply-shift-clamp 融合指令） | — | 僅在 1–4 完成後仍為瓶頸時才做 | — | 未開始 |

說明：「把 MUL→ADD→ADD 融合成單一 kernel」在 TFLM 內做不到（每個 op 是獨立 kernel，需改寫 .tflite graph），
因此改以各 op 的 fast path 取代。所有優化須維持 bit-exact（或在 golden tolerance 內）並通過 5/5 PASS 才算完成。

## 5. 目前整體數據（優化前後對照）

| 項目 | 單筆推論 | 5 筆合計 | 相對純軟體 (809.8 s) | 相對 NPU v1 | 備註 |
|---|---:|---:|---:|---:|---|
| 純軟體 baseline | 約 162 s | 809.8 s | 1.0× | — | 隊友先前量測 |
| NPU v1（實測） | 55.05 s | 275.3 s | 2.9× | 1.00× | 5/5 PASS |
| + Softmax LUT（實測） | 41.59 s | 208.0 s | 3.9× | 1.32× | 5/5 PASS |
| + Add/Mul fast path（實測） | 29.37 s | 146.9 s | 5.5× | 1.87× | 5/5 PASS |
| **+ Sub/SqDiff fast path + Mean（實測）** | **17.88 s** | **89.4 s** | **9.1×** | **3.08×** | **5/5 PASS**（5.81 G cycles） |

逐項貢獻（每筆）：Softmax −13.44 s；Add −7.81 s；Mul −4.25 s；Mean −5.54 s；Sub −2.95 s；SquaredDiff −3.02 s；合計 −37.17 s。
原先設定的第一階段目標「單筆 < 10 s」**尚未達成**（目前 17.88 s）。

**目前剩餘分布（每筆 17.88 s）：** Add 5.43 s（30.4%）、Mul 4.56 s（25.5%）、Sub 1.58 s、SquaredDiff 1.50 s、
FC（NPU）1.50 s、Softmax 1.34 s、BMM（NPU）0.79 s、Transpose 0.49 s、Mean 0.48 s。
GEMM（FC+BMM）佔 12.8%；Non-GEMM 仍 15.6 s（87.2%）。

**下一步候選（尚未實作）：**
- Add 與 Mul 合計仍 9.99 s，主因是 LayerNorm 內同 shape 的殘差 `Add`（每次 7.3 Mcycles，約 114 cycles/元素，輸出 requant 為主）
  與 broadcast `Mul`（5–6 Mcycles）。可考慮把輸出 requant 改成「已知 multiplier 的 64-bit 乘加＋移位」的內聯版本、或 CFU 實作 multiply-shift-clamp。
- 屬於 CFU 範疇的候選：requant（`SaturatingRoundingDoublingHighMul`＋`RoundingDivideByPOT`）融合指令，Add／Mul／Sub／SquaredDiff／Softmax 共用。
  需與 NPU v2 的 funct3/funct7 配置協調，並重新合成（WHS 目前僅 +0.011 ns）。

## 6. 實測注意事項

- **每次上傳前先重新燒錄現有 bitstream**（`vivado -mode batch -source hw/program.tcl -tclargs <絕對路徑>/build/out.bit`，不必重新合成）。
  本次共遇到 3 次上傳後亂碼、卡住，或 TFLM 報 `Missing registration for opcode_index <亂數>`（模型資料在 DDR 內被讀成亂碼），
  重燒後皆恢復正常；成功的幾次都是在重燒之後上傳。根本原因未查明（懷疑板子重複上傳後 DDR／狀態殘留），與程式碼改動無關。
- `make run` 的 `upload.py` 需要 tty 才能把鍵盤輸入轉給板子；在無 tty 的環境需用 pty 包起來，並在出現 `main>` 後送出 `t`。
- 預設 stdout 為全緩衝，只在重畫選單時 flush；逐筆進度需靠 `fflush`（已加入 runner）。
