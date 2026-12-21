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
| 軟體優化（Softmax / Add / Mul / LayerNorm） | ⏳ **尚未實作** | 目前**沒有任何 cycles 改善**，推論仍約 55 s |
| CFU（Non-GEMM 硬體） | ⏳ 未開始 | 視軟體優化後的 profile 再決定 |

**誠實說明：到目前為止，本 branch 的改動只有「量測工具」，推論時間與 NPU v1 baseline 相同（約 55 s／筆）。
下方第 4 節的優化項目是依實測數據排出的待辦，改善欄位在完成並實測後才會填入。**

## 2. 已完成的改動

| # | 改動 | 檔案 | 目的 | 對正確性／效能的影響 |
|---|---|---|---|---|
| 1 | 新增 per-op cycle profiler（`-DOP_PROFILE=1` 才啟用） | `Platform/sw/app/op_profiler.h`（新）、`Platform/sw/app/tflm_runner.cc` | 以 TFLM `MicroProfilerInterface` 量測每個 op 的 cycles，輸出依類型彙總與逐 op index 兩份表 | 未定義旗標時行為與原本完全相同；開啟時每個 op 多 2 次 `mcycle` 讀取，量測到的總時間 55.05 s 與未開 profiler 的 54.8 s 相符，開銷可忽略 |
| 2 | 修正 profiler 輸出的 32-bit 溢位 | `Platform/sw/app/op_profiler.h` | 彙總表 cycles 欄位超過 2^32 會溢位（首次上板時發現） | 只影響輸出格式；已重新編譯通過，**修正後的版本尚未再上板**（本節數字取自逐 op 的 64-bit 行重新彙總） |
| 3 | 實測數據存檔 | `docs/profile_baseline_npu_v1.txt` | 保留 baseline 以便之後比較 | — |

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

| 優先 | 目標 | 現況耗時 | 做法 | 預期方向 | 實測改善 |
|---|---|---:|---|---|---|
| 1 | Softmax（INT8） | 14.78 s | 以 256-entry LUT 取代 gemmlowp 定點 exp（輸入僅 int8），整數倒數；host 端先驗證 bit-exact／tolerance | 單次 960 cycles/元素大幅下降 | 待測 |
| 2 | Attention scale/mask/scalar-add（MUL、ADD 的 broadcast 路徑） | 約 10.5 s | 為 scalar 與 `[1,1,1,N]` broadcast 寫專用迴圈，requant 參數提到迴圈外 | 省去 `NdArrayDesc` 逐元素偏移 + 雙重 requant | 待測 |
| 3 | LayerNorm 周邊逐元素 op（Add/Mul/Sub/SquaredDiff） | 約 22 s | 同上：同 shape 與 broadcast fast path、迴圈展開 | 同上 | 待測 |
| 4 | Mean（reduce） | 6.17 s | 最後一軸連續累加的專用路徑，避免逐元素算 index | 待測 | 待測 |
| 5 | Transpose | 0.49 s | tiling | 影響小 | 待測 |
| 6 | CFU（如 requant multiply-shift-clamp 融合指令） | — | 僅在 1–4 完成後仍為瓶頸時才做 | — | 未開始 |

說明：「把 MUL→ADD→ADD 融合成單一 kernel」在 TFLM 內做不到（每個 op 是獨立 kernel，需改寫 .tflite graph），
因此改以各 op 的 fast path 取代。所有優化須維持 bit-exact（或在 golden tolerance 內）並通過 5/5 PASS 才算完成。

## 5. 目前整體數據（優化前後對照，隨進度更新）

| 項目 | 單筆推論 | 5 筆合計 | 相對純軟體 (809.8 s) | 備註 |
|---|---:|---:|---:|---|
| 純軟體 baseline | 約 162 s | 809.8 s | 1.0× | 隊友先前量測 |
| NPU v1（本次實測） | 55.05 s | 275.3 s | 約 2.9×（單筆 162→55） | 5/5 PASS |
| Non-GEMM 優化後 | — | — | — | **尚未實作** |
