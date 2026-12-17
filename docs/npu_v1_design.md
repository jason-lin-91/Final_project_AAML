# NPU v1 硬體設計說明（`docs/npu_v1_design.md`）

> 對應介面規格：`docs/INTERFACE.md` v0.2
> 分支：`hw/npu-v1`（目標平台：Arty A7-100T，65 MHz）

---

## 1. 硬體 Requant 模組（`Platform/hw/srcs/npu_requant.v`）

### 這個模組在做什麼
實作 TFLM（未開啟 `TFLITE_SINGLE_ROUNDING`）的 **gemmlowp 雙重 rounding** Per-Tensor 反量化與截斷流程：
$$\text{out\_q} = \text{clamp}\Big(\text{RoundingDivideByPOT}\big(\text{SRDHM}(\text{acc} \ll \text{left}, \text{mul}),\ \text{right}\big) + \text{out\_off},\ \text{act\_min},\ \text{act\_max}\Big)$$
輸入為已加完 bias 的 32-bit 有號累加值 `in_acc`，輸出為 8-bit 有號整數 `out_q`。

### 資料怎麼流（4 級 Pipeline，吞吐量 1 element / cycle）
1. **Stage 1（Shift 拆分與左移）**：
   - 依 `in_shift` 正負拆出 `left_sh`（`>0`）與 `right_sh`（`<=0` 時取 `-in_shift`），對 `in_acc` 做 32-bit 左移得到 `x_r1`，並判斷極端溢位條件 `x == INT32_MIN && mul == INT32_MIN`。
2. **Stage 2（32×32 有號乘法）**：
   - 計算 64-bit 有號乘積 `ab_r2 = x_r1 * mul_r1`，讓 Vivado 推論成 DSP48E1 串接，避免 32×32 乘法器成為關鍵路徑。
3. **Stage 3（`SaturatingRoundingDoublingHighMul`）**：
   - 處理「加上 nudge 後除以 $2^{31}$ 並向 0 截斷」：
     - 當 `ab >= 0`：`(ab + 2^30) >>> 31`
     - 當 `ab < 0`：C 語言向 0 截斷等價於 `(ab + (1 - 2^30) + (2^31 - 1)) >>> 31`，化簡後與正數完全同式 **`(ab + 2^30) >>> 31`**！
   - 僅需一次 64-bit 加法取 `[62:31]`，再處理溢位飽和為 `0x7FFF_FFFF`。
4. **Stage 4（`RoundingDivideByPOT` + Output Offset + Clamp）**：
   - 計算 `mask = (1 << right_sh) - 1`、`rem = y & mask`、`thresh = (mask >> 1) + (y < 0 ? 1 : 0)`，當 `rem > thresh` 時進位 `+1`。
   - 用 33-bit 有號加法加上 `out_off`（防止 32-bit 溢位回繞），最後 clamp 到 `[act_min, act_max]` 輸出 `int8`。

### 為什麼這樣設計
* **省下條件分支與關鍵路徑**：利用數學化簡將正負數向 0 截斷統一成單一加法 `ab + 2^30`，硬體面積更小且完全避免負數差 1 的 bug。
* **4 級 Pipeline**：將 32×32 乘法、64-bit 加法、可變右移 + clamp 切開，確保在 65 MHz 甚至更高時脈都能輕鬆收斂 timing，且 1 element/cycle 的吞吐量在 8×8 tile drain 時（64 cycles）遠小於計算時間（$K \ge 512$ cycles）。
* **驗證結果**：已於 `xsim` 使用 C 參考模型產生的 **100,000 組測資**（含負數、`shift=0`、`shift=-31`、`remainder == threshold` 邊界與隨機 32-bit）驗證，**100,000 / 100,000 全部 bit-exact 通過**。

---

## 2. 8×8 Output-Stationary 脈動陣列（`npu_pe_9x9.v`、`npu_sa_8x8.v`）

### 這個模組在做什麼
* **`npu_pe_9x9.v`**：單一處理單元（PE），執行 **9-bit × 9-bit 有號乘法** 並累加至 **32-bit 有號暫存器 `acc_out`**（使用 `(* use_dsp = "yes" *)` 讓 Vivado 對應至 1 顆 DSP48E1）。
* **`npu_sa_8x8.v`**：8×8 PE 陣列（64 MAC/cycle），前端附帶輸入 Skew 移位暫存器（A 的第 $r$ 列延遲 $r$ 拍，B 的第 $c$ 行延遲 $c$ 拍），後端提供 1 拍暫存的隨機讀取介面 `(rd_r, rd_c) -> rd_acc`。

### 資料怎麼流
1. 計算開始前 `clear` 拉高 1 拍，清除全部 64 個累加器與輸入 Skew 暫存器。
2. 內積迴圈 $k = 0 \dots K-1$：每拍從 A buffer 8 個 bank 平行送入 8 個 `(A[m][k] + offA)`、從 B buffer 8 個 bank 平行送入 8 個 `(B[n][k] + offB)`（超出 $M$ 或 $N$ 邊界者補 0）。
3. 經過 Skew 移位與 PE 逐級傳遞，`A[r][k]` 與 `B[c][k]` 必在第 $t = k + r + c$ 拍於 `PE(r, c)` 相遇並累加。
4. 餵完 $K$ 拍後再送 14 拍 0（`t = K .. K+13`）讓波前排空至 `PE(7, 7)`，總計 $K + 14$ 拍算完一塊 8×8 tile。

### 為什麼這樣設計
* **9-bit 有號乘法**：BERT 的 BatchMatMul 兩側 `offA`、`offB` 皆非 0（最大 `+128`），`int8 + offset` 範圍達 `[-256, +255]`，正好 9-bit signed 完全容納且無須額外補償項。
* **Output-Stationary**：每個 PE 原地累加整條 $K$ 維度（最大 2048，峰值約 $1.3 \times 10^8 < 2^{31}$），省去部分和寫回 BRAM 的頻寬；64 顆 DSP 僅佔 Arty A7-100T（240 顆）的 26.7%。

---

## 3. GEMM 控制器、Buffer、AXI4 DMA 與 CMO（`npu_gemm_v1.v`、`NPU.v`）

### 這個模組在做什麼
整合 `docs/INTERFACE.md` v0.2 的完整 `funct3 = 6` 指令解碼、參數化 **A Buffer（預設 `A_CAP_BYTES = 65536` = 64 KB）**、**B Buffer（16 KB）**、8 個 Bias 暫存器、AXI4 Burst DMA 讀寫引擎與硬體 Cache Coherence（CMO）控制器。

### 資料怎麼流
1. **設定與啟動（Front-end CFU + Blocking CMO）**：
   - CPU 透過 `SET_DIM/A/B/C/BIAS/OFFSET/QMUL/QOUT/CTRL` 設定參數（1~2 cycle 回傳）。
   - CPU 呼叫 `START` 時，NPU 先檢查 4-byte 對齊與容量限制（`ceil(M/8) * ceil(K/4) <= A_BANK_WORDS`），接著在**阻塞 CPU（EX stall）** 期間依 `SET_CTRL` 逐條 32B cache line 完成全部 CMO：
     - A / B / Bias：`CMO_WB`（Writeback）
     - C：若 `ldc == N` 且整條 32B 皆在 C 內則 `CMO_INV`（Invalidate），否則 `CMO_FL`（Flush，保護同條 cache line 上的鄰近資料）。
   - CMO 全部做完後立刻拉 `NPU_done` 放行 CPU，同時背景啟動 GEMM FSM（背景期間完全不發 CMO，只走 AXI）。
2. **背景運算與寫回（Background GEMM + AXI4 DMA）**：
   - **Load A**：透過 AXI4 Burst（最長 256 beats、自動切分不跨 4KB 邊界）一次讀入整個 A（$M \times K$）至 8 個 BRAM bank（`m % 8` 分 bank）。
   - **外層 N-tile（每次 8 列 B）**：讀入當前 8 個 Bias（若 `bias_addr != 0`）與 8 列 B 到 B Buffer（每個權重在整個 GEMM 中只從 DDR 讀一次）。
   - **內層 M-tile（每次 8 列 A）**：重複讀取已在 BRAM 中的 A，跑 8×8 脈動陣列 $K+14$ 拍 → 依序送入 `npu_requant` 並存入 8×8 `c_tile_q` → 透過 AXI4（1~2 beats，並依 `n_valid` 設定 `M_AXI_WSTRB` 保護 guard bytes）寫回 DDR，等待最後一筆 `BVALID`。
3. **等待完成（`WAIT`）**：
   - 阻塞直到最後一筆 `M_AXI_BVALID` 收回且 `busy == 0`，回傳本次 GEMM 實際花費的 `gemm_cycles`（可直接用於 profiling）。

### 為什麼這樣設計
* **安全沿用 Lab 5 `Backend_top.v`**：所有 CMO 集中在 `START` 阻塞階段完成，背景運算只碰 AXI，完全避免 CPU load/store 與 NPU CMO 搶奪 D-Cache 的 race condition。
* **A Buffer 參數化（64 KB 起步）**：8 個 bank × 2048 × 32-bit 僅需 16 個 RAMB36（加上 B buffer 4 個 RAMB36，合計約 20 個 RAMB36），大幅降低佈線擁塞風險；軟體透過 `CAP` 指令自動決定 `M_chunk`（僅 FFN2 `K=2048` 會切 4 段），之後 v2 擴大 `A_CAP_BYTES` 軟體完全免改。
* **Stage 2 模擬驗證結果（`xsim`）**：
  - `interface_examples.json`（FC 與 BMM）：**D（int32 累加）與 Y（int8 輸出）皆 bit-exact 通過**，guard bytes 完好。
  - 真實 BERT 尺寸：`125×512×2`、`125×125×125`、`125×512×512`（QKV，734K cycles）、`32×2048×512`（FFN2，838K cycles）、`125×512×2048`（FFN1，2.89M cycles）全數 0 誤差通過，背景 CMO = 0。

---

## 4. Stage 3 Vivado 合成與佈線結果（Arty A7-100T，65 MHz）

### Timing Summary（Post-Route）
* **WNS**：`+0.162 ns`（0 / 139,642 failing endpoints）— **PASS**
* **WHS**：`+0.011 ns`（0 / 139,486 failing endpoints）— **PASS**
* **WPWS**：`+0.206 ns`（0 / 45,834 failing endpoints）— **PASS**
* 狀態：`All user specified timing constraints are met.`

### Utilization（Post-Route）
| 項目 | NPU (`MMIO_i/NPU_0/inst`) | 全 SoC (`SoC`) | Arty A7-100T 上限 | 全 SoC 佔比 |
| :--- | :---: | :---: | :---: | :---: |
| **LUTs** | 4,752 | 33,456 | 63,400 | 52.8% |
| **FFs** | 6,366 | 37,233 | 126,800 | 29.4% |
| **DSP Blocks** | 82（PE 64 + Requant 4 + 位址 14） | 86 | 240 | 35.8% |
| **Block RAM Tile** | 20（A: 16×RAMB36, B: 8×RAMB18） | 39 | 135 | 28.9% |

> **v2 擴充空間評估**：全 SoC 目前還有 **96 個 RAMB36 Tile（71%）** 與 **154 顆 DSP** 可用，v2 升級至 16×16 + Double Buffer + 128/256 KB A Buffer 的資源餘量非常充裕。

---

## 5. Stage 4 Bare-Metal 小測試（`npu_isa.h`、`npu_v1_test.cc`）

* **`Platform/sw/app/npu_isa.h`**：封裝 `funct3 = 6` 所有指令與自動依 `CAP` 切 `M_chunk` 的 `npu_gemm()` 函式。
* **`Platform/sw/project/npu_v1_test.cc`**（已掛載至 Lab menu 的 `'g'` 選項）：
  1. 檢查 `NPU_ID == 0x4E505531`、`NPU_CAP == 65536`。
  2. 跑 `interface_examples.json` 的 FC 與 BMM，檢查輸出與 guard bytes。
  3. 跑 4 組 CPU vs NPU 逐 byte 比對（含 `16×64×16`、`125×125×64` BMM stride 128、`125×512×64` FC、`64×2048×16` FFN2 自動切段），所有輸入皆在 CPU 端剛寫完（dirty in D-Cache），不呼叫任何軟體 CBO，直接實測硬體 CMO 同調性與加速比。

### Stage 4 Arty A7-100T 實體板實測結果（65 MHz，無任何軟體 CBO）
```text
NPU ID  = 0x4e505531 (expected 0x4e505531)
NPU CAP = 65536 bytes
[PASS] interface_examples FC  (hw=414)
[PASS] interface_examples BMM (hw=370)
[PASS] Small 16x64x16         M= 16 K=  64 N= 16 | CPU=  240,349  NPU_tot=  4,612 (hw=  3,987) ->  52.1x
[PASS] BMM 125x125x64         M=125 K= 125 N= 64 | CPU=13,572,760 NPU_tot= 92,647 (hw= 79,283) -> 146.5x
[PASS] FC 125x512x64          M=125 K= 512 N= 64 | CPU=55,279,789 NPU_tot=158,921 (hw=148,758) -> 347.8x
[PASS] FFN2 64x2048x16        M= 64 K=2048 N= 16 | CPU=28,351,912 NPU_tot=119,200 (hw=100,214) -> 237.9x
==== Result: Pass 6 / 6 ====
```
* 所有測項皆為 `st = 0x0`（0 錯誤）、逐 byte 與 CPU 完全一致、guard bytes 完好、且硬體 CMO 在實體 DDR3 + D-Cache 下一次通過！

---

## 6. 完整 BERT-Medium 5 筆測資上板實測（NPU v1 + FC/BMM Patch，65 MHz）

* 改動檔案：`Platform/sw/tflm_patches/tensorflow/lite/kernels/internal/reference/integer_ops/fully_connected.h`、`Platform/sw/tflm_patches/tensorflow/lite/kernels/internal/reference/batch_matmul.h`
* **實測結果**：
  * `public_test_0`: **ALL OUTPUTS PASS** — `3,566,273,236` cycles (`54,865 ms`)
  * `public_test_1`: **ALL OUTPUTS PASS** — `3,567,224,656` cycles (`54,880 ms`)
  * `public_test_2`: **ALL OUTPUTS PASS** — `3,565,815,955` cycles (`54,858 ms`)
  * `public_test_3`: **ALL OUTPUTS PASS** — `3,563,574,745` cycles (`54,824 ms`)
  * `public_test_4`: **ALL OUTPUTS PASS** — `3,556,141,149` cycles (`54,709 ms`)
  * **Summary**：**`Total PASS: 5, Total FAIL: 0`**
  * **5 筆總計**：**`17,819,029,741` cycles（`274,138 ms` ≈ 4.57 分鐘）**（相較純軟體 `263,170,316,212` cycles / `4,048,774 ms` ≈ 67.5 分鐘，端到端加速 **14.77×**）。
* **下一步衝排名瓶頸分析**：
  * 目前 8 層 GEMM（FC + BMM）在 NPU v1 上僅佔約 **~1.5 秒 / sample（< 3%）**；剩餘約 **~53 秒 / sample（> 96%）** 全數為 CPU 執行的 **Non-GEMM ops（GELU / Softmax / LayerNorm / Transpose / Add / Mul）**。
  * 下階段衝排名雙線並行：(1) 軟體端加速 Non-GEMM ops；(2) 硬體端 v2 升級 16×16 + Double Buffer + 非對齊 DMA + 往上調時脈（或視瓶頸將最耗時的 Non-GEMM op 如 GELU/Softmax 搬進硬體）。
