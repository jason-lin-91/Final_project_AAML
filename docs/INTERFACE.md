# NPU ↔ 軟體 Driver 介面規格（INTERFACE.md）v0.2 草案

> 對象：Jason（NPU 硬體）、澤勳（GEMM op driver）、你好（Non-GEMM／驗證）
> 狀態：**草案，待 Jason 與澤勳討論後定案**。標 🔶 的是待決項目，見文末〈待討論〉。
> 依據：`docs/PROJECT_BRIEF.md`、`docs/lab5_ref/`（Lab 5 `NPU.v`、`Backend_top.v`）、`tflite-micro` 原始碼、`bert_medium_int8.tflite` 實際解析結果。
>
> **v0.2 變更**：(1) CMO 全部集中在阻塞的 `START` 內完成，背景執行期間不碰 D-cache（§3.2）；(2) A buffer 改成參數化容量，預設 64 KB，超過時由 driver 切 M（§4.2、§4.3）；新增 `CAP` 指令；(3) §9 六題給出建議決定。

---

## 0. 一句話總結

NPU 只做一件事：**INT8 GEMM + per-tensor requant**。

```
C[m][n] = clamp( Requant( Σ_k (A[m][k] + offA) · (B[n][k] + offB) + bias[n] ) + out_off , act_min, act_max )
```

- A：`[M][K]` row-major（activation）
- B：`[N][K]` row-major（FC 權重原始排列，**不用重排模型**）
- C：`[M][N]` row-major（int8 輸出）
- FullyConnected 與 BatchMatMul 都映射到這個算子（見 §2）。

---

## 1. 模型裡實際要跑的 GEMM（由 .tflite 解析）

| 類型 | 次數 | M | K | N | offA（=−zp_A） | offB | bias |
|---|---|---|---|---|---|---|---|
| FC：Q / K / V / Attn-out | 8 層 × 4 | 125 | 512 | 512 | 各層不同 | 0 | 有 |
| FC：FFN1 | 8 | 125 | 512 | 2048 | 各層不同 | 0 | 有 |
| FC：FFN2 | 8 | 125 | 2048 | 512 | +128 | 0 | 有 |
| FC：Pooler | 1 | 1 | 512 | 512 | — | 0 | 有 |
| FC：Classifier | 1 | 1 | 512 | 2 | 0 | 0 | **無** |
| BMM：Q·Kᵀ（adj_y=True） | 8 層 × 8 head | 125 | 64 | 125 | 非 0 | **非 0** | 無 |
| BMM：P·V（adj_y=False） | 8 層 × 8 head | 125 | 125 | 64 | +128 | **非 0** | 無 |

重點：
- **運算量 95% 以上在 FC**；BMM 主要問題是**對齊**（K=125、N=125 的 stride 不是 4 的倍數，見 §5）。
- offA 最大 +128，`A + offA` 範圍 **[−255, 255] → 需要 9-bit signed**；offB 同理。PE 乘法器規格為 **9b × 9b signed**。
- 累加器 int32 足夠：2048 × 255 × 255 ≈ 1.3×10⁸ < 2³¹。
- ⚠️ .tflite 檔中 FC 權重帶 per-channel scale，但本專案 TFLM 的 `reference_integer_ops::FullyConnected` 只用**單一** `output_multiplier / output_shift`（per-tensor），golden 也是這條路徑產生的。**硬體照 per-tensor 實作即可**，以軟體實際傳入的參數為準。

---

## 2. TFLM → GEMM 參數對應（給澤勳）

### 2.1 FullyConnected（`reference/integer_ops/fully_connected.h`）

| GEMM 欄位 | 來源 |
|---|---|
| A, offA | `input_data`, `params.input_offset` |
| B, offB | `filter_data`, `params.weights_offset` |
| bias | `bias_data`（可能為 nullptr → `bias_addr = 0`） |
| M / N / K | `batches` / `output_depth` / `accum_depth` |
| multiplier / shift / out_off | `params.output_multiplier` / `output_shift` / `output_offset` |
| act_min / act_max | `params.quantized_activation_min/max` |

> 規格書列的「必改檔」是 `reference/fully_connected.h`，但 int8 實際走的是 `reference/integer_ops/fully_connected.h`。兩個都要複製到 `Platform/sw/tflm_patches/` 對應路徑再改。

### 2.2 BatchMatMul（`reference/batch_matmul.h`，由 `batch_matmul.cc::EvalInt8` 呼叫）

`EvalInt8` 把參數**反著傳**（RHS 在前、LHS 在後）。在 `BatchMatMul()` 內部：

| GEMM 欄位 | 來源（`BatchMatMul()` 內的變數名） |
|---|---|
| A, offA | 第二參數 `rhs_data`（= 原 LHS），`params.input_offset` |
| B, offB | 第一參數 `lhs_data`（= 原 RHS，已是 `[N][K]`），`params.weights_offset` |
| M / N / K | `rhs_cols` / `lhs_rows` / `accum_depth` |
| C | `out_ptr[lhs_rows * j + i]` → 即 `C[M][N]` row-major |
| bias | 無（`bias_addr = 0`） |
| batch | 外層 8 個 head，每個 head 一次 GEMM（v1）或用 batch 模式（v2） |

---

## 3. 指令集（CFU，CUSTOM-0 opcode `0x0B`）

- 使用 **`funct3 = 6`**（GEMM engine）；`funct7` 為子指令。保留 Lab 5 的 `funct3 = 5` 不動，方便對照。🔶
- 呼叫：`cfu_raw_op_hw(6, FUNCT7, rs1, rs2)`，回傳值 = `NPU_out`。
- 所有 `SET_*` 都只寫暫存器，1~2 cycle 回 `NPU_done`。
- 暫存器值在 `START` 後保留，下一次 GEMM 只需改有變的欄位。

| funct7 | 名稱 | rs1 | rs2 | 回傳 |
|---|---|---|---|---|
| `0x00` | `RESET` | — | — | 0 |
| `0x01` | `SET_DIM` | `{N[31:16], M[15:0]}` | `K` | 0 |
| `0x02` | `SET_A` | A base address | A row stride（bytes） | 0 |
| `0x03` | `SET_B` | B base address | B row stride（bytes） | 0 |
| `0x04` | `SET_C` | C base address | C row stride（bytes） | 0 |
| `0x05` | `SET_BIAS` | bias base address（**0 = 無 bias**） | — | 0 |
| `0x06` | `SET_OFFSET` | offA（int32，有效範圍 −255~255） | offB（同） | 0 |
| `0x07` | `SET_QMUL` | `output_multiplier`（int32） | `output_shift`（int32，可正可負） | 0 |
| `0x08` | `SET_QOUT` | `output_offset`（int32） | `{act_max[31:16], act_min[15:0]}`（signed 16） | 0 |
| `0x09` | `SET_CTRL` | 控制位元（見下） | — | 0 |
| `0x0A` | `SET_BATCH` 🔶v2 | batch 數 | — | 0 |
| `0x0B` | `SET_BSTRIDE_AB` 🔶v2 | A 每 batch 位移 | B 每 batch 位移 | 0 |
| `0x0C` | `SET_BSTRIDE_C` 🔶v2 | C 每 batch 位移 | — | 0 |
| `0x10` | `START` | — | — | 0（**先阻塞做完全部 CMO**，再放 CPU 走；DMA + 運算在背景進行，見 §3.2） |
| `0x11` | `STATUS` | — | — | `{err[15:8], …, busy[0]}` |
| `0x12` | `WAIT` | — | — | **阻塞**到 C 全部寫回 DDR（收到最後一個 B response），回傳本次 GEMM cycle 數 |
| `0x1E` | `CAP` | — | — | A buffer 容量（bytes），driver 依此決定要不要切 M（§4.3） |
| `0x1F` | `ID` | — | — | 常數 `0x4E505531`（"NPU1"），用來確認 bitstream 版本 |

`SET_CTRL` rs1 位元（**所有 CMO 都在 `START` 阻塞期間做完**）：

| bit | 意義 | 預設 |
|---|---|---|
| 0 | 對 A 範圍做 CMO **writeback**（CPU 剛寫過的 activation） | 1 |
| 1 | 對 B 範圍做 CMO writeback（權重唯讀，通常不需要；BMM 的 B 是 activation，要開） | 0 |
| 2 | 對 C 範圍做 CMO：整條 line 都在 C 內 → **invalidate**；只有部分在 C 內 → **flush**（沿用 Lab 5 `OP_STORE_C` 的作法） | 1 |
| 3 | 保留給 v2 的 B 轉置，V6 忽略 | 0 |
| 4 | V6 在同一 N 區塊中，前一塊寫回可與下一塊 M 的計算重疊 | reset 0，V6 軟體送 1 |

V6 的 WAIT 仍等到最後寫回確認，寫入停滯時禁止覆寫輸出暫存。正規化走另一組 funct3=5，[操作與資料格式](../tools/attention/v6/README.md)。

`STATUS.err`：bit8 = 位址／stride 未對齊、bit9 = 維度超過上限（含 M×K > `CAP`）、bit10 = AXI 回應錯誤。

### 3.1 Driver 呼叫範例（v1）

```c
#define NPU_F3 6
static inline uint32_t npu(uint32_t f7, uint32_t a, uint32_t b) { return cfu_raw_op_hw(NPU_F3, f7, a, b); }

void npu_gemm(const int8_t* A, int lda, const int8_t* B, int ldb, int8_t* C, int ldc,
              const int32_t* bias, int M, int N, int K,
              int32_t offA, int32_t offB, int32_t mul, int32_t shift,
              int32_t out_off, int32_t amin, int32_t amax) {
  npu(0x01, ((uint32_t)N << 16) | (uint32_t)M, K);
  npu(0x02, (uint32_t)A, lda);
  npu(0x03, (uint32_t)B, ldb);
  npu(0x04, (uint32_t)C, ldc);
  npu(0x05, (uint32_t)bias, 0);
  npu(0x06, offA, offB);
  npu(0x07, mul, shift);
  npu(0x08, out_off, ((uint32_t)(amax & 0xFFFF) << 16) | (amin & 0xFFFF));
  npu(0x09, 0b101, 0);      // FC：A writeback + C invalidate/flush；BMM 用 0b111
  npu(0x10, 0, 0);          // START：CMO 做完才回來，之後 CPU 不可碰 A/B/C（§3.2）
  npu(0x12, 0, 0);          // WAIT（回傳 cycle 數，可拿來 profiling）
}
```

> 這組指令建議放在 `Platform/sw/app/npu_isa.h`，硬體與軟體共用同一份常數。

### 3.2 START / WAIT 與 Cache Coherence 的時序（重要）

Lab 5 `Backend_top.v` 的 CMO 仲裁（`npu_cmo_take = npu_cmo_req & ~npu_cmo_busy & ~mem_busy & dcache_rdy`）是建立在「**NPU 做 CMO 時 CPU 停在 EX**」這個前提上的；CMO 與 CPU 的 load/store 同時發生時，D-cache 的請求 mux 會讓 NPU 優先，CPU 那筆請求有被吃掉的風險。所以規定：

```
CPU:  SET_* ... ─ START ════════════╗              ┌ (可做別的事，但不碰 A/B/C) ┐ ─ WAIT ════════╗ ─ 讀 C
                 (EX stall)         ║                                              (EX stall)    ║
NPU:            [CMO: A wb → B wb → C inv/fl] ─done─▶ [DMA 讀 A/B → 運算 → requant → DMA 寫 C] ─done─▶
                 ↑ 唯一碰 D-cache 的時段               ↑ 只走 AXI，完全不碰 D-cache
```

1. **`START`**：NPU 依 `SET_CTRL` 對 A、B、C 做完所有 CMO 後才拉 `NPU_done`，CPU 這段時間停在 EX，與 Lab 5 行為完全相同 → **沿用 Lab 5 已驗證的 `Backend_top.v`，不需修改**。
2. **背景執行**：`START` 回傳後 NPU 只用 AXI，不發任何 CMO。
3. **C 的 CMO 一定要在寫 C 之前做**（不能留到 `WAIT` 後才 invalidate）：若 C 範圍內有 CPU 的 dirty line，在 NPU 寫 C 的期間被 evict，會把舊資料蓋回 DDR、覆蓋 NPU 的結果；而且 C 頭尾若只佔半條 line，事後 invalidate 會把同一條 line 上 CPU 的其他資料丟掉。
4. **`WAIT`**：等最後一筆 AXI write response（`BVALID`）回來才拉 `NPU_done`，保證 C 已經在 DDR。
5. **Driver 規則（澤勳）**：`START` 到 `WAIT` 之間，CPU **不可讀寫 A、B、C 所在的任何 cache line**（包含 C 頭尾和別的 tensor 共用的那條 line），否則該 line 會被重新抓進 cache 而變成舊值。v1 最簡單的做法就是 `START` 後立刻 `WAIT`；之後要重疊別的工作，只能碰無關的記憶體。C 的 base 建議 32-byte 對齊（cache line 大小），可完全避開共用 line 的問題。

---

## 4. 硬體架構與 Tile（給 Jason）

### 4.1 參數

| 參數 | v1（保 80 分） | v2（衝排名） |
|---|---|---|
| Array | **8×8** output-stationary | **16×16** output-stationary |
| MAC/cycle | 64 | 256 |
| 乘法器 | 9b×9b signed（LUT 或 DSP48，由 Jason 決定） | 同左，可混用 DSP + LUT |
| Requant lane | 1 | 1~4 |
| B buffer | 單一 | **double buffer**（搬下一塊 B 與運算重疊） |
| A buffer 容量（`CAP`） | **64 KB**（= 128 × 512） | 依 BRAM 餘量提高到 128 KB 或 256 KB |
| 上限 | M ≤ 128、K ≤ 2048、N ≤ 4096，且 **M × K ≤ `CAP`** | 同左 |

### 4.2 Buffer 配置與 BRAM 預算

A buffer 做成**參數化容量**（Verilog parameter `A_CAP_BYTES`），硬體容量改了，driver 透過 `CAP` 指令自動適應，**軟體不用改**。

| Buffer | v1（8×8） | v2（16×16） | RAMB36 估計 |
|---|---|---|---|
| A buffer | 64 KB（8 bank，依 m mod 8） | 64 / 128 / 256 KB（16 bank） | 16 / 32 / 64 |
| B buffer | 1 塊：8 列 × K ≤ 16 KB | 2 塊（double）：16 列 × K ≤ 2 × 32 KB | v1 ≈ 4、v2 ≈ 16 |
| Bias | 暫存器 | 暫存器 | 0 |
| **NPU 合計** | **≈ 20** | **≈ 32 ~ 80** | |

- Arty A7-100T 共 135 個 RAMB36，還要扣掉 CPU I/D-cache、BootROM、AXI SmartConnect、MIG 等平台本身的用量。**v1 合成後第一件事：看 utilization report 的 BRAM 剩多少**，再決定 v2 的 `A_CAP`。
- 為什麼預設 64 KB 就夠用：整個模型只有 FFN2 的 K = 2048；其他 FC 都是 K = 512（125 × 512 ≈ 62.5 KB，剛好放得下），BMM 的 K ≤ 125。

### 4.3 運算順序

```
driver（澤勳）：
    M_chunk = min(M, CAP / K)            ← 只有 FFN2 會被切：CAP=64KB 時 M_chunk = 32，切成 4 段
    for 每段 M_chunk：送一次 GEMM（A、C 位址往下移 M_chunk 列，B 不變）

NPU（每次 GEMM）：
    DMA 載入 A（M_chunk × K）到 A buffer
    for nb in 0 .. ceil(N/T)-1:                 ← T = array 邊長（8 或 16）
        DMA 載入 B[nb*T .. +T-1][0..K-1] + bias  （v2：與前一塊運算重疊）
        for mb in 0 .. ceil(M_chunk/T)-1:       ← A 在 BRAM 中重用
            systolic array 跑 K 個 cycle → T×T 個 int32
            依序送 requant → int8 → DMA 寫回 C 的 T×T 區塊
```

**切 M 的代價**（只發生在 FFN2）：同一份權重要從 DDR 重讀「段數」次。

| `CAP` | FFN2 段數 | 每層多讀的權重 | v1（8×8）影響 | v2（16×16）影響 |
|---|---|---|---|---|
| 64 KB | 4 | +3 MB | 幾乎沒有（運算本來就比搬資料慢） | FFN2 變成**頻寬瓶頸**，約慢 2 倍 |
| 128 KB | 2 | +1 MB | 無 | 小 |
| 256 KB | 1 | 0 | 無 | 無 |

→ v1 用 64 KB 完全沒問題；v2 若 BRAM 夠，把 `A_CAP` 提高到 128 KB 以上。

- **邊界處理**：M、N、K 不是 T 的倍數時，用 mask 讓超出的 PE 不累加、不寫回（例：M=125、N=2 都要能跑）。
- **權重流量最少**：B（權重）每次 GEMM 只從 DDR 讀一次（切 M 時除外，見上表）。
- **頻寬檢查**（16×16、M=125、K=512）：一塊 B = 8 KB = 2K 個 AXI beat，而運算要 8×512 = 4K cycle → 匯流排效率 ≥ 50% 即可被運算蓋過。

### 4.4 理想效能估計（16×16，65 MHz，不含 overhead）

| 項目 | 每層 cycle | 8 層 |
|---|---|---|
| FC（4×QKVO + FFN1 + FFN2） | 1.57 M | 12.6 M |
| BMM（8 head × 2） | 0.07 M | 0.5 M |
| **合計** | | **≈ 13 M cycle ≈ 0.2 s**（純軟體 ≈ 52.6 G cycle ≈ 810 s） |

> GEMM 加速後，**Non-GEMM op（LayerNorm 的 MEAN/SQUARED_DIFFERENCE/RSQRT、softmax、transpose、ADD/MUL）會變成主要瓶頸** → 你好那塊在後期非常關鍵。

---

## 5. 記憶體與對齊規則

| 規則 | v1 | v2 |
|---|---|---|
| A / B / C base address | **4-byte 對齊** | 任意 byte |
| row stride | **4 的倍數** | 任意 |
| K、N 本身 | 任意（硬體 mask） | 任意 |

為什麼要講這個：BMM 的 P·V 中 A = softmax 機率 `[125][125]`、B = Vᵀ `[64][125]`，Q·Kᵀ 的輸出 C 是 `[125][125]`，**stride 都是 125，不是 4 的倍數**。

- **v1 做法（澤勳）**：軟體把資料複製到 stride = 128 的對齊暫存區再送 NPU；C 寫到對齊暫存區後再複製回 TFLM tensor。K 仍設為 125，多出的 3 bytes 硬體會 mask 掉。
- **v2 做法（Jason）**：DMA 支援非對齊讀（讀整字再位移）與非對齊寫（用 `M_AXI_WSTRB` byte enable），省掉軟體搬移。估計搬移成本每層約 0.3 MB，8 層合計可能上千萬 cycle，**和整個 GEMM 時間同量級，值得做**。
- **AXI 規定**：burst 最長 256 beat、不可跨 4 KB 邊界（沿用 Lab 5 DMA）；**不可修改 AXI 介面**，只可新增 CMO port。

---

## 6. 硬體 Requant 規格（必須 bit-exact）

本專案 **沒有定義 `TFLITE_SINGLE_ROUNDING`**，所以 `MultiplyByQuantizedMultiplier` 走的是 **gemmlowp 雙重 rounding** 版本。硬體每一步都要照下面做：

```c
// 輸入：acc（int32，已加 bias），mul（int32 ≥ 0），shift（int32，可正可負）
int32_t left  = shift > 0 ?  shift : 0;
int32_t right = shift > 0 ?  0     : -shift;

// Step 1：左移（32-bit，與 C 行為相同）
int32_t x = acc * (1 << left);

// Step 2：SaturatingRoundingDoublingHighMul(x, mul)
if (x == INT32_MIN && mul == INT32_MIN) y = INT32_MAX;
else {
    int64_t ab    = (int64_t)x * (int64_t)mul;
    int64_t nudge = ab >= 0 ? (1LL << 30) : (1 - (1LL << 30));
    y = (int32_t)((ab + nudge) / (1LL << 31));   // ⚠️ 是「除法」：向 0 截斷，不是算術右移
}

// Step 3：RoundingDivideByPOT(y, right)
int32_t mask      = (1 << right) - 1;
int32_t remainder = y & mask;
int32_t threshold = (mask >> 1) + (y < 0 ? 1 : 0);
int32_t z         = (y >> right) + (remainder > threshold ? 1 : 0);   // >> 為算術右移

// Step 4：加 offset、clamp、轉 int8
z += out_off;
z = max(z, act_min);  z = min(z, act_max);
C = (int8_t)z;
```

硬體實作重點：
1. Step 2 的「除以 2³¹ 向 0 截斷」：負數時要先加 `(2³¹ − 1)` 再算術右移 31，**直接右移會在負數差 1**，這是最常見的 bug。
2. 32×32 乘法需要 64-bit 結果，用 DSP48 串接並 pipeline（約 3~4 級）。
3. Requant 在 v1 可共用 1 條 lane；FC（K ≥ 512）時 drain 時間遠小於運算時間。
4. **驗證方式**：你好寫一份 `npu_ref.c`（就是上面這段 + §0 的 GEMM），產生 RTL testbench 的輸入／期望輸出；另外隨機測 10⁵ 組 `(acc, mul, shift)` 專測 requant，特別包含負數、`right = 0`、`remainder == threshold` 的邊界。

---

## 7. 分工與責任邊界

| 項目 | 負責人 |
|---|---|
| `NPU.v` 與其子模組、DMA、CMO、requant、timing／時脈 | Jason |
| `npu_isa.h`（共用常數） | Jason 定、澤勳審 |
| FC／BMM kernel 改寫、參數對應（§2）、對齊搬移（§5 v1）、head 迴圈、依 `CAP` 切 M（§4.3）、遵守 START~WAIT 間不碰 A/B/C（§3.2） | 澤勳 |
| 軟硬體開關：`#define USE_NPU`，可切回純軟體做對照 | 澤勳 |
| `npu_ref.c` bit-exact 參考模型、testbench 測資、profiling 表 | 你好 |
| Non-GEMM op 優化 | 你好 |

**改規格的規則**：任何人要改本文件的指令格式或對齊規則，先在 Discord 提出，三人同意後更新版本號再改 code（開會定案後為 v1.0）。

---

## 8. 里程碑

| 日期 | 硬體（Jason） | 軟體（澤勳） | 驗證（你好） |
|---|---|---|---|
| 12/10 | 本文件定案 | 本文件定案 | profiling 表 |
| 12/14 | v1 RTL 模擬通過（8×8、CPU 端 requant 也可） | FC driver 完成，接上 NPU | `npu_ref.c` + testbench 測資 |
| 12/17 ⭐ | v1 上板：硬體 requant、AXI burst | BMM driver + 對齊搬移 | 5 筆測資全過 → **保 80 分，打 tag** |
| 12/21 | v2：16×16、double buffer、非對齊 DMA、拉時脈 | 移除對齊搬移、batch 模式 | Non-GEMM 優化 |
| 12/23 | 凍結、收 utilization／timing | 凍結 | 簡報彙整 |

---

## 9. 待討論（🔶）— 建議決定（開會時逐條確認）

| # | 題目 | 建議決定 | 理由 |
|---|---|---|---|
| 1 | funct3 用 6 還是 5 | **6** | 與 Lab 5 指令乾淨區分，對照舊 code 不會混淆 |
| 2 | START / WAIT 模式 | **START 阻塞做完 CMO → 背景跑 → WAIT 阻塞等寫回**（§3.2） | 保有重疊空間，又完全沿用 Lab 5 驗證過的 `Backend_top.v`，不會跟 CPU 搶 D-cache |
| 3 | 對齊策略 | **v1 軟體補到 stride 128、v2 硬體非對齊 DMA** | v1 最快能動，12/17 先保 80 分 |
| 4 | Batch 模式 | **放 v2** | v1 軟體跑 8 次 head 迴圈，額外成本只有幾十個 CFU 指令 |
| 5 | v1 array 大小 | **8×8**，從 Lab 5 的 4×4 改成參數化 | 64 MAC 在 65 MHz 容易過 timing，穩了再上 16×16 |
| 6 | B 為 `[K][N]`（省 transpose） | **放 v2，看 profiling 再決定** | 等你好的 profiling 表出來，看 TRANSPOSE 佔比是否值得 |
| 7 | A buffer 容量 | **v1 = 64 KB；v2 看 v1 合成後 BRAM 餘量決定** | 見 §4.2、§4.3 |

---

## 10. 向量單元（CFU `funct3 = 7`，Non-GEMM）

實作在 `npu_vec.v`，掛在 CPU 端的 `Backend_top.v`（不經過 `NPU.v`）：`funct3 = 7` 時不會對 NPU 發出 `NPU_start`。
4 個 int8 打包在一個 32-bit word（lane 0 = bit[7:0]）。只用暫存器傳資料，不碰 D-cache，不需要 CMO。
`SET_*` / `ACC_*` / `MAX4` / `SUM4` / `TR_*` 一個週期回應；`EW4` / `SMSUM4` / `SMOUT4` 最多約 14 週期（CPU stall）。

| funct7 | 名稱 | rs1 | rs2 | 回傳 |
|---|---|---|---|---|
| `0x00` | `ID` | — | — | `0x56454331`（"VEC1"） |
| `0x01` | `SET_QMUL` | multiplier（≥ 0） | shift（−31..30） | 0 |
| `0x02` | `SET_QOUT` | output_offset | `{act_max[31:16], act_min[15:0]}` | 0 |
| `0x03` / `0x04` | `SET_LUT_A` / `SET_LUT_B` | index（0..255） | int32 值 | 0 |
| `0x05` | `SET_MODE` | 0 add、1 sub、2 mul、3 squared-diff | — | 0 |
| `0x06` | `SET_MAX` | softmax row max 初值 | — | 0 |
| `0x07` / `0x08` | `ACC_CLR` / `ACC_GET` | — | — | 0 / 累加值 |
| `0x10` | `EW4` | a[4] | b[4] | `requant(mode(LUT_A[a+128], LUT_B[b+128]))` ×4 |
| `0x11` | `MAX4` | x[4] | — | 更新後的 row max |
| `0x12` | `SMSUM4` | x[4] | — | 累加 `LUT_A[max−x]` 後的值 |
| `0x13` | `SMOUT4` | x[4] | — | `requant(LUT_B[max−x])` ×4 |
| `0x14` | `SUM4` | x[4] | — | 累加 4 個 int8 後的值 |
| `0x20` / `0x21` | `TR_PUT0` / `TR_PUT1` | 列 0 / 列 2 | 列 1 / 列 3 | 0 |
| `0x22` | `TR_GET` | column（0..3） | — | 該 column 的 4 個 byte |

- `mul` / `squared-diff` 的乘法運算元為 18-bit signed；driver 在 squared-diff 超出範圍時退回軟體。
- requant 與 §6 相同（共用 `npu_requant.v`）。

