# GEMM 固定 32-bit 描述表 v1

**第一次和 RTL 對答案，請先看 [wire.json](evidence/integration/wire/wire.json) 裡 mode 2 的 FC 與 BMM。** 兩筆都只回傳 signed int32 的內積 D。先比 D，再由 CPU 加 bias 和量化。這是 [minimal 交接提案](TEAM_HANDOFF.md#L7)的軟體驗證。RTL 介面待組員確認，未接實體、未測板上 cycles。

## 如何讀一筆命令

[描述表](../../Platform/sw/app/gemm_wire.h)共 24 個 little-endian 32-bit word，合計 96 bytes。所有欄位的位移、總長和 4-byte 型別對齊都有編譯期檢查。[軟體端](../../Platform/sw/app/gemm_mock.cc#L811)將命令副本按 32 bytes 對齊，僅在同步呼叫期間綁定。固定用 `funct3=7`、`funct7=0`，`rs1` 指向本次描述表，`rs2=96`。實際工作類型在第 1 個 word，以下編號從 0 開始。

| Word | 欄位順序 | 編碼與用途 |
|---|---|---|
| 0–1 | version, mode | version 固定為 1。mode 1 回傳單個內積，2 寫 D，3 寫 Y，4 載入 A，5 載入權重 |
| 2–4 | a_addr, b_addr, dst_addr | 各緩衝區第一個 byte。第 4、5 模式只用 a_addr 放來源 |
| 5–7 | m, n, k | 一個 tile 的有效列數、輸出欄數、完整累加長度 |
| 8–10 | stride_a_bytes, stride_b_bytes, stride_dst_bytes | 相鄰兩列起點的 byte 距離，包含列間空隙。mode 2 必須是 4 的倍數且至少 4×N；mode 1 固定 4 |
| 11–12 | za, zb | signed。運算用的兩個零點，已折入 bias 的補償不可重扣 |
| 13–14 | bias_addr, has_bias | 只在 mode 3 使用。has_bias 為 1 表示 N 個 signed int32，為 0 時位址必須是 0 |
| 15–19 | multiplier, shift, zy, lo, hi | signed。只在 mode 3 使用，依原 TFLM 量化後限制輸出範圍 |
| 20 | flags | bit 0 表示 B 以 K×N 排列。bit 1–4 依序是 resident、zero_clamp、skip_zero、lanes 等 mock 選項。minimal 與 handoff 的 flags 都是 0 |
| 21–22 | slot, load_bytes | 只在 mode 4、5 使用。slot 為 0 或 1，長度以 byte 表示 |
| 23 | reserved | 必須是 0 |

表中未標記 signed 的欄位均為 unsigned。未用欄位填 0。原生 [Job](../../Platform/sw/app/gemm_mock.h) 保留元素列距，只有 [encode](../../Platform/sw/app/gemm_mock.cc#L652) 轉成 byte。例如 FC 的 A 為 2×5、B 為 3×5，三個列距在 mode 2 為 5、5、12，mode 3 為 5、5、3。若 D 每列另有兩個 int32 空格，mode 2 的第三個列距改成 20。解碼先查長度、版本與欄位，再按實際列距檢查包含空隙的整個範圍。[解碼入口](../../Platform/sw/app/gemm_mock.cc#L793)只接受已綁定的描述表。[載入](../../Platform/sw/app/gemm_mock.cc#L719)與[計算](../../Platform/sw/app/gemm_mock.cc#L743)都經過此入口。

Mac mock 為單一同步命令保留 5 個 32-bit ID。描述表用 `0x10000000`，A 或載入來源用 `0x20000000`，B 用 `0x30000000`，目的區用 `0x40000000`，bias 用 `0x50000000`。對應的完整主機指標和可用 byte 數保存在 [Bindings](../../Platform/sw/app/gemm_mock.h)，返回即解除綁定。ID 只在該次呼叫有效，每筆向量須重新配置內容。呼叫端負責提供真實可用的記憶體。這些 ID 不能直接當板上實體位址，接 RTL 時須換成雙方約定的 byte 位址。

mode 2–5 的 rd 成功為 0，錯誤為 1。mode 1 用 rd 的全部 32 bits 回傳有號 D，由 CPU 複製到目的區，`1` 也可能是合法答案。mock 以 `gm::error()` 區分錯誤，直到 `reset()` 才清除。若將來 RTL 支援 mode 1，還要另訂錯誤回報方式。

## 給 RTL testbench 的例子

[八筆向量](evidence/integration/wire/wire.json)依序為 FC 的 mode 1、2、3，BMM 的 mode 1、2、3，以及兩筆載入。每筆可獨立重播，`fields` 提供欄位值，`descriptor_le` 是依記憶體順序列出的 96 bytes 十六進位內容。先依 `a`、`b`、`bias_le` 填入對應緩衝區，再核對 `rd_le`、`dst_le` 或 `slot_data`。mode 1 只測第一格。

以 mode 2 的 FC 為例，先將 A 和 B 的 int8 值擴位，再扣命令的 zA、zB。每格計算完整 K 項的 `(A[i,k] − zA) × (B[j,k] − zB)` 後加總，依列得到 `51, -24, -10, 39, -7, 56`。前三個 little-endian word 是 `33000000 e8ffffff f6ffffff`。若第一格為 54，請查是否先加了 3 的 bias。BMM 的 zA、zB 分別為 −3、2，第一格應為 23。[原始輸入及中間值](evidence/interface_examples.json)和 [D、Y 對照](evidence/integration/wire/vectors.json)可逐格核對。

## 要請組員確認的六件事

| 項目 | 對接前要確認的細節 |
|---|---|
| 指令編碼 | 可用的 opcode、funct3、funct7、rs1 位址、rs2 長度、端序、對齊、版本協商、錯誤碼。能否先只支援 mode 2？ |
| 容量 | A、B、D 各有多少可用 bytes？mock 上限為 M、N 各 64、K 為 2,048。若按 64 分段，A、B 各段最多 4,096 bytes，完整 64×64 的 D 需要 16,384 bytes。能否保留完整 K 的累加值並正確處理尾列？ |
| done 時序 | done 是否等到最後一次 AXI 寫入回應？錯誤、逾時如何回報？CPU 何時可以覆用描述表和目的區？ |
| D 寫回格式 | 是否為 row-major signed int32、little-endian、byte stride，且只寫有效列與欄？能否保留跨列空隙和相鄰哨兵？ |
| 零點由誰扣 | 是否由 NPU 擴位後扣命令中的 zA、zB？FC 的 fold 由 CPU 處理，BMM 的兩個零點都可能非零。應避免重扣或漏扣 |
| cache 同步由誰做 | CPU 或硬體誰負責清出描述表和輸入、處理目的區髒資料、完成後使 CPU 快取失效？輸出是否可獨占完整 cache line？mock 的 publish 和 acquire 只檢查軟體存取範圍 |

## 重跑軟體驗證

在 repo 根目錄執行以下命令，輸出留在新建置目錄。

```bash
GEMM_UNIT_BUILD=Platform/build/wire-replay bash tools/gemm/run_mock_tests.sh
```

[測試程式](wire_test.cc)會將描述表複製成 byte 後重建，測非緊密列距、改變序列化零點、改綁目的區、失效 ID、錯誤版本、非法 flags、欄位衝突與越界。[腳本](run_mock_tests.sh)逐一核對原生、強制 scalar、ASan 與 UBSan 的輸出，另由 Python 依照固定欄位順序和[獨立向量](evidence/interface_examples.json)重建每個 word 及 payload。[執行紀錄](evidence/integration/wire/host.log)包含編譯器、參數、檔案雜湊及通過項目。預設關閉 GEMM_MOCK 時仍走原 CFU。
