# V5 分項實驗

基底 efb3480。先分別對照正規化與矩陣命令，最後驗證兩者合用。官方評分仍採實板五筆 Invoke 累計 cycles / 65 MHz，Mac 僅驗證運算與工作量。[兩項軟體新板測與占比](SW_PAIR.md)另列，五筆從 12.895 秒降到 11.592 秒。以下保留前一輪資料。

## 實板對照

2026-12-22，labpc2，使用相同 65 MHz、256 KiB、組員的八份 kernel patches 與課程 runner。各自乾淨建置，make prog、make run、主選單送一次 t。各量一輪公開五筆。四組都是課程 checker 5/5、10 個 PASS。只有對照版的十個小數可以從文字獨立核對，另外三組十進位列含 NUL，僅可驗證判定旗標和整數計時。未測隱藏資料。

| 版本 | 五筆 Invoke cycles | 秒 |
|---|---:|---:|
| efb3480 關閉輸入融合 | 1,079,068,319 | 16.601051 |
| efb3480 預設 | 877,801,855 | 13.504644 |
| efb3480 加計時探針 | 878,441,308 | 13.514482 |
| efb3480 加係數重用 | 838,443,815 | 12.899136 |

[逐筆資料](../evidence/v5/board/all-cases.csv)與[分項](../evidence/v5/board/results.txt)。[離線包](../evidence/v5/board/review.tar.gz)內有原始 log、來源、測試與來源清單，解開後在 evidence 下執行 `python3 -B verify_evidence.py`。係數重用版 attention_norm.cc 的 SHA-256 為 `8739cdd749e5e874aafeda93ffe2213c8de907198f823c2145d74f6da9b55434`。唯一改動為這個檔案，五筆少 39,358,040 cycles。15 段正規化中，平均與反標準差相同時才能共用一整列係數。公開重播共 5,565 / 9,375 列命中，其他輸入若命中少，新增的讀寫可能抵銷收益。不同工作負載的加速幅度待量。

## 分工與本次方法

組員的八份一般 kernel 在四個軟體設定中都保留。這裡修改的是 Attention 的矩陣派工、融合運算及獨立硬體候選。正規化不屬於 GEMM。15 段融合包含 14 段投影後處理與 1 段輸入端運算，不能全算成矩陣乘法時間。

### 正規化加總

[PULP-NN §IV](https://arxiv.org/pdf/1908.11263#page=5) 使用 32 位暫存器裝四個 INT8。[Data Movement Is All You Need](https://arxiv.org/pdf/2007.00072#page=7) 分析正規化的排列與向量讀寫。這裡用現有硬體指令、對齊讀取和普通整數遮罩，未引入 PULP 的專用指令。保留 [既有 11 步逐列融合](../../../Platform/sw/project/attention_norm.cc) 的每次捨入。[SOLE 演算法 2](https://arxiv.org/pdf/2510.17189#page=5) 的低精度統計可能改變中間整數，因此未採用。

[整組加總](../../../Platform/sw/project/attention_sum.h) 先檢查兩個輸入的 4 byte 對齊。每個有號 byte 以 XOR 轉為非負值，每四個值分到兩個 16 位累加器，各自最多 256 × 255 = 65,280，不會進位到另一半。最後合併並扣回 512 × 128，原有平均函式照常執行。未對齊時保留原取值方式。公開五筆在 Mac 的 9,375 列全走對齊路徑。[單開實板對照](SW_PAIR.md)五筆省 0.699 秒。

### 減少 QK 分數矩陣

[FEXIPRO 第 2 頁 Algorithm 1](https://lihui.info/doc/SIGMOD17.pdf#page=2) 利用 Cauchy–Schwarz 上界排除部分內積。我們的判準是固定模型的量化區間，不估算哪些 token 重要，也不丟掉 V。這裡的整數界限、逐列壓縮與輸出存放方式是本專案的實作。

1. 在 [Prepare](../../../Platform/sw/project/attention.cc) 取得兩側零點與 TFLM 的 BMM 乘數及位移。對第 2、5 層，驗證 LUT 裡與零點同類的分數連續。重算乘數為正、無左移，量化與夾限單調，故可二分搜尋包含零的最大對稱整數區間。以實際 LUT 產生等分數列的機率並檢查為常數。當前模型得到的半徑為 29,686、88,521。數字只在測試參考中固定。
2. 每筆先檢查有效遮罩。對每個頭取得扣掉零點後最大的 K 列平方和。若某 Q 列平方和乘上這個最大值不超過半徑平方，則對該列所有 125 個內積都能證明量化後的 logit 同類。兩邊以 [64 位無號數比較](../../../Platform/sw/project/attention_bound.h)，沒有浮點邊界。未滿足條件的列保留原乘法。
3. [實際派工](../../../Platform/sw/project/attention_layout.cc) 重用 V 尚未使用的暫存，把保留的 Q 列送入現有 NPU。輸出靠右放在原有 128 byte stride 暫存，按原順序從頭展開。已略過的列數始終不超過總空位，所以目的列不會蓋到後續來源。若整個頭都相同，只留第一列。尚未出命令時，準備資料不齊、位址或容量不符會走回原實作。命令送出後 STATUS 報錯即回傳錯誤。
4. [獨立比對](check.py) 依原圖 Q/K 計算每一列的保留遮罩，逐一核對 25 × 2 × 8 × 125 個決定。保留列比較原始分數，被略過的原始分數沒有實體化，改比對原圖分數查表得到的機率。另在原 Softmax 的節點，依原始 trace 逐 byte 比完所有機率。兩種填充值檢查已略過的輸出是否仍被讀寫。實際推論不讀 trace。

### GEMM 硬體

[VTA §3.1](https://arxiv.org/pdf/1807.04188#page=3) 把寫回與計算拆成可並行的模組。[MatrixFlow](https://arxiv.org/pdf/2603.19057#page=7) 討論搬移與運算能重疊的條件。這裡的 [RTL patch](overlap.patch) 僅調整 npu_gemm_v1.v，保留 8×8 陣列、單一輸出暫存、AXI 與軟體指令。上一塊量化完即可開始算下一塊。若寫回尚未完成，下一塊結果留在陣列，收到最後一筆寫入回應後才能覆寫、切換欄或結束。V5 正式硬體沒有此修改。[V6](../v6/README.md) 另實作了 SET_CTRL[4] 可切換的版本。

| Mac Icarus 合成資料，M × N × K | 原始 busy cycles | 重疊寫回 | 減幅 |
|---|---:|---:|---:|
| [前饋擴張 125 × 2048 × 512](../evidence/v5/ffn-rtl.csv) | 2,889,497 | 2,735,777 | 5.32% |
| [前饋縮回 125 × 512 × 2048](../evidence/v5/ffn-rtl.csv) | 2,553,811 | 2,515,381 | 1.50% |
| [完整分數 125 × 125 × 64](../evidence/v5/other-rtl.csv) | 52,188 | 42,580 | 18.41% |
| [縮至 59 × 125 × 64](../evidence/v5/compact-rtl.csv) | 26,456 | 21,972 | 16.95% |
| [縮至 4 × 125 × 64](../evidence/v5/compact-rtl.csv) | 4,557 | 4,557 | 0% |

測試台 RAM 無額外延遲，輸入是合成向量，以上均只量單道硬體命令。另測背壓、4 KiB 邊界、未滿八列、AXI 錯誤與 WAIT。M ≤ 8 時沒有下一塊可以重疊。若頻率下降，單道工作要變快需滿足新頻率／舊頻率 > 新 cycles／舊 cycles。組合收益須重測，不能與軟體減量相加。重新綜合、佈局繞線的 65 MHz 時序與利用率皆待驗。

## 工作量與限制

[四組 Mac ISA 重播](../evidence/v5/summary.json)都通過連續兩輪公開五筆與 25 筆各 358 個節點檢查。三種新設定各做兩種填值、模型識別回退及 ASan/UBSan。[原始紀錄](../evidence/v5/checks.tar.gz) 含這些檢查與額外 4 組硬體對照。[原有 16 組 RTL 對照、FFN 重排測試](../evidence/v5/experiments.tar.gz) 附完整參考與測試程式。未測隱藏資料。

- 五筆共 10,000 列動態分數，省掉 5,805 列，QK 邏輯乘加 80,000,000 → 33,560,000。全部矩陣命令 350 → 321，總邏輯乘加 11,587,953,920 → 11,541,513,920，少 0.4008%。每道命令以 M × N × K 計，未計補齊和 CPU。25 筆省 28,551 / 50,000 列。見[每頭列數](../evidence/v5/bounds.csv)。
- [舊分項重算](../evidence/v5/totals.txt)顯示第 2、5 層原分數矩陣與查表五筆分別花 0.656、0.653 秒。新方案要把掃描、壓列、矩陣、填值、查表全部加起來低於對照才值得留。這是 efb3480 的觀察。[新分項](SW_PAIR.md)已比對同一版本開關前後，該段由 1.307 降至 0.706 秒。
- 額外評估 [Deja Vu](https://proceedings.mlr.press/v202/liu23am/liu23am.pdf) 的動態稀疏方向與 [SCNN](https://arxiv.org/pdf/1708.04485) 的壓縮資料流，只接受所有位置均等於量化零點的欄。[前七層 FFN2 五筆測試](../evidence/v5/report.log) 四欄補齊後可減少該段 60.536% 邏輯乘加，純軟體需掃 8,960,000 bytes、重排寫出 18,019,456 bytes。按舊控制器的樂觀時間下界，全部額外 CPU 成本平均每寫出 byte 必須低於 3.661 cycles 才有機會回本。未接入推論，沒有速度主張。

## 重跑

從 repo 根目錄執行。前兩行驗封存，其餘重跑，需要空白輸出目錄、C++、Python 3。RTL 模擬還需 Icarus Verilog。最後一行會跑完整尺寸的兩層前饋矩陣，時間較長。

```sh
python3 -B tools/attention/v5/recheck.py  # 歷史封存，讀 git 的 da7d5e2 來源
python3 -B tools/attention/v5/hardware.py
python3 -B tools/attention/v5/gemm_status.py
python3 -B tools/attention/combined.py --out Platform/build/v5-base
python3 -B tools/attention/v5/check.py --out Platform/build/v5-check
python3 -B tools/attention/v5/hardware.py --small --full
```

要複核 FFN 的替代路線，可用 `hardware.py --out <新目錄>` 展開原始檔與 log，查看其中 GEMM-kernels-v5/ffn/report.py。該腳本以封存的 trace.csv 和 jobs.csv 重算。完整重建 trace.csv 需要舊版 trace 的 SHA-256 與模型，見同目錄 run.sh。

### 實板重跑設定

在 repo 根目錄執行 `python3 -B tools/attention/v5/check_defaults.py` 會先核對目前的 880 個建置輸入與四組開關，再用 da7d5e2 核對 [both 實測建置紀錄](../evidence/sw-pair/review.tar.gz)，包含預設、四組覆寫與官方程式來源。

保留點 71f57df 與這次實驗的對照分開。V5 實測硬體沿用既有版本。每個設定從獨立乾淨目錄建立，保持官方 `make prog`、`make run`、`main>` 送一次 `t`，以五筆 Invoke 總 cycles / 實際 CPU Hz。不要以切換旗標後沿用舊物件的方式比較。現在預設兩項均為 1，直接執行 `make prog && make run` 即可。舊實測提交 1e85551 的預設為 0，若在該版重現合開需明列兩個 1。

| 軟體候選 | 加在 make run 後面的參數 |
|---|---|
| 係數重用對照 | `ATTENTION_PACK_SUM=0 ATTENTION_QK=0` |
| 分組加總 | `ATTENTION_PACK_SUM=1 ATTENTION_QK=0` |
| 分數矩陣減量 | `ATTENTION_PACK_SUM=0 ATTENTION_QK=1` |
| 合開 | 無，或明列 `ATTENTION_PACK_SUM=1 ATTENTION_QK=1` |

獨立 RTL 候選在乾淨副本單獨 `git apply tools/attention/v5/overlap.patch`，確認產生的新硬體報告滿足 65 MHz、資源限制後才進行五筆對比。若要歸功給寫回重疊，軟體選項必須一致。舊硬體的 timing 不能證明新硬體通過。
