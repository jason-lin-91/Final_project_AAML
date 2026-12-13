# FFN1 和 QKV 的第三輪 GEMM 實測

**Mac 上建議用 `wide`。** 同一批五筆公開測資的 FC+BMM 時間中位數從原版 1,164.65 ms 降至 99.19 ms，**11.74×**。相對上一版 `fast64` 的 124.84 ms，本輪再快 **1.26×**。這個差距主要來自主機內圈，這兩組的命令數、邏輯資料量及有效乘加數相同，Job 的 resident 和 lanes 旗標有別。[12 輪摘要](evidence/ffn1/confirm/summary.csv) · [命令與工作量](evidence/ffn1/account.csv)

FPGA 上新版本的 GEMM、Invoke 和整體倍率均待量。[原版板測](evidence/final-baseline-20261212T155844Z-27746/uart.txt)的 263,304,313,514 cycles 是五筆整體 Invoke，用途是等新板測完成後比較。軟體實作在工作分支 `21fa820`，對照原版 `5ace82f`。未動 NPU.v、未合併。

## 計時怎麼看

五筆合計，每輪含 250 次 FC 與 80 次 BMM。FFN1 是八個把 512 欄展開成 2,048 欄的 FC，共 40 次。QKV 是 attention 的三個投影，共 120 次。每格為該欄 12 輪中位數，單位 ms。最後一欄把全部算子的執行時間相加，未含圖派工、Prepare、讀檔或逐 byte 驗證。[逐輪數據](evidence/ffn1/confirm/rounds.csv) · [計時程式](host_bench.py) · [模型、編譯器及執行檔雜湊](evidence/ffn1/confirm/setup.json)

| 設定 | FFN1 | QKV | GEMM | 相對 pure | 相對 fast64 | 全部算子合計 |
|---|---:|---:|---:|---:|---:|---:|
| pure，未編入 mock | 372.38 | 279.58 | 1,164.65 | 1.00× | 0.11× | 1,506.72 |
| fast64，上一版 | 50.30 | 37.85 | 124.84 | 9.33× | 1.00× | 476.57 |
| lanes，只改 FFN1 | 36.67 | 38.28 | 111.49 | 10.45× | 1.12× | 471.90 |
| **wide，含 QKV** | **36.11** | **26.99** | **99.19** | **11.74×** | **1.26×** | **450.91** |

- 先[單工暖身及篩選七輪](evidence/ffn1/host/summary.csv)，當時 lanes 跑出 15.01×，但連未改動的 QKV 都比 fast64 快 1.31×。這批時間有明顯波動，不能把全部差距歸給 FFN1。[原始計時](evidence/ffn1/host/raw.txt.gz)
- 再取四組各暖身一次，跑三個四輪區塊，每個版本在每個位置出現三次，輪內相鄰的有序版本組合也各三次。不同輪之間的相鄰順序沒有平衡。每次執行都另起程序，算子之間會做驗證讀取。表中採中位數相除。逐輪配對相除再取中位數，wide 對 fast64 為 1.22×，12 輪贏 11 輪。第六輪 wide 160.52 ms、fast64 148.63 ms，完整保留。[原始計時與檢查紀錄](evidence/ffn1/confirm/raw.txt.gz)
- wide 的 FFN1 相對 fast64 為 1.39×，12 輪全勝。QKV 為 1.40×，11 輪勝。全部算子合計相對 pure 為 3.34×，相對 fast64 為 1.06×。其餘算子和圖外成本都會限制整體加速。

## 哪一步省了時間

[舊版](FAST.md)每次處理 64 個 K 元素，共八段。兩個運算元都已完整載入不同 scratch 槽位時，[新內圈](../../Platform/sw/app/gemm_mock.cc)先確認每個 byte 有效，連續讀 512 項。4×4 版本叫 resident，只改 FFN1。wide4 另允許 QKV。兩個版本都仍按舊介面記錄八個邏輯分段。

lanes 和 wide 把八個輸出欄的權重放進 4 KiB 主機暫存區。一次取八列輸入，各取四個相鄰 bytes，同時計算八個輸出欄，讓每次讀入的值可以重用。以後半塊 61 列為例，先算七組八列，再算四列，最後一列單獨處理。只在支援 dot product 的 AArch64 主機上開啟。每筆 FFN1 有 512 個符合條件的計算命令，QKV 再加 384 個。[逐筆計數](evidence/ffn1/by-sample.csv) · [邊界測試](evidence/ffn1/mock-unit/host.log)

## 最少乘加為什麼沒有贏

[原版輸出](evidence/ffn1/zeros.csv)有 9,403,075 / 10,240,000 個 FFN1 值等於量化零點 −128。輸出零點在乘加後才知道。以下三種想法分開驗證。

1. **只省最後的量化。** clamp 在 ReLU 下限等於輸出零點、正倍率、負 shift、TFLM 兩階段取整時使用。若乘加加 bias 的結果不大於 `floor((2^(30−shift)−2^30−1)/multiplier)`，結果必定落在下限。四欄全成立才跳過整組量化。五筆可直接填 7,479,436 個輸出，乘加量不變。篩選輪 clamp 的 GEMM 中位數 192.40 ms，fast64 為 167.84 ms，先不啟用。[門檻與溢位測試](mock_test.cc) · [七輪時間](evidence/ffn1/host/rounds.csv)
2. **只算相對共同值的差額。** 每欄從目前 125 列取眾數，平手取較小的 signed 值。把代表值 p 限制在 `[max(A)−127, min(A)+128]`，讓每個差額都能用 int8 表示。權重零點為 0 時，`(A−zA)W + bias = (A−p)W + [bias+(p−zA)W]`。中括號每次呼叫算一遍，已折入零點時使用折過的 bias 和 zA=0。只有差額剛好為零才跳過。這是[本案針對 Diffy 思路的改寫](PAPERS.md#五把差額與位元拆開看)，無跨測資快取。[driver 原始碼](../../Platform/sw/app/gemm_driver.cc) · [極值及平手測試](evidence/ffn1/mock-unit/driver.log)
3. **高位先算，低位用上界判斷。** 每 32 列每欄取最小值作為基準，差額拆成 `2H+R`，R 只可能為 0 或 1。把所有可能的低位正貢獻加進上界。上界仍在門檻內時可確定輸出為零。公開五筆可證明 6,362,430 個輸出為零，約 62.13%。但整組按欄跳過且高位、低位各付一次 int8 成本時，估算含基準值計算共 7,723,351,858 次乘加，比直接算 5,242,880,000 次多 47.31%。只保留成離線分析。若有按位元收費的硬體，須連同打包與基準成本重測。[推導與獨立逐值核對](ffn1_bound.cc) · [每層數據](evidence/ffn1/bound.csv)

### 差額跳零的代價

在探索資料中選定末三層 op 256、298、340。五筆共有 722,731 / 960,000 個差額為零，約 75.28%。對 2,048 個輸出欄可略過 1,480,153,088 次乘加，扣除 15,728,640 次 CPU 修正後淨省 **1,464,424,448 次**，占全部 FFN1 的 27.93%。25 筆合計淨省 7,176,855,552 次，約 27.38%。層別選擇參考過同一批資料，未驗證隱藏測資。[獨立輸入掃描](ffn1_mode.py) · [逐層差額](evidence/ffn1/mode.csv)

| 五筆合計 | FFN1 含修正 MAC | 全部 GEMM 含 CPU MAC | 相對原版少算 | 記帳資料含比對上界 |
|---|---:|---:|---:|---:|
| 原版 | 5,242,880,000 | 16,369,955,840 | 0% | 未量 |
| fast64 / wide | 5,242,880,000 | 11,096,170,880 | 32.22% | 264.93 MB |
| residual / mix / portable | 3,778,455,552 | 9,631,746,432 | 41.16% | 283.79 MB |

[完整記帳](evidence/ffn1/account.csv)和[逐筆核對](ffn1_account.py)包含 CPU 修正、輸入掃描、差額讀寫、權重與 bias 的讀寫。表中所有啟用 mock 的版本對外 payload 同為 160,313,955 bytes。差額版 CPU 多處理 18,854,400 bytes。計數不含 histogram、索引、主機內圈的暫存搬移或實際 AXI 交易。這些工作的耗時已在主機計時範圍內。

[七輪篩選](evidence/ffn1/host/summary.csv)的 residual 為 261.59 ms，mix 為 243.38 ms，均慢於同批 fast64。單開 center 會修正 bias 但照算每個差額。單開 skip 時，原始輸入在這五筆的末三層沒有 byte 等於 0。兩者合用才能實際跳過乘加。mock 會先轉置小塊權重再逐個非零值累加，失去密集向量內圈的優勢。這個測試無法單獨分離各項額外成本。

**合併判準**　第四輪起改用 [handoff 的 L2 對接方式](TEAM_HANDOFF.md)，不要求組員實作 Mac 的 8×8 內圈。只有當後端能把零值轉成更少的執行週期，且省下的時間超過掃描、更新 bias、搬移、排程及利用率損失時，才值得採用 residual。如果硬體只能整組跳零，從 [mode.csv](evidence/ffn1/mode.csv) 估算，8 列或 64 列一組分別淨省 752,816,128 或 218,681,344 次乘加，尚未扣除打包與重讀權重的時間。

## 怎麼重跑

在 repo 根目錄執行 `bash tools/gemm/run_ffn1.sh`。結果預設放在 `Platform/build/gemm-ffn1`。先驗證 [SHA-256](baseline_inputs.sha256)，再用原版 5ace82f 的 operator trace 核對。第一批七輪篩選、第二批十二輪確認都只用五筆公開資料。壓縮檔保存原始計時和程式 log。

- [15 種正常設定與四種刻意注錯](evidence/ffn1/mock-pc/summary.csv)。每種正常設定通過課程 checker 五筆，另加[固定 seed 的 20 筆合成輸入](suite_main.cc)，每筆 358 個 op 逐 byte 比對。故障組 PASS 表示在預期位置被攔下。[原始逐 op 記錄](evidence/ffn1/mock-pc/profiles.tar.gz)
- [五組 ASan/UBSan](evidence/ffn1/mock-san/summary.csv)另跑公開五筆，計數與 release 相同。portable 採 mix 但不開 panel，chain 同時要求 FFN 串接，先走既有分段串接，不套用整列差額運算。
- [各開關](../../Platform/sw/app/gemm_switches.h)預設為 0。以 fast64 為底，resident 開 FFN1_RESIDENT，lanes 再開 LANES。wide4 改用 RESIDENT_512，wide 再開 LANES。clamp、center、skip 分別開 FFN1_CLAMP、FFN1_CENTER、FFN1_SKIP。stream 為 resident 加 clamp，residual 為 center 加 skip，mix 合用 stream 與 residual。編譯巨集均加 `GEMM_` 前綴。
- [純 C++ 診斷版](evidence/ffn1/scalar/manifest.json)以 `--config portable --scalar` 在 host 的暫存副本建置，排除所有 ARM dot product。原版、候選與 PC 的 1,790 個輸出雜湊及 tensor 資訊一致，課程 checker 均 5/5。兩邊各有 10 個相同的 micro_interpreter.cc 格式警告，保留在[完整編譯及核對紀錄](evidence/ffn1/scalar/build.log)。host 的硬體計數為零，不用於計時。
