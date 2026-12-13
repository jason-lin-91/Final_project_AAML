# BERT-Medium ｜ 哪些改動最值得先量

**先讓一個輸出區塊在 NPU 內累加完，再擴大資料重用，最後考慮少算。** 首輪用兩個 FFN 矩陣和兩種 attention 矩陣驗收。driver 和 RTL 的第一個交付點是同樣的 int32 結果，下一個是逐 byte 相同的 int8。可直接轉給組員的版本在[對接與合併草案](TEAM_HANDOFF.md)。

本頁保留原版 `5ace82f` 的事前分析。後續 mock 實驗的結果請看[實際記帳與排序](RESULTS.md)。已完成的工作為[原版量測](REPORT.md)、模型結構分析、離線算術範例。以下硬體尺寸、流量與排程均為提案或估算，尚無加速版實測。

## 先分清楚兩個比較對象

- **自己的加速倍率**用[原版五筆 Invoke](evidence/final-baseline-20261212T155844Z-27746/uart.txt)的 263,304,313,514 cycles ÷ 65,000,000 Hz（約 4,050.836 秒），除以候選同五筆的總時間。原版計時只包 [interpreter.Invoke()](../../Platform/sw/app/tflm_runner.cc#L81)。同頻可用總 cycles 相除，異頻用 `(C原 / f原) ÷ (C新 / f新)`。另列單筆時間，避免平均掩蓋某些輸入退化。
- **課程基本門檻**還要實作 FC 與 BMM 硬體加速、通過輸出驗證、時脈以 5 MHz 為單位、slack 非負，效能至少達到 SIMD MAC 加 AXI burst 的參考實作。[評分規定](https://nycu-caslab.github.io/AAML2026/project/final_project.html#grading-policy)把基本要求和 latency 排名分開。該參考實作的同條件總時間尚未取得，請團隊向 TA 索取版本、設定和數字。單靠今晚的軟體時間無法判定過門檻。

## 1　先量四種工作

MAC 是一次乘法加累加。以下按單筆完整推論的矩陣尺寸計算，分母只有 FC 和 BMM，未計入其餘算子。**乘加占比不能當成時間占比。** 每個矩陣的 MAC = batch × M × N × K。[逐 op 與彙總資料](evidence/workload.txt#L361)由[原模型](../../Platform/sw/models/bert_medium_int8.tflite)直接讀取。

| 工作 | 代表 op，從 0 起算 | 每個矩陣的 M × N × K | 單筆合計 MAC | 占比 |
|---|---|---|---:|---:|
| FFN 展開與縮回，各 8 次 | 46、47 | 125 × 2048 × 512 和 125 × 512 × 2048 | 2,097,152,000 | 64.05% |
| Q、K、V 和輸出投影，共 32 次 | 17、20、28、34 | 125 × 512 × 512 | 1,048,576,000 | 32.03% |
| 兩種 BMM 各 8 次，每次 8 個 head | 23、31 | 125 × 125 × 64 和 125 × 64 × 125 | 128,000,000 | 3.91% |
| 末段兩個 FC | 354、356 | 1 × 512 × 512 和 1 × 2 × 512 | 263,168 | 0.008% |
| 合計 | 50 FC、16 BMM |  | 3,273,991,168 | 100% |

**第一個測試選 op 46 → 47。** 一對就包含兩種大矩陣，能同時發現長 K 切錯、bias 重複累加、ReLU 遺漏、寫回資料過多。另用 op 23、31 抓轉置和雙邊 zero point。後兩個 FC 先確保正確，量出啟動成本再選擇路徑。[首層資料流](evidence/workload.txt#L20)與[末層](evidence/workload.txt#L356)。

### 第一次量測如何判讀

1. 開一個僅用於診斷的版本，先對 FC、BMM 入口按形狀記錄呼叫數與 64-bit cycles。外層含轉置，內層分出打包、同步、發命令至完成、CPU 後處理。計數器只讀，先存 RAM，Invoke 外再印。除非另獲授權，其他算子用總時間扣掉互斥的 FC 與 BMM 區間列為「其餘」，不改其他 kernel。[計時函式](../../Platform/sw/app/perf.h#L17)與[算子呼叫點](../../tflite-micro/tensorflow/lite/micro/micro_graph.cc#L172)。
2. 同一 bitstream、時脈、輸入做成對比較。診斷版用來找方向，正式版關閉額外計時和 checksum。記錄父版與新版各自的 SHA、建置旗標、實際路徑、五筆 golden、週期、時脈與完整 timing summary。不要把重疊的 DMA 和計算週期相加。
3. 判斷是否值得做下一步。設目前 FFN 時間占比為 p，想要整體加速 S 倍，理想上即使 FFN 耗時歸零，也要 p ≥ 1 − 1/S。若另外增加了占原時間 h 的開銷，FFN 本身需加速 r 倍，使 `(1−p) + p/r + h ≤ 1/S`。例如想要 10 倍，所有被加速路徑合計至少要涵蓋 90% 的原始時間，且還得留出實際執行與搬移時間。p、r、h 待量。

## 2　先把資料搬運降下來

**優先事項是 K 跨塊保留 int32 累加值。** 假設每次讀 64 個 K，直接把中間和寫到外部、下次再讀回，單筆將多出約 **360.48 MB** 的邏輯搬移。這是對「每塊都寫回」排程的估算，尚未知道組員是否已經避免。若已有片內累加，就直接比較下表的 32 和 64。

| 輸出區塊 T × T | 完整 K 的工作數 | 如果 K 每 64 項都另發一次 | A、B、Y 合計估算 | 緩衝最低資料量 |
|---|---:|---:|---:|---:|
| 8 × 8 | 98,369 | 819,720 | 834.86 MB | 2.25 KiB |
| 16 × 16 | 24,609 | 205,064 | 420.62 MB | 5 KiB |
| 32 × 32 | 6,161 | 51,336 | 213.50 MB | 12 KiB |
| 64 × 64 | 1,545 | 12,872 | 109.94 MB | 32 KiB |

[計算程式](inspect_workload.cc#L42)和[原始估算](evidence/workload.txt#L370)。每個輸出區塊各自讀 A、B，片內保留一塊 int32 累加值，最後只寫一次 int8。假設只搬有效值，輸入雙緩衝，MB 採十進位。每個矩陣的 bytes 為 `ceil(N/T)·M·K + ceil(M/T)·N·K + M·N`，再乘 batch。每個 K 邊界若溢出到外部，多 `8·M·N` bytes。緩衝容量為 `4T² + 4·T·64` bytes。未計入 bias、命令、對齊、轉置、cache、bank 分割和實體 BRAM 浪費，不能當成 DDR 流量或延遲量測。

**T 是儲存和排程範圍，與同時運算的乘法器數量分開。** 例如保留 32×32 個結果，可以由較小乘加陣列分多輪算完。先固定運算陣列比較 T=32、64。若已能跨區塊留住權重，上表會高估重讀量，改以實際 AXI 有效傳輸和停頓判斷。升級的條件是 `C64 / f64 < C32 / f32` 且時序合格。若兩者同頻，直接看五筆總 cycles。只有在計算單元經常有資料可用、增加平行度能縮短時間時，才加乘法器。

### 給硬體組員的第一個尺寸判斷

先問「每個 NPU cycle 能持續收到幾個有效 bytes？」假設一個 8×8 運算陣列每 cycle 做 64 MAC，且和 [32-bit AXI 讀取通道](../../Platform/hw/srcs/NPU.v#L82)同頻，每個成功的讀取 beat 最多載入 4 bytes。採上表排程，為維持峰值所需的平均讀取量為 `64 × (A_bytes + B_bytes) / 3,273,991,168`。

- **T=32** 需要 4.054 bytes/cycle。即使每 cycle 都成功讀到一拍，這個排程也無法全程餵滿 64 MAC/cycle。若測到更高的資料重用、跨 tile 保留輸入或時脈比不同，須重算。
- **T=64** 需要 2.030 bytes/cycle。若實測平均低於這個值，先改善有效 burst 和重用。達到也只代表讀取頻寬有機會足夠，還要看 bank 衝突、管線空泡、寫回與同步。
- **實驗順序**　先固定 8×8 比兩種 T，報每 cycle 有效讀取 bytes、有效 MAC、AXI 等待與尾塊空轉。若組員已有不同陣列，代入真實每 cycle MAC 即可。這項估算沒有假設板上已經有 8×8 陣列。

### 微架構與 driver 的下一步

| 量到的現象 | 優先試的單一變更 | 為什麼與何時保留 |
|---|---|---|
| DDR 等待很多、CPU 每小塊都發指令 | 一個命令跑完整 K，先預取下一組 A/B 再切換緩衝 | 現有 [NPU](../../Platform/hw/srcs/NPU.v#L90) 是範例，AXI 介面保持不變。內部 burst 與重疊能否生效，靠交易與等待計數驗證。若下一塊資料未及時到，檢查 burst 長度、對齊與仲裁。 |
| 後處理與寫回佔比高 | 片內做 bias、雙重捨入、clamp，最後寫 int8 | 單筆共 [6,120,514 個輸出](evidence/workload.txt#L369)。只看輸出寫入，從 4 bytes 變 1 byte 可少 18,361,542 bytes。還可能省 CPU 讀回，需實測。若數值不同、時序失敗或總時間上升，回退到 int32。 |
| 大量重複發送同一份權重 | 先固定一組輸出欄，讓同一組權重供多列使用 | FFN 的 K=2048 需要平衡權重重用與累加緩衝。比較每個 MAC 的有效讀取 bytes 和整體時間，不能只看單一 tile。 |
| NPU 已很快，整體仍慢 | 重新量轉置、同步和其餘時間 | 若 GEMM 所剩時間已不足以形成目標增益，把證據交給負責其餘算子的組員，另議範圍。 |

## 3　針對這個模型的三個取捨

**FC 先試把輸入零點折進 bias。** [原版運算](../../tflite-micro/tensorflow/lite/kernels/internal/reference/integer_ops/fully_connected.h#L139)在每個乘積扣零點。這份模型的 FC 權重零點全部為 0，可改寫成 `b'[j] = b[j] − zA·sum(W[j,:])`，配合 raw int8 dot 使用。若硬體已扣 zA，就不能再用折過的 bias。對[全部 37,378 個輸出通道](evidence/workload.txt#L368)讀取真實權重與 bias，以 int64 計算兩種形式的絕對上界 `|b'| + 128·sum|W|` 及 `|b| + (128 + |zA|)·sum|W|`，最大 18,061,607，可放進 int32。這項[檢查](inspect_workload.cc#L111)只覆蓋該模型進入 requantize 前的累加，沒有驗證後續左移與 RTL。保留[現有單組 multiplier 與 shift](../../tflite-micro/tensorflow/lite/micro/kernels/fully_connected_common.cc#L55)，不要順手改成另一套量化。若要預算，先確認 TA 對 Prepare 的規定，另列初始化時間與約 149,512 bytes 的表格空間。

**BMM 要分兩條資料路徑。** [op 23](evidence/workload.txt#L26) 的 B 已按每列一個 key 排好，`adj_y=1`。 [op 31](evidence/workload.txt#L34) 的 V 是每個 head 一個 125×64 矩陣，`adj_y=0`，原版會先轉成 64×125。沿用[現有 transpose](../../Platform/sw/tflm_patches/tensorflow/lite/micro/kernels/batch_matmul.cc#L504)跑通，再量要不要把轉置併到讀取。注意 [patch 先傳 RHS](../../Platform/sw/tflm_patches/tensorflow/lite/micro/kernels/batch_matmul.cc#L417)，數值的 zA 仍屬於原 LHS，zB 仍屬於原 RHS。若想保留窄乘法器，可比較 raw dot 減 zB·sum(A) 減 zA·sum(B) 加 K·zA·zB 的版本，必須計入每次動態算 row sum 的成本。

**先讓 FFN 正確，再做跨算子重用。** [op 46 的融合 ReLU 與 op 47](evidence/workload.txt#L49)之間必須保留完全相同的 int8 中間值，不能直接把 int32 送入第二層。以每層中間 tensor 寫一次再讀一次為假設，全省掉為 `8 × 125 × 2048 × 2 = 4,096,000` bytes。若每次只保留 8 列，中間值就要 16 KiB，還要留給權重與累加器空間。若因此重讀更多權重，可能更慢。Q、K、V 的[同一輸入](evidence/model-audit.txt#L3)若原本各讀一次，改讀一次只省 `8 × 2 × 125 × 512 = 1,024,000` bytes，且三組輸出量化不同，op 17、20、28 之間穿插其他運算。先確認片上資料能活到 V 且沒有被覆寫。以上節省量與前面各方案有重疊，不可直接相加。

## 4　少算表怎麼接才不破壞正確性

建議介面為 `plan(model_hash, sample_epoch, op_id, head) → ALL | ROWS | SKIP`。ROWS 明確列出半開區間和所屬維度。表缺失、版本不合、超界、未知消費者或重用已失效都走 ALL。不要把測資編號或特定輸出寫死。

- [五筆公開 mask](evidence/workload.txt#L2)有 12、2、20、45、125 個 1。只有這個觀察不能證明 padding 的輸出可忽略。QK 的 query 列、key 欄、attention × V 的 K 軸是不同維度。裁掉 key 可能改變 [softmax 前的遮罩及正規化](evidence/workload.txt#L26)。先用原長度計算，驗證每個消費者需要的範圍。
- **先解決規格衝突。** 若要求每個 op 的整個輸出逐 byte 一致，直接跳過、只填第 0 列、或讓中間值只留在硬體上，都不能只拿最終 PASS 當作驗收。除非可重建所有應驗的 bytes，這些功能維持關閉。若要改成只驗有效輸出，需要另外確認規格並分開報告。第一輪用少算表做影子統計，記錄「原本想省哪些」，仍然全算。
- 建議以課程原有 checker 驗公開 golden，另用同一原版 TFLM 的逐 op 原始輸出驗候選。前者依[絕對誤差](../../Platform/sw/models/bert_stream_fe_profile.cc#L104)，後者要求每 byte 相同。兩種檢查分開保存。[Mac 額外逐 byte 關卡仍未通過](REPORT.md#A1-結果與重跑)，這是驗收提案，尚未改動舊關卡或自動放行開發。

## 5　建議排程與交付

- **12/13–14**　確認介面、TA 參考實作、建置設定和驗收口徑。雙方對[小向量](evidence/interface_examples.json)，定下 driver 與硬體各自的責任。
- **12/15–17**　先全算。PC 用 5 筆公開加 20 筆固定種子，逐 op 比對，涵蓋全關、單開、組合、邊界、錯誤注入與 sanitizer。硬體端同步做 RTL 模擬。只有兩邊通過的路徑才進板測。
- **12/18–20**　上板量 int32 完整路徑，先取得兩種 GEMM 都能跑的穩定版，再依瓶頸挑一項改動。若進度落後，優先砍少算與跨層融合。
- **12/21–23**　鎖候選、從乾淨 checkout 跑官方流程，保存五筆結果、實際頻率、時序與資源、回退版和每人負責的投影片。課程[提交截止](https://nycu-caslab.github.io/AAML2026/project/final_project.html#submission)為 12/24 10:00，採 main 的提交時間。[簡報](https://nycu-caslab.github.io/AAML2026/project/final_project.html#presentation)同日 10:10 開始，每組最多 5 分鐘。提交、公開與 main 合併均留待團隊決定。

## 離線重現

從 repo 根目錄執行。以下只讀模型、編譯兩個獨立分析工具，結果放在暫存目錄，與已保存的輸出比對。

```bash
set -e
d=$(mktemp -d)
shasum -a 256 -c tools/gemm/baseline_inputs.sha256
c++ -std=c++17 -O1 -I tflite-micro -I tflite-micro/third_party/flatbuffers/include \
  -I Platform/sw/models tools/gemm/inspect_workload.cc -o "$d/inspect"
"$d/inspect" > "$d/workload.txt"
cmp "$d/workload.txt" tools/gemm/evidence/workload.txt
c++ -std=c++17 -O2 -I tflite-micro -I tflite-micro/third_party/flatbuffers/include \
  -I tflite-micro/third_party/gemmlowp -I tflite-micro/third_party/ruy \
  tools/gemm/interface_examples.cc -o "$d/examples"
"$d/examples" > "$d/interface_examples.json"
cmp "$d/interface_examples.json" tools/gemm/evidence/interface_examples.json
```
