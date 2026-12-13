# 第二輪 GEMM 實驗

**Mac 上最快的是 fast64。** 公開五筆合計，FC 和 BMM 中位數從原版路徑的 1.173 秒降到 0.109 秒，約 **10.78×**。同一輪重跑上一版 group32，為 0.519 秒，新版快 **4.76×**。主要加速來自主機 SIMD。**板上 GEMM 和整體 Invoke 加速倍率仍待量。** [五輪時間摘要](evidence/fast/host/summary.csv) · [單輪原始值](evidence/fast/host/rounds.csv)

## 怎麼判斷哪一招有用

每個版本先暖身一輪，然後輪換次序、單工跑五輪。每一輪的計時數字都是同一批五筆、250 次 FC 和 80 次 BMM 的算子總時間。以下每一個倍率都先取該版本五輪的中位數再相除。第一輪舊報告的 group32 為 2.40×，本輪重測為 2.26×。不同批次的純軟體時間變動明顯，這裡只在同一批內比較。[計時程式](host_bench.py) · [編譯器與二進位識別](evidence/fast/host/setup.json)

| 設定 | 公開五筆中位數 | 五輪範圍 | 相對 pure | 用來驗證什麼 |
|---|---:|---:|---:|---|
| pure | 1,173.46 ms | 1,046–1,451 | 1.00× | 未編入 mock 的原版路徑 |
| group32 | 518.67 ms | 509–928 | 2.26× | 上一版的 32 列整組跳零 |
| reduce32 | 472.34 ms | 431–561 | 2.48× | group32 加相同列重用與恆定欄 |
| packed32 | 133.25 ms | 124–140 | 8.81× | group32 只換 Mac 內圈 |
| fast32 | 113.06 ms | 112–122 | 10.38× | 兩招合用 |
| **fast64** | **108.86 ms** | **108–121** | **10.78×** | FFN2 改 64 列一組 |
| fast16 | 128.52 ms | 121–150 | 9.13× | 16 列一組，打包量增加 |
| fast125 | 118.80 ms | 110–134 | 9.88× | 一次壓完整 125 列 |

fast64 在五輪都最快，但 fast32、fast64 與 fast125 的範圍重疊。逐輪用 pure 除以 fast64 是 9.62、9.86、10.83、13.33、10.35 倍。第 4 輪 pure 較慢，原樣保留。[完整 PC 計時紀錄](evidence/fast/host/raw.txt.gz)

- **可攜的 driver 優化**在同樣 32 列、同樣舊 mock 內圈下，group32 → reduce32 約 **1.10×**。換成相同的新版內圈，packed32 → fast32 約 **1.18×**。
- **主機加速**在完全相同的 GEMM 命令、資料量和工作量下，reduce32 → fast32 約 **4.18×**。原內圈已有單一內積 SIMD，新版用 [4×4 個輸出](../../Platform/sw/app/gemm_mock.cc#L260)共用向量載入，並在符合條件時做[四欄定點量化](../../Platform/sw/app/gemm_mock.cc#L219)。保留兩次取整、負值中點校正及溢位檢查。僅支援 dot product 的 AArch64 生效，其他架構回原路徑。K 尾端可能在本機補零，MAC 記帳只列有效元素。
- **各算子加總**的中位數從 1.517 秒降至 0.427 秒，約 **3.56×**。包含其餘算子，未含讀檔、逐 byte 檢查、圖派工和 Prepare。整段 Invoke 仍須在板上另量。

## 保持逐 byte 正確的兩個捷徑

1. **同一矩陣的相同列只算一次。** 同一個 BMM head 內，左矩陣兩列完全相同，右矩陣和量化參數也相同，便會得到相同輸出。先對少量 bytes 算索引，再用 memcmp 核對整列。依初次出現的順序壓成小矩陣，算完後從最後一列往前拷回，避免蓋掉還需要讀的結果。每一次呼叫重建表，不跨 head、op 或樣本讀答案。[RowMap](../../Platform/sw/app/gemm_driver.cc#L172) · [索引碰撞、全相同、全不同、不同 head 測試](evidence/fast/mock-unit/driver.log)
2. **投影 FC 的恆定欄移入當次 bias。** 若某一個 k 位置在本次所有列都一樣，所有輸出列對第 j 欄都會多出相同的 `(A[0,k] − zA) × (W[j,k] − zW)`。這項只算一次，按目前實際的零點與 bias 處理，兼容先前的 Prepare 折 bias。只在一列以上才執行，剩一列直接用 dense GEMM。按 int64 累積並檢查 int32 範圍。這些乘加與掃描發生在 Invoke 內，一併計入。[實作](../../Platform/sw/app/gemm_driver.cc#L220)

五筆 BMM2 的 40,000 列縮成 1,710 列，投影 FC 的 5,000 列縮成 1,219 列。這是把不同 head 分開計數後的合計。公開第 0 筆首層的 8 個 head 各只需算一列，下一層卻合計需要 119 列，所以必須依輸入線上判斷。[逐層原版 trace](evidence/fast/repetition.csv) · [獨立比較工具](repetition.py)

## 對接硬體時應該先測什麼

先交叉測 **group64 和 reduce64**。兩者的 FFN2 分組、命令介面及 64×64 tile 都相同，後者加上本輪的兩個 driver 捷徑。fast64 對應 reduce64 的同一組工作，額外啟用主機內圈。未更動 NPU.v。

| 公開五筆合計 | 有效 MAC，含額外 CPU 乘加 | 對原始 GEMM 減少 | mock 對外 MB | 已列帳資料 MB，含比對上界 |
|---|---:|---:|---:|---:|
| 原版稠密 GEMM | 16,369,955,840 | 0% | 未量 | 未量 |
| group32 | 12,371,385,856 | 24.43% | 185.01 | 279.38 |
| group64 | 12,630,746,624 | 22.84% | 176.44 | 240.40 |
| fast16 | 10,624,744,320 | 35.10% | 194.98 | 381.54 |
| fast32 | 10,836,810,112 | 33.80% | 168.89 | 303.92 |
| fast64 | 11,096,170,880 | 32.22% | 160.31 | 264.93 |
| fast125 | 11,525,428,096 | 29.59% | 181.03 | 270.41 |

[原模型尺寸](evidence/workload.txt#L361) · [主設定記帳](evidence/fast/account.csv) · [逐筆記帳](evidence/fast/by-sample.csv) · [核對程式](fast_account.py)

**取捨條件**　相較 group64，fast64 的 mock 對外資料量減 9.14%，有效 MAC 減 12.15%。扣除動態 bias 多做的 2,012,672 次乘加，淨省 1,534,575,744 次。把 CPU 取樣、比較、重排與還原都列進來，邏輯資料上界反而增加 10.21%。只有省下的乘加和裝置等待時間超過額外 CPU 工作才值得在板上開。建議先量每個 head 的重複率、CPU 去重與複製時間，並在低重複率的層比較關閉去重的成本。

`probe_bytes` 以每次 memcmp 都查看完整兩列估算上界，實際可提早結束。資料總量不含表格索引、cache line 與 AXI 開銷，不能用來預測實機頻寬。全 25 筆 fast64 的有效 MAC 減少 32.67%，未假設 hidden test 也有相同重複率。自訂 planner 接管時保留原本的少算表語意，停用這兩個捷徑。

## 驗收與重跑

- [15 種正常設定與 4 種故障](evidence/fast/mock-pc/summary.csv)。正常設定各 25 筆，每筆 358 個算子的輸出與原版逐 byte 相同。原版與之前保存的 [SHA-256 清單](evidence/mock-pc/reference.csv) 完全一致。錯誤注入保留非零退出紀錄。
- [四組 ASan + UBSan](evidence/fast/mock-san/summary.csv) 各 5/5。原生、純 C++、sanitizer 三組另跑 [528 組邊界與量化測試](evidence/fast/mock-unit/host.log)。[檢查用原始時間檔](evidence/fast/mock-pc/profiles.tar.gz)及 [sanitizer 時間檔](evidence/fast/mock-san/profiles.tar.gz)可解壓查閱，平行檢查不作為速度比較。
- [可攜版 reduce64 的離線紀錄](evidence/fast/scalar/build.log)確認原版和候選各 5/5，兩者各 1,790 筆 FNV、tensor ID、型別與長度均與 PC 參考值一致。[編譯設定](evidence/fast/scalar/manifest.json)為 1f45218、無未提交 overlay、強制 scalar，與 [fast64](evidence/fast/mock-pc/fast64.log) 的五筆計數除 panel 開關外完全相符。RISC-V 交叉編譯和上板未做。
- 新增 `GEMM_UNIQUE`、`GEMM_CONSTANT`、`GEMM_PANEL` 三個獨立且[預設關閉的開關](../../Platform/sw/app/gemm_switches.h)。在 repo 根目錄執行下列兩行，第一行包含驗證和單工計時，第二行用 host 模擬診斷韌體的可攜版。無需實驗室連線。

```sh
bash tools/gemm/run_fast.sh
python3 tools/gemm/board_smoke.py --config reduce64 --scalar --pc Platform/build/gemm-fast/mock-pc/reference.csv --out Platform/build/host-reduce64
```
