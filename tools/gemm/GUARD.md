# 第四輪 GEMM 修正與複核

**9c7c491 的 Mac NEON 單工五筆 FC+BMM 算子時間為 11.16×，同批全部算子時間加總為 3.34×。均未量 Invoke。** [同批中位數](evidence/guard/planner/summary.csv) 第五輪接組員 NPU 從 minimal 開始，第二步才測 handoff。 [wide](FFN1.md) 用到 ARM 主機向量指令與 mock 的進階功能。[handoff](TEAM_HANDOFF.md) 用 L2，B 為 N×K、完整 K、int32 內積、CPU 後處理，沒有片上預載命令。本輪只測軟體，實際 RTL、板上 GEMM 和 Invoke 倍率都待量。

## 這次確認了哪些事

| 問題 | 修正與證據 |
|---|---|
| 同組的少算表接上後，即使要求全算也會多做乘加 | [driver](../../Platform/sw/app/gemm_driver.cc) 在原始列號上，每筆 50 個 FC 和 128 個 BMM head 各決策一次。回傳 false 或全算保留原排程。有效的部分計畫只影響指定矩陣與相依的 FFN 串接。[混合 head、FFN 前後層、錯誤表測試](evidence/guard/mock-unit/driver.log) |
| 先前建議的 reduce64 需要 L3 和直接讀 K×N 的 B | 新增 [handoff](board_suite.py)，停用 BMM_DIRECT、片上槽位與 L3。[暫存樹來源及開關](evidence/guard/scalar/manifest.json)和 [host 純 C++ 比對](evidence/guard/scalar/recheck.log)確認雙方 5/5，分別比對 PC 的 1,790 筆雜湊與 metadata，差異為零。兩邊建置各有 10 個原有 TFLM printf 格式警告，見[編譯紀錄](evidence/guard/scalar/build.log)。 |
| 驗證可能誤收未派工或 PC 對照不符的輸出 | [比對器](board_suite.py) 先核對來源、設定、每筆計數、課程 checker 和 PC，再印 PASS。用先前審查的程式重放，移除派工、歸零 FC/BMM、改動單一 PC 雜湊都回傳 1。[原始輸出](evidence/guard/mock-unit/replay-compare.log.gz) · [8 組回歸測試](evidence/guard/mock-unit/board.log) |
| 計時可能拿到其他建置的檔案或退回純 C++ | [建置時](pc_suite.py)記錄 binary SHA-256。[計時前](host_bench.py)核對私有副本，每次執行都查派工。wide 每筆須有 896 次 lane_jobs。用錯檔、缺少 SHA 或發生 fallback 就不發布該次結果。[計時負測](evidence/guard/mock-unit/bench.log) · [獨立計數與分組界限測試](evidence/guard/mock-unit/account.log) |
| L1/L2 int32 後處理溢位，tap 可蓋掉未交回的輸出 | [共用量化與同步檢查](../../Platform/sw/app/gemm_mock.cc)。重放舊反例，bias 或左移溢位時三層均明確拒絕，正極值加輸出零點後均夾到 127。未 acquire 的輸出拒絕 tap，原值 24 保留。mock 會保留錯誤到 reset。[原始反例結果](evidence/guard/mock-unit/replay-edges.log) · [含部分重疊與負極值的單元測試](evidence/guard/mock-unit/host.log) |

## 全算 planner 的代價

五筆公開輸入合計，含 CPU 補償的乘加數為 macs + cpu_macs。命令計入載入和運算。兩欄分別是不註冊 callback，以及註冊[逐一記錄查詢並回傳 false 的 callback](suite_main.cc)。兩種設定都開啟 PLAN，所以 plan_calls 都是 5 × 178。[修正前 dd8620a 外部測試的摘要](evidence/guard/dd8620a-adapter.log) · [修正後總表](evidence/guard/account.csv) · [各樣本](evidence/guard/by-sample.csv)

| 設定 | 無 callback 的乘加數 | 全算 callback 的乘加數 | 無 callback 的命令數 | 全算 callback 的命令數 |
|---|---:|---:|---:|---:|
| 舊版 wide | 11,096,170,880 | 13,060,003,840 | 10,331 | 11,167 |
| wide | 11,096,170,880 | 11,096,170,880 | 10,331 | 10,331 |
| handoff | 11,096,170,880 | 11,096,170,880 | 7,176 | 7,176 |
| mix | 9,631,746,432 | 9,631,746,432 | 10,331 | 10,331 |
| chain | 14,835,380,096 | 14,835,380,096 | 18,861 | 18,861 |

wide 原先多出的 1,963,832,960 次乘加約為 17.70%。[逐筆核對](ffn1_account.py)確認四組新設定在 25 筆主測各自與全算版本計數一致。handoff 五筆寫回 104,864,552 bytes，wide 寫回 26,216,138 bytes。前者傳回 int32，且需 CPU 後處理，不能根據命令數較低就認定更快。

第四輪的部分表只用合成矩陣驗證。第五輪新增[完整模型和不複製測試](INTEGRATION.md)。第四輪合約中，略過的列須已有可證明等價的資料，保存區不得和目的地重疊。[FFN2 可能提早於 FFN1 查詢](../../Platform/sw/app/gemm_driver.h)，保存區須有效到 FFN2 消費完畢。真表若要加速，省下的運算與搬移時間需超過查表、產生與複製保留列及失去重用的時間。需在同一後端量無表、全算表、部分表三組，從準備輸入到取得完整結果。

## 五筆 GEMM 的時間

[arm64 Mac、Apple Clang 17 與 SHA-256](evidence/guard/planner/setup.json)。每個版本暖身一次，再跑 12 輪。每次另開程序，每輪四個位置與輪內相鄰次序跨輪平衡，跨輪邊界沒有平衡。每次加總 250 個 FC、80 個 BMM 的算子時間，算子之間另做驗證。倍率採中位數相除。[逐輪](evidence/guard/planner/rounds.csv) · [摘要](evidence/guard/planner/summary.csv) · [原始 log](evidence/guard/planner/raw.txt.gz) · [獨立複算](evidence/guard/planner/recheck.log)

| 設定 | 五筆中位數 ms | 對 pure |
|---|---:|---:|
| pure | 1,054.97 | 1.00× |
| fast64 | 115.02 | 9.17× |
| wide | 94.54 | 11.16×（Mac NEON FC+BMM，全部算子加總 3.34×，未量 Invoke） |
| wide_planner | 93.98 | 11.23× |

wide 比同輪 fast64 快 1.22×，12 輪全勝。wide_planner 和 wide 逐輪配對的速度比中位數 1.003×，範圍 0.970–1.039×，勝 7/12。單憑這些數據無法分離 callback 成本與主機波動。第三輪的 [11.74×](FFN1.md)來自另一批執行，跨批差距不能歸因於此次修改。以上均未量完整 Invoke。

## 驗證與重跑

- [原版 5ace82f](evidence/guard/mock-pc/reference.log) 課程 checker 5/5。[主測 20 組](evidence/guard/mock-pc/summary.csv)每組比對 5 公開加 20 合成，每筆 358 個 op 逐 byte 相等。另 4 個故意錯誤在 op 17 如預期失敗。原版和公開 float 常數的額外逐 byte 差異仍見[原始診斷](REPORT.md)，這次未改課程 checker 或容差。
- [另 9 組](evidence/guard/stress/summary.csv)在獨立建置目錄比對同五筆及 20 筆額外合成資料。[僅變更測試副本內的合成輸入](evidence/guard/stress/harness.diff)，包含重複與交替 token、左側 padding、斷續 mask。測試程式用兩個 input tensor 的 SHA-256 配對去重。這些測資無法代表未知隱藏題。
- [ASan/UBSan 10 組](evidence/guard/mock-san/summary.csv)各跑五筆公開資料，另有 [driver 單元](driver_test.cc)、[mock 單元](mock_test.cc)及[工作量與分組計算交叉比對](evidence/guard/account.log)。主測、sanitizer 和額外合成資料的原始逐 op 時間各保存在所在目錄的 profiles.tar.gz。
- 第四輪以分段命令完成，重跑入口如下。第一行可直接核對本次封存的 52 次紀錄。第二行會編譯、重建 trace 並重測，請指定新的資料夾，計時需要支援 dot product 的 AArch64 主機。不要同時啟動另一個使用相同 build cache 的套件。前次審查的原始探針只用作補充重放，對應情形已納入 repo 內的單元測試。

```sh
python3 tools/gemm/recheck_planner.py tools/gemm/evidence/guard
bash tools/gemm/run_ffn1.sh Platform/build/gemm-guard --guard
```
