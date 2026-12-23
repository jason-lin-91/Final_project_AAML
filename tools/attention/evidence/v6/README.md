# V6 實板紀錄 · 2026-12-22

**預設 2c9b8de 於 labpc2 跑公開五筆，全部通過。五次 Invoke 共 622,700,666 cycles ÷ 65,000,000 Hz = 9.580010246 秒。** 比 10 秒少 27,299,334 cycles。未測隱藏資料。下表取自[逐筆原始計數](cases.csv)，[校驗摘要](summary.txt)含雜湊與時序。

| 同一 out.bit，各一次 t | 軟體 commit | 五筆 cycles | 秒 | 相對第一列省時 | 公開 |
|---|---|---:|---:|---:|---|
| 兩項關閉 | 14362fb | 745,519,560 | 11.469532 | — | 5/5 |
| 只在專用 Attention 矩陣啟用重疊 | 14362fb | 744,470,437 | 11.453391 | 0.14% | 5/5 |
| 只開逐列統計 | 14362fb | 693,318,237 | 10.666434 | 7.00% | 5/5 |
| 逐列統計和完整寫回重疊 | 2c9b8de | 622,700,666 | 9.580010 | 16.47% | 5/5 |

對照到逐列統計省 0.803097 秒。逐列統計保持開啟後，再加完整矩陣重疊省 1.086424 秒，占逐列統計版的 10.19%。合計省 1.889521 秒。第二輪的編譯範圍有誤，僅能當局部實驗。四輪沒有完整重疊單開的結果，不能推算兩項交互作用。這些是單次實測差值，無重複輪次估計變異。[前一版 410101d](../final-default/README.md) 11.542030 秒至本版少 1.962019 秒，約 17.00%，這是跨映像比較。

## 逐筆驗收

| 公開編號 | 課程判定 | 預設版 cycles |
|---|---|---:|
| 0 | PASS | 123,364,962 |
| 1 | PASS | 120,009,922 |
| 2 | PASS | 124,183,542 |
| 3 | PASS | 125,120,149 |
| 4 | PASS | 130,022,091 |

每輪都收到十個輸出 PASS，四輪印出的數字一致。第 2 筆第 0 個輸出印出 0.017034，golden 為 0.017033，通過原始 checker。板上沒有逐 byte 的輸出證明。預設版另列模型檢查 748,855,377 cycles、額外 Prepare 347,987,366 cycles，皆在 Invoke 外，沒有計入上表。

## 設計、建置與測試界線

- [設計與重跑](../../v6/README.md)。矩陣寫回重疊採 SET_CTRL[4]，保留 bit 3。正規化用 funct3=5 既有單元累加量化後的值及查表結果。CPU 仍負責平均與變異數的換算。兩者共用既有 NPU.v 介面。不要將整段正規化歸入 GEMM。
- 14362fb 初次乾淨合成，V6 四輪都用 out.bit SHA-256 `d56554013ed4da6d46519ddeecda427403cadb3ede7e30b4a96fa24f51066a33`。Vivado 2024.1，65 MHz，WNS +0.486 ns、WHS +0.011 ns，LUT 34,293/63,400、FF 37,629/126,800、BRAM 90.5/135、DSP 91/240。MMIO 的 BD 41-2383 寬度警告也出現在上一版。保留原始紀錄，未動課程連線。
- [課程評分](https://nycu-caslab.github.io/AAML2026/project/final_project.html#submission)會 clone 後執行 `make prog && make run` 與評測腳本。本次跑官方目標和公開選單 `t`，每輪重建 171 個編譯單元，最後一輪沒有傳入功能選項。主機在隔離的 loopback 環境執行 make run，用 GNU Make 的 MAKEFLAGS=-j6 平行編譯。沒有執行助教的隱藏評測腳本。實板從同一實驗目錄沿用相同硬體，修正後沒有重新合成。
- 14362fb 的 APP_DEFINES 只作用於專案程式。第二輪機器碼顯示兩個 Attention 呼叫點會送 23，但全連接與一般批次矩陣仍送 5、7。2c9b8de 只變更了 880 個建置輸入中的 project.mk，為 TFLM 物件補 CXXFLAGS。預設四個呼叫點分別送 23、23、21、23，SET_CTRL 的第 4 位均啟用。比對 `board/*/ctrl.txt` 和 `mac/fixed-defaults.log`，兩組關閉寫回重疊的 173 條建置命令維持相同。
- [課程指定檔案](https://nycu-caslab.github.io/AAML2026/project/final_project.html#files)列 reference/fully_connected.h。本分支沿用組員在 reference/integer_ops/fully_connected.h 的 INT8 實作。實際已確認連結到 FullyConnected 的硬體指令。若助教另採檔名檢查，是否接受此路徑尚未確認。沒有為符合檔名加入無效修改。
- 初次等候編譯逾時，兩次復原在發現 Vivado 更新五份 XCI 後停下。保留 `board/vivado-generated.patch`，核對其餘輸入和硬體映像。合開前先停止舊設定，後續核對同一 Digilent 序號的兩個介面與裝置空閒。以上皆未送測試鍵。四份成功 log 各送一次 t，均已釋放硬體服務與鎖。
- Mac 通過四組、舊正規化回退各兩輪五筆及 25 × 358 節點的存活值比較。合開另測兩種暫存污染、模型識別回退及 sanitizer。168 次合成輸入（159 組不同資料，遮罩長度 0–125）與已封存的 5ace82f CPU 參考結果比較，最終兩個 float 共 8 bytes 全部吻合。Icarus 驗證 21 組矩陣對照、2,745 道正規化測試指令、第一段真實模型的 57,568 道指令。

## 獨立複核

在本目錄將[離線包](evidence.tar.gz)解至空目錄。原始未刪節 PTY 紀錄位於 evidence/board 下的 control-4、overlap-1、stats-1、both-2 各自的 board.log。另含組譯核對、時序、利用率、Mac 測試、兩次程式差異、相關程式碼和檔案清單。以下只在本機解包核對，不連板。

```sh
shasum -a 256 -c files.sha256
out=$(mktemp -d)
tar xzf evidence.tar.gz -C "$out"
python3 -B "$out/evidence/verify.py" > "$out/replay.txt"
cmp "$out/replay.txt" summary.txt
cmp "$out/evidence/cases.csv" cases.csv
python3 -B "$out/evidence/mac/stress/verify_stress.py"
```
