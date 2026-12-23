# 預設版公開五筆驗收

2026-12-22 在 labpc2 使用 Arty A7-100T，65 MHz。受測提交 `410101df24c5c2c3baebbb383dc98750cc52f711`，Git 樹 `e893586ef2f23965a7cf6e78bbdcf99fa6b61215`。使用本機 Git 物件包與 labpc2 的既有 Git 基底建立獨立乾淨副本，核對 880 份建置輸入。沒有從遠端 main 拉入後續提交。

依[課程流程](https://nycu-caslab.github.io/AAML2026/project/final_project.html#submission)，在 Platform 執行無參數的 `make prog` 及 `make run`。沿用課程 runner、模型、測資及 checker。外層腳本只在自己的板鎖內執行，將 make run 的 JTAG 服務限在本機網路。進入選單後只送一次 `t`。

## 成績

| 公開測資 | 官方檢查 | Invoke cycles | 秒 |
|---|---|---:|---:|
| 0 | PASS | 148,868,944 | 2.290291 |
| 1 | PASS | 145,512,959 | 2.238661 |
| 2 | PASS | 149,686,763 | 2.302873 |
| 3 | PASS | 150,633,946 | 2.317445 |
| 4 | PASS | 155,529,311 | 2.392759 |
| 合計 | **5/5** | **750,231,923** | **11.542030** |

[原始計數](cases.csv)與[離線驗證](summary.txt)。全部 10 個輸出都通過絕對誤差 0.0001 的檢查。列印至小數第六位後最大差 0.000001，發生在第 2 筆輸出 0。這輪小數完整，沒有 NUL。無法單憑一次新韌體的結果認定先前的 NUL 是 .sbss 所致。未測助教隱藏資料。

[舊版 1e85551](../../v5/SW_PAIR.md)是 753,495,791 cycles，11.592243 秒。這次少 3,263,868 cycles，約 0.0502 秒。兩版各一輪，韌體不同，RTL 相同但這次重新合成，兩份映像的 SHA 也不同。沒有足夠資料把 0.43% 的差異歸因於單一修改。

### 計分以外

註冊時核對模型花 748,779,293 cycles（11.520 秒），各掛接節點額外的 Prepare 邏輯合計 347,904,410 cycles（5.352 秒）。兩段均在五次 Invoke 之前，未計入 11.542 秒。原 kernel 的 Prepare、完整 AllocateTensors 和印字時間不在這兩段內。

本輪完整合成 WNS +0.063 ns，WHS +0.010 ns。整機使用 34,088 / 63,400 LUT，37,533 / 126,800 FF，89 / 135 BRAM，91 / 240 DSP。完整報告在封存的 board/timing.rpt 和 board/utilization.rpt。

## 重現 SHA 差異

| 控制組 | 實際 main.bin SHA-256 開頭 |
|---|---|
| da7d5e2 預設，使用舊板測目錄名 | 38faf398，重現 1e85551 明列兩項開關 |
| 相同來源，改成先前離線目錄名 | 42a7314c，重現離線紀錄 |
| 相同來源，第三個目錄，只將巨集路徑映射回舊板測目錄 | 38faf398，與第一組逐 byte 相同 |
| 410101d 兩個不同目錄，獨立軟體建置與正式 make run | 兩者皆為 a553ecca |

TFLM 的錯誤訊息會用 `__FILE__`。舊兩份軟體各含 29 個編譯目錄字串，檔案大小相差 304 bytes。只加 `-fmacro-prefix-map` 就重現同一份 main.bin。新版改以 `-ffile-prefix-map` 固定 Platform 路徑。這個結論限上述環境與編譯順序，包含除錯資訊的 ELF 仍可不同。封存的 replay/sha.log、三份 paths.txt 與編譯紀錄可查核。

- 正式 main.bin 為 `a553ecca7ce2d6077edbce9cc9ec324014c7914357bbff06a34dbbeaeec6e12d`。
- 本輪 out.bit 為 `2a3da125891eda0dffef08465bb9eb3ff5df7daa9d6eacf3ca20bfdf47aff5b5`。
- 成功的 resume/board.log 為 `8e68a7dd57f53d43b356912c5b852ca707d7b81dc43e5d8c2b31c59c6898b383`。

## 嘗試與限制

1. board/board.log 記錄從無 build 的乾淨版本重新合成、燒錄與完整軟體建置。韌體上傳至 23% 時中斷，見 Labtools 27-3176 及 board/first-jtag.log 的 Xicom 50-38。
2. retry/board.log 記錄再次燒錄後，程式停在 Listening，未收到開機 SYNC。核對程序和板鎖後終止該次上傳。前兩次都沒有送 t、沒有進入 Invoke。
3. resume/board.log 記錄重新執行相同的兩個 make 目標，官方腳本判斷硬體可重用。核對相同 out.bit 與 main.bin 後完成唯一一輪測試。Vivado 在暫存副本改寫的五份 XCI 列於 resume/post-synthesis.txt，沒有帶回 Git。硬體連線中斷的根因未確定。

Mac 的 45 次故障注入確認一般矩陣回退，另兩次確認 BUSY 時會停機。168 次合成輸入（159 組相異）對照先前保存的原版 5ace82f CPU 結果，兩個 float32 共 8 bytes 均相同。這些是主機測試。板測沒有注入故障，專用 Attention 遇到狀態錯誤仍回報推論失敗。阻塞中的 WAIT 沒有軟體逾時。

## 離線核對

從本目錄執行。這些命令只讀取[封存](evidence.tar.gz)的原始結果並離線重算，不連線或上板。

```sh
shasum -a 256 -c files.sha256
tmp=$(mktemp -d)
tar -xzf evidence.tar.gz -C "$tmp"
python3 -B "$tmp/reviewed/verify.py" > "$tmp/result.txt"
diff -u summary.txt "$tmp/result.txt"
cmp cases.csv "$tmp/reviewed/cases.csv"
python3 -B "$tmp/reviewed/stress/verify_stress.py"
python3 -B "$tmp/reviewed/stress/coverage.py"
```
