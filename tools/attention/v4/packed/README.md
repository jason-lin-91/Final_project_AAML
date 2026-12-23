# NPU 介面與四個 int8 通道的 RTL 測試

Mac 使用 Icarus Verilog 13.0，先在 repo 根目錄完成 [pairs.py](../pairs.py) 的主機向量產生。下列測試使用 [NPU.v](../../../../Platform/hw/srcs/NPU.v) 與真實的兩個子模組。在資料傳輸介面不接受任何要求的情況下，檢查是否發生預期以外的 AXI 或快取同步請求。

```bash
set -eo pipefail
d=tools/attention/v4/packed
python3 -B "$d/run.py" --smoke 2>&1 | diff - "$d/smoke.log"
python3 -B "$d/run.py" 2>&1 | diff - "$d/result.log"
(cd Platform/build/attention/v4 && awk '/^SHA256 /{print $2"  "$3}' ../../../../tools/attention/v4/packed/result.log | shasum -a 256 -c -)
```

- [內建測試](smoke.log)檢查 256 KiB CAP、GEMM ID、STATUS、舊加法、未知指令、四種有號運算、執行中 reset 和重新載入。只提供一拍 NPU_start，隨後讓輸入變成 X。要求每個結果正確，done 只在預期的一拍有效。四個通道的命令從接受到 done 為 11 個時鐘週期，此數字未含 CPU 的取指與派工。
- [重播結果](result.log)涵蓋 39,313 道指令，向量檔 1,179,390 bytes。配置及識別 10,865 道，算術 28,448 道，共核對 113,792 個輸出 byte。由 [pairs.inc](../pairs.inc) 對 14 段各挑 508 組四通道輸入，分別執行四種運算。這是 RTL 抽樣，完整二元組合另在 Mac 軟體模型驗證。
- 開發時 Icarus 在合成測資最後一行結尾遇到空白，額外一次 fscanf 會回傳 0。改為先在 Python 逐行驗證四欄長度與 op 次數，再在 RTL 確認 EOF 且沒有額外欄位。刻意翻轉一個預期位元會被拒絕。此調整沒有更動硬體或向量。

## 完整重播

在初次抽樣通過後，另用相同的 RTL 和參數重播 [全部組合](all.log)。每一段的四種二元運算各涵蓋 65,536 對有號 byte，共 917,504 道四通道運算，3,670,016 個結果一致。每個輸入組合位於其中一個通道，沒有窮舉所有 64 位元封包。軟體端參考值來自已對照原始 TFLM 核心的逐項運算。

```bash
set -eo pipefail
p=tools/attention/v4
python3 -B "$p/pairs.py" --all | diff - tools/attention/evidence/v4/pairs-all.log
python3 -B "$p/packed/run.py" --vectors Platform/build/attention/v4-all/vectors.txt | diff - "$p/packed/all.log"
```
