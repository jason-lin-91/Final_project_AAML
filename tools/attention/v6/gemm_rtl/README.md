# GEMM 寫回重疊的 RTL 回歸測試

`SET_CTRL[4]` 在每次 START 交給背景引擎時鎖存，重設預設關閉。bit 3 仍保留。開啟後，寫上一個 8 列區塊的同時可以算下一塊。若寫回還未收到最後一筆 AXI 回覆，下一塊的結果留在運算陣列裡，不能覆蓋舊輸出、載入下一組權重或提前回報完成。傳輸量和乘加次數維持不變。

在 repo 根目錄，使用 Python 3、支援 C++17 的 `c++` 和 Icarus Verilog 的 `iverilog`、`vvp`。

```sh
python3 -B tools/attention/v6/gemm_rtl/check.py --full -j 4
python3 -B tools/attention/v6/gemm_rtl/controls.py
```

- [check.py](check.py) 對每個形狀編譯一次，再用命令切換兩個模式。16 組既有案例比對 [V5 封存](../../evidence/v5/experiments.tar.gz) 的輸入與預期輸出雜湊、完整計數與時序。新增 5 組包含寫回回應額外延遲 32 或 96 拍、背壓、異常與單塊邊界。拿掉 `--full` 可略過兩個最大形狀。原始輸出見 [results.log](results.log)。
- [controls.py](controls.py) 檢查保留位元、忙碌時換設定、重設值和 6 個刻意引入的缺陷。沿用 [V4 測試台](../../v4/cap/cap_tb.sv) 的獨立參考值，驗證 64、128、256 KiB 分塊，連續命令交替啟用與停用重疊。原始輸出見 [controls.log](controls.log)。

這裡的 cycles 只涵蓋模擬記憶體條件下 GEMM 引擎忙碌的時間。板上五筆成績須以正式韌體的五次 Invoke 累計 cycles 除以實際 CPU 頻率。
