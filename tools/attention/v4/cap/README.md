# A 暫存容量的 RTL 回歸

在 Mac 從 repo 根目錄重跑，使用 Python 3、Icarus Verilog 13.0。兩個命令都應成功。第一個驗證舊版在模擬中會出現預期的位址錯誤。

```bash
set -eo pipefail
d=tools/attention/v4/cap
python3 -B "$d/run.py" --before 2>&1 | diff - "$d/before.log"
python3 -B "$d/run.py" 2>&1 | diff - "$d/result.log"
```

在 [舊版紀錄](before.log)中，256 KiB 的 A bank 位址需要 13 位元。直接以 [12:0] 截取兩個 11 位元計數器，Icarus 會報三處越界且第一個寫入位址含 X。[修正版](../../../../Platform/hw/srcs/npu_gemm_v1.v)用 unsigned 連線將計數器零擴展到 bank 位址寬度。這個負例只驗證 RTL 模擬，沒有用舊錯誤設定上板。

[測試](cap_tb.sv)直接驅動 GEMM 子模組，先確認超量指令遭拒，再按 CAP 拆 M。M=125、K=2048 對應實際回縮矩陣，刻意用 N=13 涵蓋第二個欄位區塊和不滿 8 欄的尾端。AXI 記憶體模型即時接受命令，快取同步立即回覆。檢查各 bank 寫入位址、4 KiB 邊界、寫入遮罩和完成狀態。固定亂數種子，包含偏移與 bias，逐一核對 Python 雙重捨入參考結果與未寫入的保護位元組。

[結果](result.log)中，64、128、256 KiB 分別下 4、2、1 道命令，B 讀取量為 106496、53248、26624 bytes。每組全數 1625 個輸出與 375 個保護位元組通過。這些數字只代表此測試形狀的模擬流量，實板時間需另量。
