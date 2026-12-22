# V6 同硬體比較

[實板結果](../evidence/v6/README.md) 預設 5/5，9.580 秒。第二輪的 overlap 僅局部生效。下表為修正後重跑設定。

基底 1b7df21 的軟體功能維持開啟。課程 runner、模型、checker、板端 Makefile、AXI 介面與 NPU.v 均未改。兩個改動都在 Invoke 內起作用。舊版 410101d 的 11.542 秒只作跨版本參考。

## 前一塊寫回時先算下一塊

[引擎](../../../Platform/hw/srcs/npu_gemm_v1.v)把寫入狀態和矩陣計算分開。[驅動](../../../Platform/sw/app/npu_isa.h)送 SET_CTRL[4]，START 時鎖存。位元 3 保留。矩陣陣列仍是 8×8，輸入緩衝仍為 256 KiB。前一塊送出量化結果後，下一塊可以直接算，等寫入回覆後才能取代輸出暫存。最後一塊仍須收到寫回確認才完成。這個改動影響所有使用該模式的 GEMM，無法把整體差值全歸給 FFN。[RTL 測試](gemm_rtl/README.md)。

## 正規化統計

原先 CPU 要把殘差相加，接著以平均值選表，再對 512 個元素逐個查平方差並累加。現在[硬體](../../../Platform/hw/srcs/npu_norm4.v)在殘差完成量化時一邊暫存一列、一邊加總。[CPU](../../../Platform/sw/project/attention_norm.cc)照原來的規則計算平均、選表及換算變異數。表內容仍由模型量化參數建立，沒有用測資選層。不可直接用原始平方和減去平均值平方取代量化步驟。

| funct3=5 的 funct7 | 作用 |
|---|---|
| 4 | 回傳 0x53513601。若不支援、輸入未對齊或無法走封裝路徑，沿用舊邏輯 |
| 5、6 | rs1 低 4 bits 選槽並歸零位置，之後寫 32 次，每次 rs1 低四個 bytes 在前，rs2 四個 bytes 在後，皆小端序 |
| 7、12 | 重設列位置與總和。接著 128 次執行原 op 8 並保存量化後四個 signed bytes |
| 13 | 回傳 512 個 signed bytes 的和 |
| 14 | 以 rs1 選槽。依 int8 值加 128 查表後累加，回傳帶符號 32 位元結果 |

兩個累加器採 17 位元，涵蓋 −65,536 至 65,024。額外資料為 512 bytes 列暫存和 16 × 256 bytes 表。每段重新建立軟體標籤，槽位衝突要重載全表。Mac 模擬五筆處理 9,375 列，載表 1,005 次。這是軟體命令追蹤，板上正式 runner 沒有插入額外計數。

## 重跑

在根目錄使用全新輸出路徑，先重建共用物件，再跑各設定。legacy 模擬舊正規化單元。replay.py 先跑 2,745 道測試指令，再將模型第一段正規化的 57,568 道指令逐筆送入 NPU.v，核對回傳值與完成時序。測試指令不會上板。

```sh
python3 -B tools/attention/combined.py --out Platform/build/v6-combined
for mode in control overlap stats both legacy; do
    python3 -B tools/attention/v6/check.py --out Platform/build/v6-host --mode "$mode" || exit 1
done
python3 -B tools/attention/v5/check_defaults.py
python3 -B tools/attention/v5/gemm_status.py
python3 -B tools/attention/v6/norm_rtl/replay.py
python3 -B tools/attention/v6/gemm_rtl/check.py --full -j 4
python3 -B tools/attention/v6/gemm_rtl/controls.py
```

上板從乾淨副本的 Platform 目錄跑 `make prog`、`make run`，看到 `main>` 輸入一次 `t`。同硬體比較時，每輪都重編整套軟體，重用同一 out.bit 並確認 SHA-256。兩個參數只用在前面三輪的 make run。

| 組別 | ATTENTION_OVERLAP | ATTENTION_NORM_STATS |
|---|---:|---:|
| control | 0 | 0 |
| overlap | 1 | 0 |
| stats | 0 | 1 |
| both | 預設 1 | 預設 1 |

只計五次 Invoke 總 cycles ÷ 65,000,000。低於 650,000,000 cycles 才達到 10 秒內。初始化、燒錄、傳輸時間另計。每組各一輪，無法估計跨輪波動，也無法保證隱藏輸入。

## 建置範圍

[評分流程](https://nycu-caslab.github.io/AAML2026/project/final_project.html#submission)使用 `make prog && make run`。[官方 sw/Makefile](../../../Platform/sw/Makefile) 先載入 [project.mk](../../../Platform/sw/project.mk)，應用程式走 APP_CXXFLAGS，TFLM 內部的 .cc 使用 CXXFLAGS。14362fb 的重疊選項只對前者有效，原 overlap 的數字不能當成整體矩陣的收益。修正版在 project.mk 對目標物件補上 CXXFLAGS。關閉時維持原編譯命令，藉由 check_defaults.py 核對全部 173 條。開啟時另驗證兩個 kernel 與最終機器碼。不變更課程 Makefile 或 runner。
