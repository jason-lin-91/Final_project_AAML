# BERT-Medium 加速器

**V6 預設版 2c9b8de 實板 5/5，五筆 Invoke 累計 622,700,666 cycles ÷ 65 MHz = 9.580 秒。** [四輪原始紀錄與限制](tools/attention/evidence/v6/README.md)。同硬體兩項關閉為 11.470 秒，合開少 16.47%。未測隱藏資料。

[V6](tools/attention/v6/README.md) 預設在寫回上一塊矩陣時開始算下一塊，並在硬體上統計正規化的逐列資料。[課程評測](https://nycu-caslab.github.io/AAML2026/project/final_project.html#submission) 使用標準 make 目標。應用程式與 TFLM 物件各自取得預設設定。完整寫回重疊單開尚未獨立測量。

**前一版 410101d 已上板。公開五筆 5/5，750,231,923 cycles ÷ 65 MHz = 11.542 秒。** 這是一輪正式 Invoke 計時，未測隱藏資料。[逐筆數據、SHA 對照與原始板測記錄](tools/attention/evidence/final-default/README.md)。本輪重新合成的 out.bit SHA-256 為 `2a3da125891eda0dffef08465bb9eb3ff5df7daa9d6eacf3ca20bfdf47aff5b5`。

本分支以組員的 `feat/non-gemm-acceleration`（`d362173`）為基底，保留其八個通用 kernel 檔案，接上 `6fa56dc` 的矩陣運算、Attention、14 段正規化和 256 KiB NPU。正式 runner 保持課程原版，沒有逐算子計時探針。組員的 [Non-GEMM 開發紀錄](docs/non_gemm_history.md) 和[上一版個人實驗](tools/attention/v4/README.md)各有獨立的測量條件，[整合版及係數重用的板測與限制](tools/attention/v5/README.md)分別列出各次實測。

## 執行

在乾淨副本載入課程工具鏈並確認板子空閒，從專案根目錄執行

```sh
cd Platform
make prog && make run
```

`make prog` 燒錄硬體，`make run` 編譯並載入軟體。看到 `main>` 輸入一次 `t` 跑五筆。V5 與 V6 的加速均已預設啟用，不必加參數。設定在 [project.mk](Platform/sw/project.mk)，使用原始 BERT-Medium INT8、8,000,000 bytes arena 與 65 MHz。評測口徑是五筆 Invoke 累計 cycles 除以 65,000,000。

## 啟動與錯誤處理

- 記憶體配置有一項調整。[連結腳本](Platform/sw/runtime/linker.ld)把小型靜態變數（含 libc 的 .sbss）併入原有的啟動清零範圍。保留原 DDR、heap、stack 容量、模型與評分流程。
- 註冊時用模型長度和 CRC 檢查專用路徑。模型不匹配會顯示警告，沿用一般 kernel（其中可含 NPU）。這項防護不能修復已損壞的模型。
- 上板時另列 model_check_cycles，以及 extra_prepare_cycles。後者只累計已掛接算子執行額外準備邏輯的週期，不含原算子 Prepare 或完整 AllocateTensors。410101d 分別為 11.520 秒與 5.352 秒，均在 Invoke 前完成。
- 一般全連接與批次矩陣乘法在每個分塊 WAIT 後讀 STATUS。閒置且回報錯誤時，CPU 從輸入重算受影響的矩陣。若仍為 BUSY，停止執行以免並行寫入。阻塞中的 WAIT 指令本身仍無軟體逾時。專用 Attention 路徑保持原有報錯方式。
- project.mk 將編譯器記入的 Platform 絕對路徑縮成相對路徑，避免不同工作目錄改變 TFLM 的診斷字串。工具鏈與物件連結順序仍可能影響二進位內容。

## 計算與初始化

預設 `ATTENTION_EMBED=1` 將輸入相加到正規化的 11 個算子（op 6–16）也改為逐列融合，共 15 段。兩個輸入都讀取各自的 125 列，Prepare 依這一段自己的量化參數建立表。第一個 ADD 執行整段計算，最後一個 ADD 才寫回輸出。若模型或參數不符合條件，則保留原有 kernel。要單獨看這項差異，在另一份乾淨副本改用 `make prog && make run ATTENTION_EMBED=0`，其餘設定一致。

八層中有六層可以共用每個位置的注意力結果，另兩層使用計數查表。分類尾端只計算需要的首列。保留全部位置對 Attention 的貢獻。投影後的殘差和正規化合併逐列計算，使用四路 INT8 指令，保留每一步捨入。

註冊時先檢查模型，Prepare 用量化參數驗證固定分數，透過 Softmax 與合成整數建立查表，依 gamma 分組建立縮放表。每筆推論在 Invoke 檢查遮罩及計算當筆平均與變異數。模型、權重、測資和評分程式保持原樣。

正規化使用同一列內的量化平均與反標準差作鍵，一段內有相同鍵的列共用縮放與偏移。逐欄的輸入乘法與最終加法逐次執行，每段只用本次有效的鍵。只在四路指令路徑使用，額外靜態空間 189 KiB。

## 整合驗證

在 Mac 上，[關閉與開啟輸入融合](tools/attention/evidence/combined/summary.json)各通過兩輪 5/5，另以 25 筆逐節點比對。兩版保留相同的八份組員修改。額外的[呼叫紀錄](tools/attention/evidence/combined/visits.json)顯示每次推論進入組員加速分支的次數從 23 降到 15。少掉的 8 次都在 op 6–16，改由整段融合完成。這個次數不能換算為秒數。各版收益有重疊，需在同一硬體實測兩個設定才可歸因。

從專案根目錄執行下列離線測試，使用一組新的輸出目錄。[記錄與範圍](tools/attention/evidence/combined/README.md)另列各項比對覆蓋率。

```sh
python3 -B tools/attention/v5/gemm_status.py
python3 -B tools/attention/combined.py --out Platform/build/combined-test
python3 -B tools/attention/peer_usage.py --out Platform/build/peer-test
python3 -B tools/attention/v4/pairs.py --embed --all
python3 -B tools/attention/v4/packed/run.py --vectors Platform/build/attention/v4-embed-all/vectors.txt
```

## V5 候選與分工

GEMM 計算矩陣乘積，LayerNorm 處理每列的平均、變異與縮放。組員的八份一般算子修改都保留。本分支另研究如何少送矩陣乘法、加速結果交給下一層時的正規化、讓上一次的寫回與下一次乘法並行。

[同硬體六輪驗證與簡報說法](tools/attention/v5/SW_PAIR.md)。`ATTENTION_PACK_SUM=1` 分組加總正規化的殘差，`ATTENTION_QK=1` 省去能事先證明結果的注意力分數列。兩項合開在 1e85551 實測五筆 **11.592 秒、5/5**，兩項關閉為 12.895 秒。現在的預設已對齊合開設定。[乾淨副本檢查](tools/attention/v5/check_defaults.py)核對預設與顯式開關。上述秒數屬於修正前的四組對照。[獨立硬體修改](tools/attention/v5/overlap.patch) 未套入 V5。V6 使用另加控制位元的版本。[方法與重跑](tools/attention/v5/README.md)。
