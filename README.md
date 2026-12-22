# BERT-Medium 加速器

本分支以組員的 `feat/non-gemm-acceleration`（`d362173`）為基底，保留其八個通用 kernel 檔案，接上 `6fa56dc` 的矩陣運算、Attention、14 段正規化和 256 KiB NPU。正式 runner 恢復課程原版，未啟用診斷輸出。組員的 [Non-GEMM 開發紀錄](docs/non_gemm_history.md) 和[上一版個人實驗](tools/attention/v4/README.md)各有獨立的測量條件，整合版成績待量。

## 執行

在乾淨副本載入課程工具鏈並確認板子空閒，從專案根目錄執行

```sh
cd Platform
make prog && make run
```

看到 `main>` 輸入一次 `t`。預設設定在 [project.mk](Platform/sw/project.mk)，使用原始 BERT-Medium INT8、8,000,000 bytes arena 與 65 MHz。評測口徑是五筆 Invoke 累計 cycles 除以 65,000,000。

## 計算與初始化

八層中有六層可以共用每個位置的注意力結果，另兩層使用計數查表。分類尾端只計算需要的首列。保留全部位置對 Attention 的貢獻。投影後的殘差和正規化合併逐列計算，使用四路 INT8 指令，保留每一步捨入。

註冊時先檢查模型，Prepare 用量化參數驗證固定分數，透過 Softmax 與合成整數建立查表，依 gamma 分組建立縮放表。每筆推論在 Invoke 檢查遮罩及計算當筆平均與變異數。模型、權重、測資和評分程式保持原樣。
