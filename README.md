# Final Project: BERT-Medium Accelerator

## GEMM 與 Attention 實驗分支

本分支沿用 [NPU v1](docs/npu_v1_design.md) 與課程的 bert_medium_int8.tflite。六層共用一列注意力結果，另兩層以整數計數查表，最後只把分類會用的第一列送往尾端運算。保留所有 125 個位置對注意力的貢獻。模型、權重、評分程式、執行順序和 RTL 都沒有修改。

三個功能預設關閉。啟用後，註冊算子時會核對模型大小與 CRC32。Prepare 會用原有量化參數檢查固定分數、取得乘法參數，並用原版 Softmax 建立所有計數組合的表。此階段只處理模型常數與合成列，沒有讀取測資。每筆遮罩在 Invoke 內檢查。所有設定、額外記憶體與 Mac 驗證紀錄見 [測試與設計說明](tools/attention/README.md)。本分支的 FPGA 成績待量。
