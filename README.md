# Final Project: BERT-Medium Accelerator

## GEMM 與 Attention 實驗分支

本分支沿用 [NPU v1](docs/npu_v1_design.md) 與課程的 bert_medium_int8.tflite。六層共用一列注意力結果，另兩層以整數計數查表，最後只把分類會用的第一列送往尾端運算。保留所有 125 個位置對注意力的貢獻。模型、權重、評分程式、執行順序和 RTL 都沒有修改。

新增兩項實驗。第一項直接把動態權重排成硬體需要的格式，逐 byte 確認整組完全重複時只計算一次。第二項逐列合併投影後的殘差加法與正規化，保留 int8 捨入順序。

五個功能預設關閉。啟用後，註冊算子時會核對模型大小與 CRC32。Prepare 會用原有量化參數檢查固定分數、取得乘法參數，用原版 Softmax 建立計數表，並用原始算子建立正規化所需的整數查表。此階段只處理模型常數與合成資料，沒有讀取測資。每筆遮罩在 Invoke 內檢查。

參閱[本輪實測與重跑說明](tools/attention/EXPERIMENTS.md)和[前三項的推導](tools/attention/README.md)。精簡模型只在獨立 Mac 程式的記憶體中測試。正式流程仍載入原模型，本分支 FPGA 成績待量。
