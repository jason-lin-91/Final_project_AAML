# Final Project: BERT-Medium Accelerator

## 上板與評測

從乾淨的 repo 根目錄開始，先確認 Arty A7 沒有其他人在用，並載入 Vivado 和 RISC-V 工具鏈。依[課程評測流程](https://nycu-caslab.github.io/AAML2026/project/final_project.html#submission)執行

```sh
cd Platform
make prog && make run
```

看到 `main>` 後輸入 `t`。公開測試會依序核對五筆，每筆兩個輸出。五筆推論總秒數以最後的累計 cycles 除以 65,000,000 計算，不含 Prepare。

Git 已追蹤 [Platform/sw/project.mk](Platform/sw/project.mk)。預設載入原版 BERT、8,000,000 bytes 的 tensor arena、NPU v1 和五項優化。無須複製範例或附加編譯參數。若從舊分支切換，請先備份舊的本機 `project.mk`，並用乾淨副本避免沿用舊的編譯結果。自訂實驗可另用 `project.local.mk` 和 `PROJECT_CONFIG=project.local.mk`。

## GEMM 與 Attention

**2026-12-18 板測 5/5 通過。** `a96905b` 在組員的 NPU v1 上，五筆公開測資合計 2,761,801,488 cycles ÷ 65 MHz = **42.489 秒**，平均每筆 8.498 秒。[組員 v1](docs/npu_v1_design.md) 的五筆是 274.139 秒，整套軟體改動讓推論快了 **6.45 倍**。這是一次五筆的結果。見[逐筆成績與原始紀錄](tools/attention/V3.md)。

預設設定沿用這次實測的參數。`ATTENTION_FIXED`、`ATTENTION_LUT`、`ATTENTION_TAIL`、`ATTENTION_LAYOUT`、`ATTENTION_NORM` 和 `USE_NPU` 全為 1，`USE_SOFTWARE_CFU=0`，應用與 TFLM 均保留 `-ffp-contract=off`。

本分支沿用 [NPU v1](docs/npu_v1_design.md) 與課程的 bert_medium_int8.tflite。六層共用一列注意力結果，另兩層以整數計數查表，最後只把分類會用的第一列送往尾端運算。保留所有 125 個位置對注意力的貢獻。模型、權重、評分程式、執行順序和 RTL 都沒有修改。

新增兩項實驗。第一項直接把動態權重排成硬體需要的格式，逐 byte 確認整組完全重複時只計算一次。第二項逐列合併投影後的殘差加法與正規化，保留 int8 捨入順序。

註冊算子時會核對模型大小與 CRC32。Prepare 會用原有量化參數檢查固定分數、取得乘法參數，用原版 Softmax 建立計數表，並用原始算子建立正規化所需的整數查表。此階段只處理模型常數與合成資料，沒有讀取測資。每筆遮罩在 Invoke 內檢查。

正規化在 Prepare 依原模型每欄的 int8 縮放係數分組。Invoke 仍以當列平均與變異數，為每組計算一次縮放及中心項。資料本身的乘法與偏移仍逐欄處理。新排列路徑每次等 NPU 完成後立刻查錯，異常時回傳推論失敗。

參閱[本次修正與驗證](tools/attention/V3.md)、[前一版的實測](tools/attention/EXPERIMENTS.md)和[前三項的推導](tools/attention/README.md)。精簡模型只在獨立 Mac 程式的記憶體中測試。正式流程仍載入原模型。
