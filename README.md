# Final Project: BERT-Medium Accelerator

## 上板與評測

從乾淨的 repo 根目錄開始，先確認 Arty A7 沒有其他人在用，並載入 Vivado 和 RISC-V 工具鏈。依[課程評測流程](https://nycu-caslab.github.io/AAML2026/project/final_project.html#submission)執行

```sh
cd Platform
make prog && make run
```

看到 `main>` 後輸入 `t`。公開測試會依序核對五筆，每筆兩個輸出。五筆推論總秒數以最後的累計 cycles 除以 65,000,000 計算，不含 Prepare。

Git 已追蹤 [Platform/sw/project.mk](Platform/sw/project.mk)。預設載入原版 BERT、8,000,000 bytes 的 tensor arena、擴至 256 KiB 的 NPU 與正規化專用指令。無須複製範例或附加編譯參數。若從舊分支切換，請先備份舊的本機 `project.mk`，並用乾淨副本避免沿用舊的編譯結果。自訂實驗可另用 `project.local.mk` 和 `PROJECT_CONFIG=project.local.mk`。

## GEMM 與 Attention

**2026-12-18 預設版實板 5/5 通過，五筆合計 21.147 秒。** `729ca0c` 在 65 MHz 跑完五筆共 1,374,574,018 cycles。相對[前版](tools/attention/profile/README.md) `baf9cfa` 的 42.460 秒，速度為 2.01 倍。見[對照、原始 log 與限制](tools/attention/v4/README.md)。整合時請同步帶入硬體與軟體，並重新確認佈線後時序。

預設 `ATTENTION_FIXED`、`ATTENTION_LUT`、`ATTENTION_TAIL`、`ATTENTION_LAYOUT`、`ATTENTION_NORM`、`ATTENTION_TABLE`、`ATTENTION_CFU` 和 `USE_NPU` 全為 1，`USE_SOFTWARE_CFU=0`，應用與 TFLM 均保留 `-ffp-contract=off`。

本分支在 [NPU v1](docs/npu_v1_design.md) 上增加正規化指令並擴大 A 暫存，沿用課程的 bert_medium_int8.tflite。六層共用一列注意力結果，另兩層以整數計數查表，最後只把分類會用的第一列送往尾端運算。保留所有 125 個位置對注意力的貢獻。模型、權重、評分程式與執行順序都沒有修改。

新增兩項實驗。第一項直接把動態權重排成硬體需要的格式，逐 byte 確認整組完全重複時只計算一次。第二項逐列合併投影後的殘差加法與正規化，保留 int8 捨入順序。

註冊算子時會核對模型大小與 CRC32。Prepare 會用原有量化參數檢查固定分數、取得乘法參數，用原版 Softmax 建立計數表，並用原始算子建立正規化所需的整數查表。此階段只處理模型常數與合成資料，沒有讀取測資。每筆遮罩在 Invoke 內檢查。

正規化在 Prepare 依原模型每欄的 int8 縮放係數分組，枚舉每種反標準差輸入和係數的乘積。純軟體對照版另對每段預先列舉四個二元運算的所有輸入配對。預設硬體版保留縮放查表，於 Invoke 每段開始時將加減所需的整數係數表送入 NPU。逐列依實際平均及變異數求出係數與中心項，四個元素一起送出，仍各自捨入與截斷。動態排列路徑每次等 NPU 完成後立刻查錯，異常時回傳推論失敗。

參閱[前一版的係數分組](tools/attention/V3.md)、[早期實測](tools/attention/EXPERIMENTS.md)和[前三項的推導](tools/attention/README.md)。精簡模型只在獨立 Mac 程式的記憶體中測試。正式流程仍載入原模型。
