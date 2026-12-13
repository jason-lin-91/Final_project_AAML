# GEMM 軟體 mock 與 NPU 對接

後續增加 [GEMM_PANEL](FAST.md) 做 AArch64 4×4 SIMD 內積和批次量化，預設關閉。此開關不改命令、資料量或 FPGA 設定。

這份 mock 在 PC 上驗證 driver 拆矩陣、搬資料、累加和量化的結果。先拿[兩組向量](evidence/mock-unit/vectors.json)與組員的 RTL testbench 對同一個數值，再談指令怎麼編碼。**目前沒有量到 NPU cycles 或實機加速倍率。** [介面草案](TEAM_HANDOFF.md)中的硬體限制仍須由組員確認。

## 先對第一格

[原版參考](evidence/interface_examples.json)和[本次 mock 實跑](evidence/mock-unit/vectors.json)皆採用 M=2、N=3、K=5，A 與 B 每列長 5。FC 第一格跑完前 4 項是 31，補上第 5 項得到 51。L1 的 rd 和 L2 的 D 都應該是 51。L3 加上 bias 3，照 [TFLM 的整數量化](../../tflite-micro/tensorflow/lite/kernels/internal/common.h#L253)和輸出零點、上下限得到 12。BMM 的第一格 D 是 23，Y 是 4。這一例兩個輸入的 zero point 都非零。

| 模式 | 軟體送出 | 軟體接回 |
|---|---|---|
| L1 | 一列 A、一個 B 向量，M=N=1 | rd 的 32 bits 當 signed int32 D，CPU 存到 job.y |
| L2 | 一個 tile，完整 K | mock 寫回 M×N 個 int32 D，不含 bias |
| L3 | 同 L2，加上可選的 bias、倍率、shift、輸出零點和上下限 | mock 寫回 M×N 個 int8 Y |
| 載入 A 或 B | 一段連續的外部資料 | 取代指定 scratch 槽位的全部有效資料 |

計算定義見[實作](../../Platform/sw/app/gemm_mock.cc)及[原始參考程式](interface_examples.cc)。D 為各項 `(A - zA) * (B - zB)` 累加，減零點後可能超出 int8。mock 用原始 int8 內積與列和補償，完整 K 才做一次後處理。若 driver 已把固定權重的零點補償折進 bias，送入的 zA 必須同步歸零。L3 在 int32 累加結果加 bias 或乘以左移倍率超界時報錯。

## PC 協定

- [Job 與上限](../../Platform/sw/app/gemm_mock.h)使用 native pointer。A 為 M×K，B 預設 N×K，`transposed_b=true` 時直接從 K×N 讀。sa、sb、sy 是各矩陣的**元素數**列距。若採[硬體草案](TEAM_HANDOFF.md)的 byte stride，L2 的目的列距要乘 4。C++ 結構含指標和對齊填充，不能直接當硬體描述表。
- [software_cfu.cc](../../Platform/sw/app/software_cfu.cc) 只有在 `GEMM_MOCK=1` 才接手 funct3=7。funct7 1、2、3 對應三個模式，rs1 傳 Job 位址，rs2 傳 sizeof(Job)。funct7 4、5 分別載入 A、B，rs1 是來源位址，rs2 為 `(bytes << 1) | slot`。均同步完成，L1 用 `gm::error()` 區分錯誤與數值，其餘命令 rd=0 表示成功。這些編號僅供軟體測試。
- 每筆樣本呼叫 `reset()`。每個工作群先 `begin()`，再用 `publish(ptr, bytes)` 宣告 CPU 寫好的 A、B、bias。單次 `submit` 最多 M=N=64、K=2048，L2/L3 預設在 mock 內沿 K 每 64 項累加，尾端只讀寫有效元素。L1 在主機合併連續段讀取。AArch64 支援時使用 signed dot 指令，另有純 C++ 計算路徑。
- L2/L3 寫外部矩陣後，以 `acquire(job.y, ((m-1)*sy+n)*元素大小)` 交回 CPU，再以 `cpu_readable` 檢查。範圍涵蓋列間空隙。未交回就進下一個 `begin()` 會報錯。每側最多 16 段不相連的同步區間。`begin()` 會清除先前 publish 範圍，保留片內資料和計數。首次錯誤由 `error()` 保存到下一次 `reset()`。
- scratch(0) 可放 64,000 bytes，scratch(1) 可放 32,768 bytes。這是模擬容量，實際片內空間待確認。指標只用來組 Job。讀取前須經 `load`、`load_weights` 或先前命令寫入。要分塊組新 Y 前先 `invalidate(slot)`。mock 逐 byte 記錄有效性。驗證時可用 `tap` 複製出中間值，下一個命令仍讀原槽位。若 tap 目的區與尚待 acquire 的輸出重疊，會拒絕複製並保留原資料。[同步負例](mock_test.cc)

[第四輪](GUARD.md)讓 L1/L2 的 CPU 後處理與 L3 共用量化核心，先用 int64 加 bias、判斷左移後是否仍在 int32 範圍內，超界就報錯。乘上量化倍率後，以較寬的型別加輸出零點，限制到合法範圍才轉回 int8。[邊界測試](evidence/guard/mock-unit/driver.log)

[第三輪](FFN1.md)在同步執行的 Job 上加了預設關閉的軟體選項。若兩個矩陣已連續載入不同槽位、K=512、兩個輸入零點都為 0 且 B 為 N×K，`resident` 可以一次讀取整個 K。仍檢查每個 byte 並按原 64 項分段計算邏輯 `k_chunks`。`lanes` 是其 ARM 主機內圈。`zero_clamp` 只簡化符合條件的量化。當兩個輸入零點為 0，`skip_zero` 可啟用按 A 的零值逐項跳過乘加的模擬，此時不走整段讀取。上述選項不要求更動硬體介面。

## 計數的限制

[Stats](../../Platform/sw/app/gemm_mock.h) 的 commands 包含載入與計算指令，macs 計各命令 M×N×K 減去實際跳過的 skipped_macs。driver 印出的 avoided_macs 已含 skipped_macs，兩者不可再相加。比較工作量時另加 cpu_macs，涵蓋這些最佳化在推論內產生的額外乘加。read_bytes 是 A、B、bias 的外部資料總和，write_bytes 僅計外部 D 或 Y 的有效元素。L1 的回傳暫存器、描述表、stride 空隙、CPU 後處理、cache line、AXI 交易、尾端補齊、同步指令都未算進這兩欄。scratch 讀寫與驗證 tap 另計。只有通過驗證的完整執行可用來比較。

mock 是單一執行緒的範圍檢查。它不會攔截繞過 API 的 CPU 指標存取，也沒有模擬快取內容、總線壅塞或 done 訊號延遲。外部陣列容量與傳入位址的有效性由呼叫者保證。硬體仍需測真實位址和對齊、cache clean/invalidate、最後一次 AXI 回覆、錯誤與逾時。

## 重跑

在 repo 根目錄執行 `bash tools/gemm/run_mock_tests.sh`。預設結果寫入 `Platform/build/gemm-unit/results`。本次[原始 log](evidence/mock-unit/host.log)與[對接 JSON](evidence/mock-unit/vectors.json)用參數 `tools/gemm/evidence/mock-unit` 產生，log 內保存編譯器、參數及來源雜湊。

[獨立測試](mock_test.cc)覆蓋全關時的原 CFU、32 組矩陣各跑三個模式、正負數捨入、K 尾端、兩種 B 排列、列間哨兵、超界、未同步、片內權重重用及兩層串接。L1/L2 與整數公式比，L3 與 TFLM reference 比。腳本再比對原生、強制純 C++、AddressSanitizer 與 UndefinedBehaviorSanitizer 三次執行的向量，及兩組既有 FC 和 BMM 例子的輸入、參數、D 和 Y。這是介面單元測試，完整模型另由 [PC suite](pc_suite.py) 比對。
