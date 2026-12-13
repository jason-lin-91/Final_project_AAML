# AAML GEMM 開發與重跑

**第五輪**　[整合驗收與限制](INTEGRATION.md)可用 `bash tools/gemm/run_integration.sh` 在本機新目錄重跑。請用乾淨的 GEMM 分支。這組指令不會執行板上探針。下列舊版命令保留作對照。

**第四輪**　[審查修正、全算 planner 計時及驗證](GUARD.md)用 `bash tools/gemm/run_ffn1.sh Platform/build/gemm-guard --guard` 重跑。全部在本機執行。第一次與組員對接先看 [minimal](TEAM_HANDOFF.md)。測速需有 ARM dot product 支援，計時前會核對執行檔 SHA-256 與實際派工。早期建置紀錄沒有執行檔 SHA-256，請重新建置到新輸出目錄。

**第三輪**　[FFN1 與 QKV 計時、跳零取捨及合併建議](FFN1.md)可用 `bash tools/gemm/run_ffn1.sh` 重跑。這是純本機驗證，含強制純 C++ 的暫存副本測試，結果預設存 `Platform/build/gemm-ffn1`。支援 AArch64 dot product 的主機才會啟用 8×8 內圈。

**第二輪**　[fast64 與可攜版 reduce64](FAST.md) 的測試入口是 `bash tools/gemm/run_fast.sh`，以下保留第一輪方法與對照。

從[驗證報告](REPORT.md)看目前通過的範圍，從[效能比較](RESULTS.md)選實驗組合。[論文筆記](PAPERS.md)對照 15 篇原文與本模型。[模擬介面](MOCK.md)及[測試向量](evidence/mock-unit/vectors.json)適合未來和硬體端對答案。只針對固定模型，一次一個 interpreter、單一執行緒。

## 在本機重現

從 repo 根目錄執行。需要 Git、Bash、Python 3.9 以上、支援 C++11 和 ASan/UBSan 的 Clang、tar 和 shasum。所有建置輸出放在 Platform/build。原始逐 byte trace 約 548 MB，不納入 Git。若同機已有編譯工作，先設 `PARALLEL=1` 讓候選逐一推論。不要同時跑兩個使用同一份快取的套件。

```sh
bash tools/gemm/run_pc_all.sh
```

這一個指令依序驗證模型與原 checker 雜湊、舊 CFU、mock、少算表、原版與候選、四項故障、每列分組的少算量、sanitizer、記帳和一個真實輸出元素。重跑結果預設存 `Platform/build/gemm-results`。原始基準取自本機 Git 的 `5ace82fd26a976fe0d868329087c823f4afa19cc`。舊的 `check_pc.py` 仍保留「公開浮點常數 bits 必須相等」的額外檢查，會以 1 結束。完整測試採用原版課程 checker 加上候選對原版各 op 的逐 byte 比較。

另可在沒有其他編譯或推論工作時，以上述結果重跑單工計時。此數值只適用當下的 Mac 與軟體模擬。

```sh
python3 tools/gemm/host_bench.py Platform/build/gemm-results
```

診斷用 runner、原版對照、每個 op 的 hash 與 cycles 另見[離線韌體工具](BOARD_CHECK.md)。這些驗證在建置目錄產生副本，官方 Makefile、runner、menu、cycle counter 和 tflite-micro 目錄都保持原狀。

## 什麼時候會走新路徑

原建置沒有定義 `GEMM_MOCK`，程式維持原路徑。測試建置同時對 app 和 TFLM 定義 `GEMM_MOCK=1`，RISC-V 另須 `USE_SOFTWARE_CFU=1`。在 AllocateTensors 前呼叫 `gemm::configure(gemm::build_config())`，每筆輸入用 `begin_sample`，每個 op 進入前用 `begin_op`，最後用 `end_sample` 驗證計數。診斷腳本已加入這些呼叫，只有旗標而沒有 configure 時維持關閉。PC 批次以同一份 [Config](../../Platform/sw/app/gemm_driver.h) 依名稱選擇路徑。故障注入僅能從 PC 測試入口啟用。

[開關定義](../../Platform/sw/app/gemm_switches.h)裡，功能預設關閉。tile 邊長預設 32，跳零分組預設 125 列。這些數字是實驗參數。裝置上限和暫存槽容量由 [gemm_mock.h](../../Platform/sw/app/gemm_mock.h) 定義。

| 開關 | PC 名稱 | 內容 |
|---|---|---|
| 未定義 GEMM_MOCK 或 GEMM_LEVEL=0 | pure、off | 前者未編入 mock，後者有 mock 但不送命令 |
| GEMM_LEVEL=1、2、3 | dot、tile、int8 | 內積回暫存器、矩陣回 int32、矩陣回最終 int8 |
| GEMM_TILE=16、64 | tile16、tile64 | L3 單獨改輸出區塊的邊長 |
| GEMM_FOLD | fold | L2 加上 Prepare 折 bias |
| GEMM_REUSE、GEMM_WEIGHTS | reuse、weights | L3 各自重用 A 的一批列或 B 的一批輸出欄 |
| GEMM_QKV | qkv | L3 同一輸入放入 slot 0，三個 FC 使用各自的量化參數 |
| GEMM_FFN | ffn | 需要 L3，slot 1 串接相鄰兩層，每次最多 16 列 |
| GEMM_BMM_DIRECT | bmm | BMM2 直接取 K×N 的右矩陣，mock 內部調整排列 |
| GEMM_PLAN | plan | 預設全算，接收外部逐 op、head 的表 |
| GEMM_SPARSE | sparse | L3 縮回投影只保留這組列有非零值的 K |
| GEMM_SPARSE_ROWS | group64、group32、group16 | 在 sprint 上分組壓縮，每組重新找零、打包 A 和 B |
| 組合 | minimal | L2、64、只開 fold，尺寸固定 |
| 組合 | minimal | L2、64、只開 fold。第一次 RTL 對接的軟體對照 |
| 組合 | handoff | L2、64、fold、plan、sparse 64、unique、constant。B 為 N×K，CPU 量化 |
| 組合 | balanced | L3、64、fold、reuse、weights、qkv、bmm、plan |
| 組合 | sprint | balanced 再加 sparse，預設一次看完整 125 列 |
| 組合 | all | L3、32、全部旗標。FFN 已在前一層消費中間值，優先於外部 sparse，實際 scans=0。plan 沒有外部表時仍全算 |

補充測試 `all8` 將 all 的區塊邊長縮到 8，確認小區塊的權重重用不會覆寫仍在使用的 FFN 暫存槽。

### Prepare 與 int32 安全性

在 [FC Prepare](../../Platform/sw/tflm_patches/tensorflow/lite/micro/kernels/fully_connected.cc#L70) 保存 50 個 FC 的張量 ID、權重位置和原單一 multiplier、shift。開 fold 時，對每欄在 int64 計算 `b′ = b − zA × sum(W)` 並檢查 int32 範圍，送入命令時將 zA 改成 0。原模型的全部 FC 權重零點都是 0。[逐欄掃描](inspect_workload.cc#L111)用 `|b′| + 128 × sum(|W|)` 和 `|b| + (128 + |zA|) × sum(|W|)` 兩式包住所有 int8 輸入可能的累加值。37,378 欄最大 |b′| 為 1,265,076，量化前保守上界為 18,061,607，均小於 2,147,483,647。[掃描輸出](evidence/workload.txt#L368)

此步在 AllocateTensors 執行一次，位於官方 [Invoke 計時區間](../../Platform/sw/app/tflm_runner.cc#L81)外。多用 149,512 bytes 的 int32 bias。時間和空間應列入部署成本。實際生效的 K 子集變動時，必須同時恢復原本的 bias 和 zA。壓縮時另外預留 A、B 及索引等靜態緩衝，共 1,310,720 bytes，屬 host 或 CPU 記憶體，未證實適合最終板上配置。

### 中間值與少算表

FFN 只在已固定的相鄰兩個 FC 上串接。第一個 FC 完整量化後供第二個 FC 從 scratch 取用。驗證版每筆另讀回 2,048,000 bytes 確認第一個 op 的全部輸出。第二個 FC 先算到獨立 64,000 bytes 的空間，等原圖正式進入才複製至其輸出，避免提早破壞 arena 中仍有效的資料。這部分每筆讀加寫共 1,024,000 bytes。兩種額外成本均列帳。

[Planner 介面](../../Platform/sw/app/gemm_driver.h)傳入當筆 sample、op、head 和連續列的起點與長度。count=0 跳過整個矩陣，first=0、count=1 只算第 0 列。預設 discard=false 時，協作者必須提供本次正確、和輸出不重疊的完整保存區，driver 只複製被略過的列。ID、範圍、大小、儲存區不合格時全算。無法從指標驗證保存內容的語意，提供端須保證來源與壽命。用原始列號每個 FC 或 BMM head 查一次。回傳 false 或要求全算會保留原排程。只有部分計畫或跳過才覆蓋相應矩陣及有相依的串接。FFN 串接可能在 FFN1 先查 FFN2，保存區要維持到 FFN2 消費完畢。第五輪另有 discard=true，僅限已證明不必保留的列，保存指標和長度皆須為零。只有文末 _exact 正確性對照會讀取原版輸出補列。[測試](driver_test.cc)

## 真實輸出元素的手算

以第一筆公開測資的 op 17、輸出第 0 列第 0 欄為例。完整 512 項輸入、權重和累積可查[逐項紀錄](evidence/element.txt)，重算程式為 [trace_element.cc](trace_element.cc)。

1. 輸入零點 −56，權重零點 0。前兩項為 `(−61 + 56) × (−66) = 330` 與 `(−59 + 56) × 7 = −21`，部分和 309。
2. 512 項原始內積 −62,799，權重和 1,062。中心化後為 `−62,799 + 56 × 1,062 = −3,327`。加上 bias 68，得到 −3,259。若用 fold，先算 `68 + 56 × 1,062 = 59,540`，再加原始內積也得 −3,259。
3. [原版 scale 計算](../../tflite-micro/tensorflow/lite/kernels/kernel_util.cc#L326)得到約 0.001500522。[量化倍率](../../tflite-micro/tensorflow/lite/kernels/internal/quantization_util.cc#L53)為 1,649,841,118，shift 為 −9。乘積 −5,376,832,203,562。依 [double rounding](../../tflite-micro/tensorflow/lite/kernels/internal/common.h#L253)先取高位並捨入成 −2,504，再除 512 取整成 −5。
4. 加輸出零點 −3，落在 int8 範圍內，得到 **−8**。與原版 tensor 167 的第一個 byte `0xf8` 相同。[最終比對](evidence/element.txt#L515)

## 正式 runner 的本機測試

最新版本由 TFLM 的 FC Init、FC 和 BMM Prepare 記錄節點身分。每次第一個 FC Eval 自行開始該次推論。保留原始 runner、MicroGraph、預設全關與既有 Makefile。使用 [minimal.mk](minimal.mk) 作為乾淨測試副本的 Platform/sw/project.mk 可明確選擇 L2 軟體 mock，兩類 C++ 編譯命令都要看見開關。這是本機驗證設定，尚未接上 RTL。GEMM_AUTO_TRACE 預設關閉，開啟時在最後一個 FC 印出計數，會污染 Invoke 計時。

## 少算表實驗

[Prepare 證明](proof/proof.sh)固定模型與參數。先跑 bash tools/gemm/proof/proof.sh，再用 pc_suite.py 測六組 handoff、fast64、fastall、all、mix、wide。每組加後綴 _exact 會在測試程式讀取當筆原版輸出作為保存區，逐 byte 全比，限正確性實驗。_poison 只複製 0x33，_dead 不複製，兩者依 [下游需求](evidence/integration/proof/mask.csv)核對所有有效 bytes。_qk 與 _cls 分別單獨驗證兩種不複製規則。少算模式和全算模式都不更改 checker。尚未有同組的真實表或硬體效能數據。
