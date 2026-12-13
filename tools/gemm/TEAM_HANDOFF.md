# AAML 期末 ｜ GEMM 與 NPU 第一版怎麼合

**等雙方準備合併時，先讓同一份矩陣在原版 TFLM、軟體模擬與 RTL 得到一樣的結果。** 先約定資料怎麼擺、誰做最後一步、何時可以讀結果。各自開發期間用同一份[兩組小矩陣](evidence/interface_examples.json)對答案，不必等大模型上板才找錯。

原版和 [mock 測試向量](evidence/mock-unit/vectors.json)已對齊，完整模型的[逐 op 檢查](REPORT.md)也已在 PC 驗證。硬體指令、容量和分支仍待雙方確認。本次沒有合併。[Job](MOCK.md) 使用元素列距，送出前編成 [固定描述表](WIRE.md) 的 byte 列距。L2 的 int32 列距要乘 4。

## 第一次對接用 minimal

先用 [minimal.mk](minimal.mk) 和同名 PC 設定。L2、64×64、完整 K，只開 fold，B 固定 N×K。其餘全部關閉，CPU 完成量化。先比兩個小向量、尾列和完整模型的 int32 D，再比 Y。每筆 50 FC、16 BMM，五筆形狀和命令數固定，方便隔離硬體錯誤。FC 使用命令內的補償後零點，BMM 仍帶原來的兩個零點。

## 第二次對接用 handoff

minimal 對齊後，再用 [handoff 設定](board_suite.py)做軟體對照。A 是 M×K、B 是 N×K，硬體只回傳 int32 內積，CPU 加 bias、量化、寫出 int8。每個 tile 最大 64×64，完整跑完 K。不依賴預載命令、片上槽位或直接讀 K×N。這些是待確認的需求，[本機紀錄](evidence/guard/scalar/recheck.log)只驗到軟體。L2 一塊 64×64 輸出需要 16,384 bytes，實際可用容量和對齊請先與 RTL 端核對。

注意 `handoff` 啟用了 bias folding。FC 在權重零點為 0 時可把輸入零點的補償移入 bias。硬體請用**命令內的 zA、zB 和實際 K** 做下方 D，別再扣模型裡的原始零點。若先用[兩個小向量](evidence/interface_examples.json)對答案，直接用向量的參數。正式模型的壓縮會改變送進去的矩陣，請先比每一命令的 D，再比還原後的 Y。

少算表以原始列號查詢。每筆 50 個 FC、16 個 BMM 各 8 個 head，共 178 次決策。先比無 callback 與回傳 false 的 callback，命令數和乘加數應相同。之後才加部分列計畫，預設要求略過列的值有正確來源。只在已證明下游不需要的範圍可用 discard，其他無法保證的情況回傳 false。[模型驗收與決策選項](INTEGRATION.md)[介面和保存區壽命](../../Platform/sw/app/gemm_driver.h) · [測試結果](GUARD.md)

## 進階選項

[FFN1 和 QKV 主機測試](FFN1.md)裡，wide 的 8×8 向量內圈只加速 Mac。與組員第一次合併沿用原本的完整 K 和 int32 回傳，先確認 125 列可以切成 64、61 兩塊，尾列不會多寫。只有 RTL 能回 int8、直接讀 K×N 的 B 並支援預載與片上重用，才測 [reduce64](FAST.md)。實際 tile 要按硬體容量調整。若後端只能固定時間跑滿每個 tile，先關閉 FFN1 的 center 和 skip。若能省掉零項週期，再以 op 256、298、340 對照普通矩陣與差額矩陣，從 CPU 準備輸入起算至拿到完整輸出為止。用相同的 int32 後處理與逐 byte 驗證，避免重複加上修正過的 bias。

## 可以直接貼到群組

> 我這邊接 50 個 FC 和 16 個 BMM 的 driver。第一版先用 minimal，A 擺 M×K、B 擺 N×K。我給地址、尺寸、byte stride 和 zero point，硬體跑完整個 K，把 int32 內積寫回，bias 和轉 int8 先由我處理。先讓軟體跟 RTL 對同一份 2×3 輸出，然後測 125 的尾端和 K=2048。
> 硬體端能先回覆你目前的 branch／commit、已有指令表、A/B/C 各能放幾 bytes、對齊限制、一次能算多大，以及 done 是否保證最後一筆寫回已完成嗎？有現成介面我來寫轉接。
> 少算表這邊請先給我一份「全算」範例，約定 op 編號、哪些列有效、下游哪些值還會讀。先讓完整版過，再開少算。大家先別一起改同一份 kernel，合併用獨立整合分支，每次只接一個功能。

## 需要 RTL 端逐項確認

- 指令是否接受 [Wire v1 的 24 個 32-bit word](../../Platform/sw/app/gemm_wire.h)、欄位順序、little-endian 與位址對齊。funct3=7、funct7=0 暫作軟體提案。
- A、B、D 的可用容量、片內 K 分段和 64、61 尾塊支援。
- done 是否等最後一次 AXI 寫回應，錯誤碼與超時後如何撤銷寫入。
- D 是否為有號 int32、緊密 tile、byte stride、完整 K、未加 bias。
- FC 使用已折入 bias 的零點參數，BMM 雙側扣命令中的 zero point，雙方各在哪一步處理。
- CPU、DMA、NPU 由誰做 clean、fence、invalidate，目的緩衝如何避免共用 cache line。

## 每個人交什麼

| 角色 | 負責範圍 | 第一次交接要看到什麼 |
|---|---|---|
| GEMM driver | FC、BMM 入口、資料擺法、切塊、記憶體同步、軟體模擬和回退 | 每筆命令的矩陣、stride、offset、結果及路徑計數，和原版逐 byte 比 |
| NPU | 保持外部介面，實作指令解碼、片上緩衝、乘加及 AXI 讀寫 | 同一向量的 RTL 模擬結果、完成訊號時機、支援尺寸和時序報告 |
| 少算表 | 按模型版本、op、樣本與相依關係決定有效列 | 全算、只留第 0 列、跳過整個 op 三份測試表，加上未計算輸出的消費者清單 |
| 整合窗口，可由 driver 兼任 | 整合分支、建置設定、板測、回退點 | 一個可重建的 commit、各模組版本、開關、雜湊、完整 log 和測試表 |

## 軟硬體只約一種矩陣表示法

每個 batch 或 attention head 各送一個工作。A 是輸入的 M 列，每列 K 個 signed int8。B 是 N 列，每列 K 個 signed int8。每一列 B 對應一個輸出欄。Y 按 M 列、每列 N 個值寫回。例子中 M=2、N=3、K=5，正好能看出 M、N 顛倒以及尾端漏算。

```text
D[i,j] = sum_k (A[i,k] - zA) * (B[j,k] - zB)
FC  的 S[i,j] = D[i,j] + bias[j]     沒有 bias 時視為 0
BMM 的 S[i,j] = D[i,j]
Y[i,j] = clamp(TFLM_MultiplyByQuantizedMultiplier(S[i,j], multiplier, shift) + zY, lo, hi)
```

這裡傳原始 zero point，進入 TFLM 參數時才換成負號。硬體算乘積前先擴位，不能把減完零點的值塞回 int8。FC 的 bias 在全部 K 累加完後只加一次。BMM 兩邊都可能非零。對照 [FC 原碼](../../tflite-micro/tensorflow/lite/kernels/internal/reference/integer_ops/fully_connected.h#L139)、[BMM 原碼](../../tflite-micro/tensorflow/lite/kernels/internal/reference/batch_matmul.h#L251)、[雙重捨入](../../tflite-micro/tensorflow/lite/kernels/internal/common.h#L253)。

**第一版交界在 D。** 硬體寫回 signed int32，driver 做後處理。等雙方完全一致，第二版才讓硬體直接寫 Y。S 是核對用，不要把它誤當成 D 再加 bias。

| 要定下來的欄位 | 建議規則 |
|---|---|
| 工作描述 | `version, mode, A, B, dst, M, N, K, strideA, strideB, strideDst, zA, zB`。位址與 stride 以 byte 表示。板上位址 32 bits，Mac mock 在描述表外用 32-bit 代號綁定完整指標。數值及尺寸欄位用 32 bits，zero point 有號。 |
| 擴充到 Y | 加 `bias_addr, has_bias, multiplier, shift, zY, lo, hi`，由 driver 帶入原版參數。未支援 Y 就回 D。 |
| 命令與版本 | 優先沿用組員現有指令。若尚未定，建議一個查版本指令和一個同步執行指令，後者以 rs1 傳描述表位址、rs2 傳長度，rd 回狀態。雙方確認 funct3／funct7、欄位順序、位元寬、對齊和錯誤碼後，用同一份表產生 C 與 RTL 常數。不可覆蓋[原示範指令](../../Platform/sw/app/cfu.h#L8)。 |
| 切塊 | M、N 可由軟體分塊，stride 依送入的實體緩衝。L2 的 D 暫存區每列緊密排列，列距為本塊有效欄數 × 4 bytes，CPU 後處理才寫回原 Y 的列距。優先由 NPU 在片內迴圈跑完 K。若 K 必須分次送，另約 `first / continue / last` 與累加緩衝識別碼。第一塊清零，末塊才寫出。不合法參數在發送前攔截。 |
| 尾端與同步 | 越界 lane 禁止讀寫，若必須補值，原始 int8 要補各自的 z。C 輸出用獨占、整條 cache line 對齊的緩衝。CPU 先 clean 描述表、輸入和可能髒的目的區，再交給 NPU。完成需等所有 AXI 寫入回應、檢查錯誤，CPU invalidate 目的區後才讀。先用相鄰哨兵和連續兩次不同輸入驗證。 |
| 錯誤與回退 | 版本不合、尺寸不支援等在送出前回原版並記次數。已發出的命令若失敗或逾時，停止該次驗證並保存 trace，不能讓 CPU 與仍在寫入的 NPU 共用輸出。CPU 等待 done 的期間需由 RTL 或模擬環境處理超時。 |

[CPU 送出指令](../../Platform/hw/srcs/sources_1/imports/Backend_top.v#L542)使用兩個 32-bit 運算元，[Exec 完成條件](../../Platform/hw/srcs/sources_1/imports/Exec.v#L441)包含 NPU_done。[D-cache 資料寬與索引](../../Platform/hw/srcs/sources_1/imports/dcache_pro.v#L51)對應 32-byte cache line，[軟體已有 clean 與 invalidate](../../Platform/sw/app/cbo.h)。[arena 只明訂 16-byte 對齊](../../Platform/sw/app/tflm_runner.cc#L27)，不要直接假設每個 tensor 都獨占完整 cache line。以上同步方式須用實機驗證。

## 第一次對答案

將 [JSON](evidence/interface_examples.json) 交給 RTL testbench。A、B 都是列優先、已整理好的資料。先算前四項，再補第 5 項，依序比下面三欄。最後一欄由[原版 kernel 產生](interface_examples.cc)，前兩欄由整數公式計算。這兩筆是自製介面例子，沒有改課程測資。

| 例子 | 前 4 項的第一格 | 全 K 的 D，依列排列 | 最終 Y，依列排列 |
|---|---:|---|---|
| FC | 31 | 51, −24, −10 ／ 39, −7, 56 | 12, −10, −1 ／ 9, −6, 12 |
| BMM | 11 | 23, −52, −38 ／ 3, −43, 20 | 4, −10, −10 ／ −1, −10, 3 |

例如 FC 第一格，A 扣掉 −3 得到 `[0,7,-5,8,4]`，和 B 第一列相乘再加總為 51。加 bias 3 得 54。原版 multiplier 1073741824、shift −1 依序得到 27、14，加 zY −2 得 12。若第一格停在 31，先查 K 尾端。若 D 都對而 Y 錯，先查 bias、負數捨入、zero point 和 clamp。

下一批驗收要含 K=125、K=2048、N=125、非緊密 stride、兩個 head、無 bias、負極值、目的區旁哨兵、延後 AXI 回應與錯誤回應。兩個小例子通過尚不足以宣告 RTL 正確。

## Git 怎麼合

1. **固定共同起點。** 先前查詢的 origin 只看到 `main@5ace82f`。每位組員先提供可取得的 branch 和確切 commit。尚未共享的程式可以先交換 patch。整合者從共同起點另開 `integration/bert-v1`，保留目前 main。
2. **先合介面和例子。** 一人維護指令定義與資料格式。driver 只依賴這份合約。未來由硬體組把新增模組放在[既有 Tcl 會讀取的位置](../../Platform/hw/build_SoC.tcl#L9)。少算表只提供資料和查詢函式，由 driver 呼叫，避免兩人同時改 kernel。
3. **再合 driver 和 mock。** 新路徑預設關。先確認全關等同原版，再分別打開 FC、BMM，完成逐 op 驗證。無須等 RTL 寫完。保留可回退的已驗證 commit。
4. **接 RTL。** 先以 RTL simulation 對 D，再驗證實際 CFU 路徑。PC 驗證達標後才上板。先跑代表形狀，再跑完整五筆。用路徑計數確認命中 50 個 FC 與 16 個 BMM，另列 head、tile、fallback 次數。準備送評的版本必須確實使用硬體。
5. **最後逐項加入加速功能。** 一次合一個具名 commit，每次跑同一組測試並留父版本作對照。少算表最後接，預設全算。若出錯，從最近通過的 commit 開新候選，隔離有問題的差異。不要直接在 main 除錯。

| 發生衝突時 | 由誰決定 |
|---|---|
| 指令編號、資料型別、done 定義 | driver 與硬體一起更新合約和向量後重驗 |
| `tflm_patches/`、CFU 軟體路徑 | driver 負責，先按原版輸出定位第一個差異 |
| NPU RTL、硬體暫存與 AXI 交易 | 硬體負責，外部 AXI 介面保持不變 |
| 評測命令、預設開關、版本記錄 | 整合者從乾淨 checkout 重現，提交與公開由團隊另行決定 |

### 合併前最容易漏掉的三件事

- [助教指定檔案](https://nycu-caslab.github.io/AAML2026/project/final_project.html#files)有 `reference/fully_connected.h`，但 [INT8 真正呼叫](../../tflite-micro/tensorflow/lite/micro/kernels/fully_connected.cc#L109)的是 `reference_integer_ops`。建議在指定 header 的 patch 內放共用轉接函式，由 INT8 入口的 patch 確實呼叫。BMM 也經過指定 header，兩者皆用計數驗證。
- [Makefile](../../Platform/sw/Makefile#L239) 編譯 TFLM 與 app 的 flags 不同。開關與 CFU 呼叫盡量集中在 app／project 的單一實作，patch 透過薄函式呼叫。用實際編譯命令和執行計數確認 mock／硬體選擇。切換版本請用乾淨目錄，避免[舊 patch 留在 build/src](../../Platform/sw/Makefile#L268)。
- [課程評測](https://nycu-caslab.github.io/AAML2026/project/final_project.html#submission)從 clone 後執行 `make prog && make run`。目前無參數時 [MODEL_FILE、MODEL_PROFILE 為空](../../Platform/sw/Makefile#L9)，[project.mk 被忽略](../../.gitignore#L6)，[選單 t 會受條件編譯影響](../../Platform/sw/main.cc#L33)。先向 TA 確認是否注入模型與開關。若不注入，需先確認允許的提交設定，再以全新 checkout 驗收。這次未改官方流程或預設值。

## 真硬體錯誤處理提案，尚未實作

目前 [driver 的 check](../../Platform/sw/app/gemm_driver.cc#L47) 在 host 會 exit(4)，RISC-V 才會 trap。非法少算表在送命令前會改為全算，這不等同裝置故障回退。以下需要 RTL 和 driver 一起定義。

1. **送出前**核對版本、模式、容量、地址、對齊、K 及輸出範圍。若不支援，原始輸入還在且沒有在途寫入，回原版 kernel 並記錄 fallback 原因。驗證加速路徑時，有任何 fallback 都要單列，不能宣稱全數命中。
2. **命令送出後**記錄序號、sample、op、head、tile 和原始錯誤碼。若 CFU 會讓 CPU 一直停在同一指令，CPU 無法靠輪詢保護自己，需硬體 watchdog 或非阻塞送出及獨立狀態查詢。超時門檻待量，應由最慢合法工作與記憶體等待分布決定。
3. **超時或不確定寫回狀態**立即隔離目的緩衝、停止新命令，等待取消確認並排空 AXI 寫入，或執行有明確完成語意的 reset。未證實裝置停止寫入時，整次 Invoke 作廢，不可直接由 CPU 重寫同一塊記憶體。
4. **已確認裝置靜止**才 invalidate、清空槽位與 pending 狀態。若輸入仍完整、整個 op 能重做，從乾淨輸出完整重算。已串接、輸入被覆寫或無法確認時，從原始輸入重新推論。錯誤與重試花費全部入帳，保存第一個 mismatch。

## 組員改 graph 時會失效的部分

| 固定條件與程式入口 | 改動後的影響與必要動作 |
|---|---|
| [節點編號](../../Platform/sw/app/gemm_node.h)採單一 subgraph、358 個 op、TFLM NodeAndRegistration 排列，依 [Init 和 Prepare 順序](../../tflite-micro/tensorflow/lite/micro/micro_graph.cc)記錄 | 新增、刪除或重排節點後，重做 op 對照表、第一個 FC 的樣本起點與最後一個 FC 的結算點。多 interpreter 或並行呼叫需先拆開全域狀態。 |
| [固定尺寸及結算](../../Platform/sw/app/gemm_driver.cc)採 8 個 block、每個 6 FC，另 2 FC，16 BMM、8 heads。每筆 178 次表決策、37,378 個 fold 欄位、3,273,991,168 次完整乘加 | 變更 block、hidden=512、FFN=2048、列數 125、輸出類別數或 bias 後，須重算所有容量、計數與結算不變量。換模型需重驗權重零點、逐通道量化、bias 折疊與溢位上界。 |
| [BMM 入口](../../Platform/sw/tflm_patches/tensorflow/lite/kernels/internal/reference/batch_matmul.h#L32)固定 rank 4、batch 1、8 heads，(M,N,K) 僅 (125,125,64) 或 (125,64,125)，[micro 入口](../../Platform/sw/tflm_patches/tensorflow/lite/micro/kernels/batch_matmul.cc)要求 adj_x=false | 形狀、轉置或廣播一變，重新確認 stride、每個 head 指標、BMM2 相同列重用與直接讀取 K×N 的條件。 |
| [FC 派工](../../Platform/sw/app/gemm_driver.cc)把每組第 4 個 FC 當 projection，以相鄰 3 個同源 FC 辨識 QKV，FFN2 預期是 FFN1 的下一個 op，FFN1 後三層以 layer index 5 起算 | 插入轉換、重新排程、增加消費者、改變 tensor 壽命都可能使 scratch 重用或預先計算不成立。停用相應功能後重新驗資料相依。 |
| [少算表](../../Platform/sw/app/gemm_plan.h)綁定具體 op ID、MUL 參數、常數 RHS、下游 consumers、row 軸及第 353 個索引的切片 | 即使只改量化比例也要停用舊表，重建 [Prepare 證明](proof/proof.sh)、完整逐 op 基準與遮罩。不可沿用舊 prefix 或以前的效能。 |

所有 graph 變動還須同步核對 [PC](suite_main.cc)、[native](native_flow.py)、[診斷](board_suite.py)、[工作量](account.py)及[歷史計時工具](host_bench.py)中的 op 數、位置、tensor 尺寸與模型 SHA。模型、checker 及課程流程的任何變動需另行確認。
