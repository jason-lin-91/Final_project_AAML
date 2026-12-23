# 42 秒花在哪裡

**先動矩陣輸出後的正規化。** 這個分支接手的 14 段正規化合計 25.65 秒，其中最後一段逐欄計算就有 17.41 秒。所有矩陣命令連同 CPU 等待合計 5.78 秒。以下均為五筆合計。

2026-12-18，labpc2，65 MHz。同一份 `baf9cfa80920ec34c610337037b3634b0b1eaeaa`、模型、五個開關及 NPU v1 bitstream。計時版用 [九檔診斷副本](../evidence/profile/overlay.sha256)。維持官方 make prog、make run 和 t。沒有改預設韌體、RTL、runner、MicroGraph、模型、輸入或 checker。

| 版本 | 五筆 Invoke cycles | 秒 | 官方檢查 |
|---|---:|---:|---|
| 先前乾淨 clone，排名基準 | 2,759,873,780 | 42.459597 | 5/5 |
| 本次有效分項 | 2,721,489,697 | 41.869072 | 5/5 |

兩次相差 −1.39%。計時版改變指令及記憶體配置，差異成因未單獨量測。保留 42.46 秒作正式成績，分項占比使用 41.87 秒作分母。[逐筆結果](../evidence/profile/result.txt)與[按測資拆分](../evidence/profile/breakdown.csv)可直接複算。

**驗證限制**　[官方 checker](../../../Platform/sw/models/bert_stream_fe_profile.cc#L110)先做浮點比較，再印字。本次十個 PASS、逐筆狀態、總計與所有整數計時都可讀，但十行 Actual/Golden 小數含 NUL。成因待確認，無法從本次 log 核對逐項分數。解碼器只接受這十行原文的雜湊和 PASS 順序，對此輸出警告並停用數字比對。沒有替換原始內容。Mac 模擬的十個輸出只和先前乾淨基準比對至小數六位。未測隱藏資料、重複性或新硬體。

## 互不重複的分項

| 工作 | 五筆 cycles | 秒 | 占比 |
|---|---:|---:|---:|
| 前七層兩次投影後的殘差與正規化，含複製 | 1,667,177,101 | 25.649 | 61.26% |
| 輸入向量及首次正規化，op 5–16 | 523,813,638 | 8.059 | 19.25% |
| 全部 NPU 命令，設定、啟動、等候 | 375,975,820 | 5.784 | 13.82% |
| 注意力查表與六層的 V 加總 | 87,415,103 | 1.345 | 3.21% |
| Q/K 重排與轉置、對齊、V 打包、合併 | 53,326,516 | 0.820 | 1.96% |
| 其餘節點、尾端單列正規化、框架與記帳 | 13,781,519 | 0.212 | 0.51% |

- [14 段正規化](../../../Platform/sw/project/attention_norm.cc#L285)每筆計算 14 × 125 × 512 個元素。逐欄乘法、減偏移、最後加法合計 17.411 秒，殘差相加與平均 6.154 秒，變異數和反平方根 1.009 秒，分組係數 0.686 秒，拷貝 0.379 秒，其餘 0.010 秒。逐欄段平均每個輸出 252.6 cycles，尚未區分乘法和兩次加減各自成本。
- [輸入階段](../evidence/profile/ops.csv)的 op 5–6 共 0.777 秒，op 7–16 共 7.281 秒。在分工上，建議交給 Non-GEMM 組員，尤其是平方差、平均和逐項加減。
- [NPU](../evidence/profile/roles.csv)共 455 道命令，每筆 59 道全連接分塊和 32 道注意力矩陣命令。設定 0.00049 秒、含快取同步的啟動 0.07366 秒、等待 5.71010 秒。每道 WAIT 都比硬體 busy 多 2 cycles，全部 STATUS 為 0。前饋網路放大和縮小兩個矩陣共 4.381 秒，約占命令時間 76%。

## 下一步候選，效益待量

1. **只改本分支的正規化。** 先對[最後一段](../../../Platform/sw/project/attention_norm.cc#L326)的 int8 乘、減、加保留各自捨入、飽和與零點。可在 Prepare 用每段固定參數枚舉兩個 byte 的所有組合，三張表 × 14 段 × 64 KiB 共 2.625 MiB。先驗每張表的所有輸入，再量查表與記憶體成本，另報 Prepare 時間。若 CPU 讀表太慢，考慮在 [NPU.v](../../../Platform/hw/srcs/NPU.v) 加獨立指令處理一組欄位，把每段參數先設好。維持現有矩陣指令，和組員先對齊新編碼。保留通用 Non-GEMM 核心與輸入段給組員。
2. **只想動矩陣硬體時，優先減少重讀權重。** [目前 64 KiB](../../../Platform/hw/srcs/NPU.v#L83)使深度 2048 的回縮矩陣按 [32、32、32、29 列](../../../Platform/sw/app/npu_isa.h#L71)分四道。前七層共 140 道、2.106 秒。若擴至 256 KiB，容量上可合為 35 道。依[控制器的外層讀取](../../../Platform/hw/srcs/npu_gemm_v1.v#L879)推算，每次重讀 512 × 2048 bytes，理論少請求 105 MiB 的權重，實際節省時間待量。地址寬由 11 增至 13 時，須先修正 [821](../../../Platform/hw/srcs/npu_gemm_v1.v#L821)、[861](../../../Platform/hw/srcs/npu_gemm_v1.v#L861)、[1079](../../../Platform/hw/srcs/npu_gemm_v1.v#L1079) 三處對 11 位來源的越界截取，重新驗證容量、時序與輸出。
3. **按總時間選方向。** 假設其他成本不變，逐欄段耗時減半可省 8.71 秒，全部 NPU 命令耗時減半可省 2.89 秒。前者只要淨省約 16.6% 就能打平後者。這是同一份計時的算術情境，實際排名按未插入探針的五次 Invoke cycles 除以實際 CPU 頻率。

## 測量方式與解讀

- 以未修改的 [runner](../../../Platform/sw/app/tflm_runner.cc#L82) 量整次 Invoke。用 [probe.cc](probe.cc) 在專案算子註冊完後包住最外層呼叫，檢查每筆輸出 tensor 順序，含略過的節點。每個步驟與命令只存到 RAM。連結時攔截最終摘要呼叫，先執行原摘要，再印出 1,790 行 OP 和 455 行 JOB，期間不在 Invoke 印計時資料。
- [overlay.py](overlay.py) 在獨立副本對 [npu_gemm_chunk](../../../Platform/sw/app/npu_isa.h#L39) 取四次 mcycle，切成參數設定、START 指令含快取同步、WAIT 等待。WAIT 回傳的 [硬體 busy](../../../Platform/hw/srcs/npu_gemm_v1.v#L744) 含資料讀取、陣列運算與寫回，與 CPU 等待重疊，不另計時。硬體本身沒有分列這三段。每道命令結束後檢查 STATUS，命令之外的呼叫、取容量與額外記帳仍留在外層。每段以無號 32 位差計算，另用 runner 的 64 位時間核對每筆小於 2³² cycles。
- [正規化](../../../Platform/sw/project/attention_norm.cc#L285) 逐列量四段，分別涵蓋殘差加法與平均、平方差到反平方根、分組計算縮放與中心項、每欄乘法及偏移和最後加法。獨立紀錄六層 V 加總、兩層 V 打包與分組矩陣對齊拷貝。其餘按實際節點歸類。第 2、5 層第二個分組矩陣乘法在 V 投影的節點內執行，依命令尺寸辨識。
- 每筆各算子先減掉上述互斥的細項和命令區間，剩餘歸入對應的算子。整筆減掉所有節點後的差保留為框架與未歸類時間。結果可回加到診斷版的 Invoke。讀計數器、指令與記憶體布局變動都可能影響耗時，不能將各項當作無探針版的精確拆分。
- [分層資料](../evidence/profile/ops.csv) 中 inclusive 包含子階段，remaining 已扣除子階段和命令。[各道命令](../evidence/profile/jobs.csv) 的 busy 不可和 wait 相加。[按用途分類](../evidence/profile/roles.csv) 的 wall 只算 setup + start + wait。所有 CSV 時間欄預設為 cycles，seconds 和 percent 欄例外。

- 為估算純矩陣陣列所占時間，依 [v1 狀態機](../../../Platform/hw/srcs/npu_gemm_v1.v#L916)與每道命令的 M、N、K 推算。G_COMP 為 ceil(M/8) × ceil(N/8) × (K+14) 拍，含排空，合計 2.947 秒。G_DRAIN 每個有效輸出一拍，共 0.263 秒。busy 剩餘 2.500 秒含讀寫、控制與其他狀態，不能直接當作記憶體等待。三個數字是 RTL 推算，已含在命令時間內。
- 每筆完整的 358 個節點、每道命令形狀與順序均經過檢查，跟 Mac 模擬的 455 道命令一致。逐筆節點加上外部差額回加到 Invoke。所有 [11 種異常紀錄](../evidence/profile/negative.log)皆被拒絕。

## 只在本機複核

從 repo 根目錄執行。需要本機有 baf9cfa 的 Git 物件，且 Platform 下的原檔與該版一致。封存含本次 [完整日誌與建置資料](../evidence/profile/profile.tar.gz)、[未插樁紀錄](../evidence/profile/baseline.log.gz)與 [Mac 指令模擬](../evidence/profile/host.log.gz)。解壓後只讀取資料，不執行包內的板測腳本。

```bash
set -eo pipefail
E="$PWD/tools/attention/evidence/profile"
D="$(mktemp -d)"
tar -xzf "$E/profile.tar.gz" -C "$D"
for f in baseline host; do gzip -dc "$E/$f.log.gz" > "$D/$f.log"; done
(cd "$D" && shasum -a 256 -c "$E/profile.sha256")
python3 -B tools/attention/profile/overlay.py "$D/regen" | diff - "$D/overlay.sha256"
(cd "$D/regen" && shasum -a 256 -c ../overlay.sha256)
python3 -B tools/attention/profile/analyze.py "$D" > "$D/result.txt"
python3 -B tools/attention/profile/test_decode.py "$D/board.log" > "$D/negative.log"
for f in result.txt negative.log ops.csv jobs.csv roles.csv breakdown.csv; do
  diff -u "$E/$f" "$D/$f"
done
cat "$D/result.txt"
```

另在 Mac 從頭重跑指令形狀與輸出檢查。此處模擬計時器只用於覆蓋紀錄格式及回繞，數值沒有硬體效能意義。

```bash
set -e
D="$(mktemp -d)"
python3 -B -c 'import sys; sys.path.insert(0,"tools/attention"); from verify import check_inputs,kernels; check_inputs(); kernels(3)'
python3 -B tools/attention/profile/overlay.py "$D/overlay" > "$D/overlay.sha256"
bash tools/attention/profile/host.sh "$D"
python3 -B tools/attention/profile/test_decode.py "$D/host.log"
```

## 無效的首次診斷

第一次五筆輸出通過，但 `PROFILE_BEGIN nodes=2 jobs=2097152 errors=2244`。已中斷錯誤的越界列印（exit 130），整份數據排除。[符號表](../evidence/profile/failed-symbols.txt)顯示 count 等欄位位於 0x6312dec4 之後，超過 [啟動程式](../../../Platform/sw/runtime/crt0.s#L12)清零終點 0x6312de08。[連結腳本](../../../Platform/sw/runtime/linker.ld#L39)沒有將 .sbss 納入清零區間。此現象和未初始化狀態吻合，沒有直接讀取上電時的 RAM。因為錯誤輸出超出紀錄區，原始檔只留本機 ../GEMM-profile-20261218-1550/board.log，[節錄](../evidence/profile/failed-header.txt)只含錯誤前的結果和標頭，[雜湊](../evidence/profile/failed.sha256)對應首次完整封存。

在新副本只更換診斷用的 probe.cc，明確重設整個狀態、清空陣列並限制列印範圍。確認 state 和兩個陣列在清零區且板子空閒才重試。兩次各送一次 t，只有第二次產生完整分項。
