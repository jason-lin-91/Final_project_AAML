# 板上 CPU 成本小實驗

**狀態為已備妥、未執行。** [探針程式](probe.cc)只做主機語法檢查，[分析器](model.py)只試讀既有 mock 紀錄。板上單價、CPU cycles 估算、硬體 cycles、完整 Invoke 都待量。[靜態檢查紀錄](static-check.log)列出所讀檔案與結果。

要回答兩個問題。相同矩陣交給 L3 做量化，CPU 省下的工作是否足以抵銷硬體新增成本？先掃描、壓欄和還原重複列，能否省下更多運算與傳輸時間？

## 先看計數

在 repo 根目錄執行以下 Python 命令即可讀取[整合測試](../evidence/integration/pc)。它只讀文字檔。預設取前五筆公開輸入，`--samples 25` 才納入合成資料。CSV 輸出到 stdout，條件差額和校準資訊到 stderr。

```bash
python3 -B tools/gemm/cost/model.py --compare minimal handoff
```

**優先選用相同 tile、相同 fold 的逐項對照。** 使用 [compare_profiles.py](../compare_profiles.py) 產生並驗證的七份同名 `.log`。先用 minimal → minimal_plan 確認全算 planner 的影響，再逐步開啟 FFN2 每 64 列壓欄、相同列去重、投影恆定欄補償。每一步只變更一個設定。最後兩對只變更 L2/L3。這組輸入無需 Mac 計時。

```bash
COUNTS=tools/gemm/evidence/integration/profiles
python3 -B tools/gemm/cost/model.py --pc "$COUNTS" \
  --profiles minimal,minimal_l3,minimal_plan,minimal_sparse,minimal_unique,handoff,handoff_l3 \
  --compare minimal minimal_plan --compare minimal_plan minimal_sparse \
  --compare minimal_sparse minimal_unique --compare minimal_unique handoff \
  --compare minimal minimal_l3 --compare handoff handoff_l3
```

同一目錄同時指定 minimal 或 handoff 和它的 `_l3` 版本時，分析器逐筆檢查命令、MAC、A/B 資料量與其他計數是否一致。L3 寫回量須為 L2 的四分之一，bias 讀取量須符合 L2 後處理紀錄，CPU 的 post_bytes 須歸零。計數相符可以檢查工作量，矩陣內容仍須由獨立的逐 byte 驗證確認。

只比較單一方向時，下面兩組使用既有測試的個別目錄。不同版本的計數只供檢查公式，採用數值作決策前，應用同一版本重跑相關設定。分析器會拒絕跨目錄配對。可重複指定 `--pc` 匯入其他設定，每個名字須恰好找到一份紀錄。

```bash
python3 -B tools/gemm/cost/model.py --pc tools/gemm/evidence/mock-pc \
  --profiles balanced,group64 --compare balanced group64
python3 -B tools/gemm/cost/model.py --pc tools/gemm/evidence/fast/mock-pc \
  --profiles packed32,rows32,reduce32 --compare packed32 rows32 --compare rows32 reduce32
```

| 要比較的動作 | 基準 → 候選 | 解讀限制 |
|---|---|---|
| FFN2 只保留有用欄 | [balanced](../evidence/mock-pc/balanced.log) → [group64](../evidence/mock-pc/group64.log) | 同時改變分批與載入次數，須納入命令開銷 |
| 相同列只算一次 | [packed32](../evidence/fast/mock-pc/packed32.log) → [rows32](../evidence/fast/mock-pc/rows32.log) | 兩者主機 panel 設定也不同。此處只讀邏輯工作量，不由 Mac 時間推板上損益 |
| 投影恆定欄移入 bias | [rows32](../evidence/fast/mock-pc/rows32.log) → [reduce32](../evidence/fast/mock-pc/reduce32.log) | CPU 補償乘加另計，須補量後才有完整損益 |
| 組合效果 | minimal → handoff | 同時改變三個方向，不能歸因給其中一項 |

### 五項 CPU 成本如何估算

每一筆使用[同一份 driver 計數](../../../Platform/sw/app/gemm_driver.cc#L664)。下表符號都是每單位的板上 cycles。輸入為同一套模型與編譯設定的多筆計數總和。

| 動作 | 校準單位 | 計數怎麼乘 |
|---|---|---|
| CPU 量化 q | 待量，每輸出一個 int8 | [L2 的 D](../../../Platform/sw/app/gemm_driver.cc#L67) 每格 4 bytes，Q = write_bytes / 4。L3 的 Q = 0。post_bytes 另含輸出與 bias，不能直接除 4 |
| 搬移壓縮 p | 待量，每個 pack byte | [pack_bytes](../../../Platform/sw/app/gemm_driver.cc#L313) 含 FFN2 掃描、A 和 B 搬移，也可能含恆定欄修正或置中資料 |
| 列雜湊掃描 h | 待量，每個 probe byte | [probe_bytes](../../../Platform/sw/app/gemm_driver.cc#L196) 含抽樣、每次 memcmp 按 2K 保守計數，以及投影欄比較 |
| memcpy c | 待量，每個 copy byte | [copy_bytes](../../../Platform/sw/app/gemm_driver.cc#L229) 已算讀和寫。複製 512 bytes 計 1,024 單位，無須再乘 2 |
| 軟體命令 d | 待量，每道命令 | [同一個發送入口](../../../Platform/sw/app/gemm_mock.cc#L811)分三種係數 d2、d3、dload。矩陣命令數 M = commands − loads，載入數 L = loads |

```text
CPU5(L2) = Q·q + pack_bytes·p + probe_bytes·h + copy_bytes·c + M·d2 + L·dload
CPU5(L3) =       pack_bytes·p + probe_bytes·h + copy_bytes·c + M·d3 + L·dload
```

有 UART 紀錄後，`cpu5_cycles_est` 才會填入上述估算。pure、off 沒有啟用 mock，五項估算不適用，這兩條路徑仍有原版 TFLM 成本。L1 使用 rd，這個模型不涵蓋。只適用目前 L2 全部 D 寫到外部、L3 在裝置完成量化的設定。

**相同工作量的 L2 → L3 假設。** 固定每個 tile、命令數與原先所有 CPU 壓縮決定。可少做 Q 次 CPU 量化、少寫回 3Q bytes。若 L3 每個 tile 都讀一次原 CPU 使用的 bias，可多讀 `post_bytes − 5Q` bytes，這是由[後處理記帳](../../../Platform/sw/app/gemm_driver.cc#L75)推得的邏輯量。每筆資料來回不等於實際 AXI 流量。估算 CPU 節省 `Q·q + M·(d2 − d3)`。只有這項節省大於其餘路徑的淨增 cycles 才值得改 L3。其餘成本包括硬體量化、bias 搬入、D 改 Y 的傳輸差額、快取同步與等待，全部待量。

下表取[試讀結果](static-check.log)的五筆公開輸入總和，列出同一排程改成 L3 的條件估算。

| L2 設定 | 省下的 CPU 量化次數 | 少寫 bytes | 可能多讀的 bias bytes | 淨省 cycles |
|---|---:|---:|---:|---|
| [minimal](../evidence/integration/pc/minimal.log) | 30,602,570 | 91,807,710 | 1,484,840 | 待量 |
| [handoff](../evidence/integration/pc/handoff.log) | 26,216,138 | 78,648,414 | 1,423,400 | 待量 |
| [handoff_dead](../evidence/integration/pc/handoff_dead.log) | 17,038,938 | 51,116,814 | 1,126,440 | 待量 |

**壓欄與去重的損益。** `--compare` 輸出的 `extra_cpu5_cycles_est` 是候選減基準。若裝置少算 S 個 MAC 且 S > 0，`cpu5_delta_per_saved_mac` 為這個差額除 S。只有在其他成本相同時，這才是每少算一個 MAC 需省下的 cycles。完整判準是裝置、記憶體與同步的合計節省，大於五項 CPU 增量加其他 CPU 增量。重疊執行的區間只計一次。實機若補零後仍跑滿 tile，少算的邏輯 MAC 可能沒有省時。用實際命令序列量 done 和完整 Invoke 才能驗證。

**模型缺口。** `cpu_correction_macs` 是額外 CPU 乘加次數，`transpose_bytes` 沿用[既有帳法](../account.py)計 BMM2 轉置。兩者、Prepare 的 fold、planner、cache clean/invalidate、publish/acquire、FFN tap、其他 TFLM 算子等成本待量。單一壓縮比例不代表所有稀疏度，`probe_bytes` 也混合長短不同的 memcmp 與恆定欄掃描。CPU5 只作初估，這些差異若足以改變決策，應對候選加測其實際形狀與資料分布。沒有實測就不填完整 cycles 或宣稱板上加速。

## 未來板測步驟

以下是待執行的計畫。這次沒有建置、連線、燒錄或執行 firmware。

1. 在有 RV32 工具鏈的環境記下 Git commit、編譯器和版本、實際核心時脈、bitstream、快取設定與實驗日期。建立全新目錄，透過[現有 Makefile](../../../Platform/sw/Makefile)指定獨立 project.mk。僅編入小實驗、gemm_mock 和 perf，沿用啟動與 UART。沒有連入預設選單、模型或 software_cfu.cc，原專案檔不變。

```bash
mkdir -p Platform/build
B="$(mktemp -d "$PWD/Platform/build/cost.XXXXXX")"
cat > "$B/project.mk" <<'MK'
USE_SOFTWARE_CFU := 1
APP_DEFINES += -DGEMM_MOCK=1 -DGEMM_COST_PROBE=1
vpath probe.cc $(abspath ../../tools/gemm/cost)
override APP_CC_SRCS := probe.cc app/gemm_mock.cc app/perf.cc
MK
make -C Platform/sw BUILD_DIR="$B" PROJECT_CONFIG="$B/project.mk" "$B/tflm_patch.stamp"
make -C Platform/sw BUILD_DIR="$B" PROJECT_CONFIG="$B/project.mk" all
```

2. 確認新目錄的 main.elf 和 main.bin 的 SHA-256，核對 link log 只包含上述 app 檔案和 runtime。取得上板授權後，使用實驗環境既有方式單獨載入這個 main.bin。保留完整串口輸出。這個入口只跑一次小實驗。恢復原 firmware 後再做其他測試。
3. [probe.cc](probe.cc)透過[既有 perf_get_mcycle64](../../../Platform/sw/app/perf.h#L16)讀取核心週期。每輪輪換七個測項的順序，各暖身一次，依相同次數測空函式及工作函式，計時外才列印。九輪共 63 筆。若收到的命令數不符、mock 真正執行了含計算的命令、資料單位異常或淨時間不為正，該次紀錄不得用於校準。
4. 量化用 64×64，混合有 bias 與無 bias 的輸出。壓縮掃 64×2048，保留 512 欄，同時整理 512 列權重。列掃描用 125×512，其中 32 列相異。memcpy 逐列搬 512 bytes。命令測三類，分別走實際 L2、L3、載入的 encode 與 submit_wire，在本程式的 software_cfu_raw 檢查參數並立即返回。這個數字包含軟體描述表準備、綁定與測試函式呼叫成本，**硬體指令、裝置運算、DMA 與 done 等待均待量**。
5. 把單次完整 UART 紀錄交給分析器。它核對輪次、順序與單位，用九輪 `(ticks − base) / units` 的中位數作係數，另報最小、最大值和 SHA-256。若差額小於波動，應另取獨立輪次再決定。

```bash
python3 -B tools/gemm/cost/model.py --uart /path/to/board.log --compare minimal handoff
```
