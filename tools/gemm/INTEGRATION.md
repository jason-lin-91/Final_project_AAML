# AAML 期末 GEMM 複審回報 · 2026-12-13

**最適合交給組員的第一步是 minimal。** 用原版 runner 與 MicroGraph 的主機建置，連跑兩輪五筆都通過，每筆 50 FC、16 BMM、1,545 道 L2 命令。六組少算測試也通過，但仍限固定模型的軟體驗證。[實際派工與逐 op 紀錄](evidence/integration/native-final/observed.log) · [測試總表](evidence/integration/pc/summary.csv)

工作分支 `codex/gemm-mock-driver`，參考 `5ace82f`，審查對象 `9c7c491`。分別在 `887b0b4` 修生命週期與 minimal、`e610b73` 改命令格式、`5989a44` 加少算證明與測試、`ab11927` 加來源驗證、`6b6f541` 收錄複測和成本工具。[原始輸入 SHA](baseline_inputs.sha256)與[核對結果](evidence/integration/before/inputs.log)吻合。只在本機做軟體工作，未動 main、RTL、模型、golden、checker、官方流程或 tflite-micro，未 push、merge、上板或交由外部服務審查。

**加速版板上 Invoke 倍率待量。** 歷史原版有[五筆合計 263,304,313,514 cycles](REPORT.md#L53)。還缺相同板子、時脈、輸入與計時界線的候選 5/5、五筆 Invoke 總 cycles 和硬體派工證據。到時以原版總數除以候選總數。本文沒有把 MAC、主機 op 加總、診斷韌體或成本估算換成板上倍率。

## 1　正式流程的啟動與第二筆失敗

**同意並已修。** [舊版呼叫點和 Makefile](evidence/integration/before/callers.log)顯示正式 app 缺少配置與重設。在乾淨舊版 harness 只讓第一筆呼叫 begin_sample，第一筆 358 op 正確，第二筆停在 `GEMM_ERROR driver sample=0 op=17 FC index`，計數仍屬前一筆。[完整重編重現](evidence/integration/before/replay-clean.log.gz) · [原始錯誤](evidence/integration/before/only-first-reset.log.gz)

**保留一個條件。** [官方 Makefile](../../Platform/sw/Makefile#L9)預設 MODEL_FILE、MODEL_PROFILE 都空白。乾淨 clone 若沒有注入模型，不能斷言一定連原版推論都會跑。模型已選定且缺少初始化時，舊版才有靜默走原路徑的風險。這輪保持預設全關。要選用軟體驗收，讓乾淨測試副本的 `Platform/sw/project.mk` 採 [minimal.mk](minimal.mk)，同時傳開關給 app 與 TFLM。沒有把忽略的本機設定當成提交後自動啟用的保證。

[FC Init、Prepare、Eval](../../Platform/sw/tflm_patches/tensorflow/lite/micro/kernels/fully_connected.cc)和 [BMM](../../Platform/sw/tflm_patches/tensorflow/lite/micro/kernels/batch_matmul.cc)自行管理身分。Init 載入編譯設定，Prepare 用 [node_index](../../Platform/sw/app/gemm_node.h) 記錄 op，FC 再存 layer。Eval 傳回節點資料，[首個 FC 重設、最後一個 FC 結算](../../Platform/sw/app/gemm_driver.cc#L515)。不再以累加的 c.fc 選權重。仍限單一 interpreter、單一 subgraph 與目前圖順序。

[原版流程驗收](native_flow.py)在隔離目錄跑 make config、prepare-src，取實際編譯旗標。用主機啟動程式替代開機和選單，原版 runner 與 MicroGraph 和 5ace82f 逐檔相符。[來源與各執行檔 SHA](evidence/integration/native-final/manifest.json) · [完整結果](evidence/integration/native-final/build.log)

| 主機版本 | 同一程序連跑兩輪，每輪五筆 | 能直接驗證的範圍 |
|---|---|---|
| [plain](evidence/integration/native-final/plain.log) | 5/5、5/5 | 無觀測介面，檢查每輪最後一筆 1,545 道 tile 命令 |
| [counters](evidence/integration/native-final/counters.log) | 5/5、5/5 | 十筆逐筆派工、命令與完整工作量 |
| [observed](evidence/integration/native-final/observed.log) | 5/5、5/5 | 共 3,580 個輸出逐 byte 相同，逐筆 50 FC、16 BMM。觀測器包裝 resolver，沒有介入配置或重設 |
| [off](evidence/integration/native-final/off.log) | 5/5、5/5 | 預設全關，3,580 個輸出逐 byte 相同，無 mock 派工紀錄 |

## 2　分兩步接 RTL

**同意並已修。** 舊 handoff 同時做 fold、查表、FFN2 壓欄、相同列去重和常數欄補償。只開 fold 是把 FC 固定的輸入零點補償預先加進 bias，矩陣尺寸不隨輸入改變。[minimal](../../Platform/sw/app/gemm_driver.cc#L410)固定 L2、tile 64、B 為 N×K，CPU 做 bias 和量化，其餘關閉。[25 筆 × 358 個 op](evidence/integration/pc/minimal.log)全部逐 byte 相同，每筆 1,545 道、3,273,991,168 MAC，無預載與動態省略。這證明主機給出的計數固定，RTL 容量與時序待確認。

[交接順序](TEAM_HANDOFF.md)為 minimal 對齊 D 和 Y，才測 handoff。少算表另開驗收，先用全算、再比部分表。當前未整合組員的實作。

## 3　固定命令格式與同步責任

**同意並已修軟體端。** 舊 Job 的指標、bool、執行期 funct7 都不能當作固定格式。[Wire v1](../../Platform/sw/app/gemm_wire.h)採 24 個 little-endian 的 32-bit 欄位，96 bytes，編譯時查每個 offset。軟體暫用 funct3=7、funct7=0，rs1 是當次表的代號、rs2 是長度。L1/L2/L3、載入 A、載入權重均由 [encode → submit_wire → dispatch](../../Platform/sw/app/gemm_mock.cc#L793) 傳送，執行端只由描述表還原工作。完整主機指標與容量另綁定，不截成 32 bits。L2 的 dst stride 以 byte 表示。

[原生、scalar、ASan+UBSan](evidence/integration/wire/host.log)各驗算 528 組含尾端與 stride 的案例、31 個非法描述或綁定，Python 獨立核對 [8 筆命令的每個 byte、資料與結果](evidence/integration/wire/wire.json)。[格式表](WIRE.md)及[組員清單](TEAM_HANDOFF.md)列出未決處。保留真 CFU 下的編譯阻擋。publish/acquire 仍是軟體所有權檢查，沒有實際 clean、invalidate 或硬體完成保證。

## 4　少算表與有效輸出

**同意並已修。** [Plan](../../Platform/sw/app/gemm_driver.h)預設仍要求有效保存區。明確指定 discard=true 才能不複製，須為空指標、零長度，且 op 和列範圍符合[已證明的表](../../Platform/sw/app/gemm_plan.h)。不合法請求回到全算。[哨兵與錯誤合約](evidence/integration/unit/driver-final.log)確認被略過位置沒有寫入。舊的全算 callback 仍有獨立對照。

**六層在本模型可證明。** [證明程式](proof/proof.cc#L91)從隔離的原版 Prepare 取得量化參數，核對 scalar RHS 為固定 int8 127，再以原版 BroadcastMul4DSlow 枚舉可能的 256 個 BMM 輸出。這是離線證明，沒有在正式 Prepare 裡跑枚舉。每層 MUL 前七個 op 的消費者都只在該鏈上。六個 MUL 照常執行及全比，無論前一個 byte 為何都輸出 127。[各層參數](evidence/integration/proof/proof.log) · [2,048 個值](evidence/integration/proof/lut.csv)

| 0 起算 MUL op | 結論 | 允許的動作 |
|---|---|---|
| 24、108、150、234、276、318 | 全域 int8 輸入均得到 127 | 每層跳過兩個 FC 與一個 BMM1 的 8 個 head |
| 66、192 | 常數假設不成立。第一筆公開輸出已分別有 125/126/127 及 126/127 [反例](evidence/integration/proof/trace_check.log) | 全算全比 |

**不同意原審查的 Q、K 標籤順序。** 以 attention 的 Q·Kᵀ 命名，[圖的左右輸入](proof/proof.cc#L99)與 adj_x=false、adj_y=true 表示 20+42L 送到左側 Q，17+42L 送到右側 K。跳過的兩個 op 集合相同。

最後一層 [op 353 切片只取 0 至 511](proof/proof.cc#L137)，回查 op 328 至 352 的 consumer、列軸和 reduction 後，328、340、341 只算 row 0。每個 op 的 type、大小及身分仍檢查。完整表每筆 291 個全比、42 個略過內容、25 個只比有效前綴，共核對 17,582,669 / 21,907,421 bytes。353 至 357 全比。[逐 op 範圍](evidence/integration/proof/mask.csv) · [公開輸入前綴雜湊](evidence/integration/proof/prefix.csv)

[6 組 × 5 種完整模型測試](evidence/integration/plans.log)全部通過。每組 handoff、fast64、fastall、all、mix、wide 都跑 5 筆公開及 20 筆固定 seed 合成輸入，每筆 358 個 op。只有公開五筆有課程 golden。以下 skip 是按 FC 或 BMM head 計數，六層 × (2+8) = 60。partial 是只算首列的 FC 數。

| 後綴 | 略過列來源 | 每筆 skip / partial | 每筆比對 bytes |
|---|---|---:|---:|
| _exact | 測試限定，讀當筆原版輸出，禁用於效能或提交 | 60 / 3 | 21,907,421 |
| _poison | 寫 0x33，另查確實寫入 | 60 / 3 | 17,582,669 |
| _dead | 兩種規則同開，不複製 | 60 / 3 | 17,582,669 |
| _qk | 只省六層 Q、K、BMM1，不複製 | 60 / 0 | 18,853,421 |
| _cls | 只省最後一層其餘列，不複製 | 0 / 3 | 20,636,669 |

[12 次單 byte 反測](evidence/integration/unit/live-bytes.log)中，op 328 byte 511 出錯會被攔下，512 在 _dead 才進入可忽略區，在 _qk 仍會被抓。另有 14 組全比對照與 4 個故障，shift、bias、tail 預期 exit 3，missing publish 預期 exit 4。[派工驗算](verify_plans.py)逐筆確認 _exact、_poison 和 _dead 的運算相同，後者每筆少複製 1,898,928 bytes，讀寫帳合計減 3,797,856 bytes。模型、參數或 graph 改動時舊證明失效，必須重建。

[診斷用 planned](evidence/integration/planned/build.log)在 handoff 上開不複製，由 [LUT、遮罩與表](live_table.py)推算預期計數。兩邊 checker 5/5，原版完整、候選有效前綴各 1,790 筆雜湊與 metadata 一致。這是獨立的純 C++ 主機診斷樹，含暫存插樁，與第 1 項分開。32-bit hash 有碰撞可能，逐 byte 證據取自主機套件。

## 5　版本、錯誤處理與 graph 依賴

- **版本漏洞同意並已修。** 舊工具對 [dirty 和替換 SHA 都印 PASS](evidence/integration/before/identity.log)。[新比較器](manifest_guard.py)要求兩邊的標頭、乾淨 overlay、manifest、重算的 pair ID、Git 版本及逐檔 SHA 對上。planned 還須核對證明的 SHA。原始 [reference](evidence/integration/planned/reference.log)、[candidate](evidence/integration/planned/candidate.log) 和 [manifest](evidence/integration/planned/manifest.json) 可重驗。[9 個版本測試](evidence/integration/unit/manifest.log)、[9 個診斷測試](evidence/integration/unit/board.log)和[實際 log 六個負測](evidence/integration/planned/verify.log)均通過。缺 manifest、dirty、換 SHA、竄改 skip、partial 或有效 hash 都回傳 1。這能防誤配，無法認證實體硬體或防整包蓄意偽造。
- **真硬體缺乏 timeout 回退，同意，已按要求寫方案。** 不同意「所有 check 都 trap」的字面說法。[host 會 exit(4)，RISC-V 才 trap](../../Platform/sw/app/gemm_driver.cc#L47)，[不合法 Plan 會回全算](evidence/integration/unit/driver-final.log)。真裝置的逾時或錯誤碼尚未實作。[處置方案](TEAM_HANDOFF.md#真硬體錯誤處理提案尚未實作)區分送出前直接回原版、送出後隔離目的區、等待取消及 AXI 排空、確認靜止後整個 op 或整次推論重算。阻塞指令需硬體 watchdog 或改成非阻塞。超時門檻待量。
- **模型相依同意，已列表。** [完整清單](TEAM_HANDOFF.md#組員改-graph-時會失效的部分)含 358 op、50 FC、16 BMM、8 heads、125 列、512/2048、每筆 3,273,991,168 MAC、BMM 兩種形狀、QKV 順序、projection、最後三層 FFN1、FFN2 相鄰關係、fold 欄數、少算 op 和切片。改圖先關掉受影響功能，重產基準、表、容量與計數。

**先前 REVIEW 七項。** 同意在所覆蓋的條件下未見回歸。對照 [第四輪紀錄](GUARD.md)與本輪測試，逐項檢查了 L2 排列與回傳、全算 planner 等價、派工漏驗、計時執行檔 SHA、向量路徑回退、量化溢位、待 acquire 的 tap。證據分別見 [minimal](evidence/integration/pc/minimal.log)、[計數與全算](evidence/integration/plans.log)、[派工](evidence/integration/unit/board.log)、[計時和路徑五項](evidence/integration/unit/bench.log)、[工作量三項](evidence/integration/unit/account.log)、[driver](evidence/integration/unit/driver-final.log)和 [mock](evidence/integration/wire/host.log)。未找到反例的範圍限上述條件。

## 效能判讀與外部結果重現

**停止主機內圈調校。** 取 9c7c491 封存的 [Mac NEON 原始資料](evidence/guard/planner/raw.txt.gz)重算 52 次程序，含 4 次暖身。12 輪五筆中位數，pure → wide 的 **FC+BMM op 時間 1,054.97 → 94.54 ms，11.16×。同批全部 op 加總 1,364.28 → 408.80 ms，3.34×。兩者均非 Invoke。** [逐欄複算](evidence/integration/before/timing.log)與 [summary.csv](evidence/guard/planner/summary.csv)完全相符。這是舊版 Apple Clang 17 的測量，不能套到新命令格式。

**舊版獨立驗算結果。** 在這台 Mac 啟動 Docker Desktop 並下載 linux/arm64 gcc:11，容器用 `--rm --network none`，不掛載整個 repo。[原始碼封存 SHA](evidence/integration/scalar/linux/inputs.sha256) · [環境與設定](evidence/integration/scalar/linux/setup.json) · [執行紀錄](evidence/integration/scalar/linux/check.log)

- **同意正確性結果，條件有差異。** Linux arm64 GCC 11.5.0 的 [15 組純 C++](evidence/integration/scalar/linux/scalar25.csv)和[5 組 dotprod](evidence/integration/scalar/linux/neon25.csv)各 25 筆 × 358 op 全比成功，兩個 reference 清單相同。審查未列純 C++ 全部名稱，本次選 pure、off、int8、tile、handoff、fast64、fastall、wide、mix、portable、all、chain、lanes、resident、stream。dotprod 組為 wide、fast64、mix、portable、all。這次以 `-march=armv8.2-a+dotprod` 重編該套件，未侷限 driver/mock。wide 實際 lane_jobs 每筆 896，scalar 為 0。[核對](scalar/recheck.py) · [結果](evidence/integration/scalar/linux/recheck.log)
- [L3 測試](scalar/l3.cc)對原版量化邏輯，Linux 和 Mac 各自測 scalar 與 NEON，每條路徑 300,000 jobs、1,920,000 個值，0 mismatch。另在改完 Wire 的 Mac 各重跑一次，全過。[Linux](evidence/integration/scalar/linux/l3.log) · [Mac](evidence/integration/scalar/mac/l3.log) · [改版後](evidence/integration/unit/l3-wire.log)
- **部分同意約 3.5×。** 確認純 C++ 基本 mock 已有同量級差異，未重現精確 3.5×。關閉派工的 off 接近 pure。啟動基本 mock、保留 tile 32、關閉其餘技巧時，Linux 的 tile 和 int8 分別為 3.68× 和 3.95×。pure 是忠實的課程原版對照，作為評估進階優化的唯一基準偏弱。應另比同層級基本 mock。原審查的旗標、設定、原始輪次與計時界線未提供，不能把差異完全歸因於編譯器。

兩種環境都跑 `-O3 -DGM_SCALAR_ONLY=1`，停用手寫 NEON，編譯器仍可能自動向量化。每組暖身一次、平衡次序各 4 輪、每次 5 筆，新程序執行。下表為中位數和 pure 除以該設定。[Linux 原始](evidence/integration/scalar/linux/raw.tar.gz)與[統計](evidence/integration/scalar/linux/summary.csv) · [Mac 原始](evidence/integration/scalar/mac/raw.tar.gz)與[統計](evidence/integration/scalar/mac/summary.csv)

| 9c7c491 設定 | Linux FC+BMM ms | Linux FC+BMM | Linux 全 op | Mac FC+BMM ms | Mac FC+BMM |
|---|---:|---:|---:|---:|---:|
| pure 原始 kernel | 2,205.71 | 1.00× | 1.00× | 1,788.31 | 1.00× |
| off 不派工 | 2,190.80 | 1.01× | 1.01× | 1,628.35 | 1.10× |
| tile 基本 L2 | 599.49 | 3.68× | 2.61× | 1,138.64 | 1.57× |
| int8 基本 L3 | 558.47 | 3.95× | 2.72× | 1,090.40 | 1.64× |

## 下一步值得量什麼

以下為[公開五筆工作量](evidence/integration/plans.csv)，MAC 含 CPU 補償。完整密集計算為 16,369,955,840 MAC。**handoff_dead 比 handoff 少 26.66% MAC，命令少 29.54%。** 對密集計算少 50.29% MAC。mix_dead 的 MAC 最少，但依賴更多功能，且命令數高於 handoff_dead。這些是工作量差額。

| 軟體方案 | MAC | 命令 | 邏輯寫回 bytes |
|---|---:|---:|---:|
| handoff | 11,096,170,880 | 7,176 | 104,864,552 |
| handoff_qk | 8,890,090,880 | 5,256 | 74,504,552 |
| handoff_cls | 10,344,386,432 | 6,976 | 98,515,752 |
| handoff_dead | 8,138,306,432 | 5,056 | 68,155,752 |
| mix_dead | 7,131,507,584 | 7,086 | 17,038,938 |

**CPU 實驗已備妥，依指示未執行。** [獨立測試程式](cost/probe.cc)、[分析器](cost/model.py)與[操作計畫](cost/README.md)涵蓋每輸出量化、搬移壓縮、列雜湊掃描、memcpy、每道軟體命令固定開銷。命令細分 L2、L3、load，九輪扣空迴圈取中位數。只做[主機靜態檢查](cost/static-check.log)及既有紀錄的模型試讀。未交叉編譯、連結或執行探針。五類單位成本、硬體等待、cache、完整 cycles 和倍率全待量。

另跑 [7 組相同條件的主機對照](evidence/integration/profiles/build.log)，每組 5 × 358 op 全比。[五筆原始計數與待量欄位](evidence/integration/profiles/cost.csv) · [成對差額](evidence/integration/profiles/cost.log) · [11 組試讀](evidence/integration/cost.csv)

| 開關 | 五筆省下 | 新增成本或缺件 | 取捨條件 |
|---|---|---|---|
| minimal L2 → L3 | 30,602,570 次 CPU 量化、91,807,710 寫回 bytes | bias 多讀 1,484,840 bytes，RTL 量化、命令與等待差額待量 | 省下的 CPU 與傳輸 cycles 大於新增成本 |
| 全算表 → FFN2 壓欄 | 3,739,209,216 裝置 MAC | 63,961,138 pack bytes，命令總數相同 | 硬體能利用縮短的 K，省下的計算和搬移時間要大於掃描、打包與同步 |
| 壓欄 → 再去重 | 1,297,486,464 裝置 MAC、549 命令 | 23,740,224 probe bytes、9,820,544 copy bytes、額外 1,410,536 pack bytes | 比較去重後完整成本，須包含雜湊、比對、還原與殘塊 |
| 去重 → handoff | 239,101,952 裝置 MAC | 2,012,672 CPU 補償 MAC 與更多掃描、打包 | 需另量 CPU 補償與傳輸，五項成本不足以直接判勝 |

五項 CPU 估算為「各種單位成本 × 對應次數」加總。這是部分成本。描述表測試在軟體指令邊界返回，並未測硬體延遲。邏輯 byte 不等同 AXI 實際流量。若硬體固定跑滿 tile 或多項成本互相重疊，應以同板整段相同工作量的實測決定。

## 重跑與複核

在 repo 根目錄使用完整 Git 歷史、Python 3.9+、Bash、make、Clang C++17 與 ASan/UBSan。建議使用乾淨的同一分支。PC suite、負測和成本對照依次跑，避免同時改寫共用編譯快取。這輪按階段執行，下列 [run_integration.sh](run_integration.sh) 串起相同階段，另做過 Bash 語法檢查。腳本不會執行板上探針。

```bash
# 一次重跑第 1 至 5 項本機驗收，輸出新目錄
bash tools/gemm/run_integration.sh

# 不編譯，重算已保存的原始證據
python3 -B tools/gemm/verify_review.py

# 從乾淨 commit 重新封裝並於空目錄測試，目的地必須不存在
python3 -B tools/gemm/package_review.py --out "../review-$(date +%Y%m%dT%H%M%S)"
```

也可分項執行。下方的 R 是同一個全新目錄。若只驗一部分，先備好該步需要的上一段輸出。

```bash
T=tools/gemm
E=$T/evidence/integration
mkdir -p Platform/build
R=$(mktemp -d "$PWD/Platform/build/gemm-review.XXXXXX")
shasum -a 256 -c "$T/baseline_inputs.sha256"
# 1 舊版反例及新版正式流程，先產生本輪全比 trace 供 1、2、4 共用
python3 -B "$T/replay_9c7c491.py"
C=$(PYTHONPATH=$T python3 -B -c 'from verify_plans import RUN;print(",".join(RUN))')
python3 -B "$T/pc_suite.py" --out "$R/pc" --cases 25 --configs "$C" --jobs 4 --parallel 3
python3 -B "$T/native_flow.py" --pc "$R/pc" --out "$R/native" --jobs 3
# 2、4 逐筆核對 minimal、全算及少算，故障測試須在下面重新編譯前做
python3 -B "$T/verify_plans.py" "$R"
python3 -B "$T/plan_negative.py" "$R/pc"
# 3 介面、計算、同步與位移，重跑當前版本 L3
bash "$T/run_mock_tests.sh" "$R/wire"
bash "$T/run_driver_tests.sh"
mkdir "$R/current"
ln -s "$PWD" "$R/current/src"
bash "$T/scalar/l3.sh" "$R/current"
# 4 由原始模型重建 Prepare 證明與離線診斷紀錄
bash "$T/proof/proof.sh" "$R/proof"
for f in lut mask prefix; do cmp "$R/proof/$f.csv" "$E/proof/$f.csv"; done
python3 -B "$T/board_smoke.py" --config planned --scalar --jobs 3 --out "$R/planned"
python3 -B "$T/verify_planned.py" "$R/planned"
# 5 來源、回退與派工負測
for f in manifest board_guard account_guard bench_guard; do python3 -B "$T/${f}_test.py" -v; done
python3 -B "$T/board_suite.py" compare --config planned --host "$E/planned/reference.log" "$E/planned/candidate.log"
# 只比較工作量，沒有執行探針
python3 -B "$T/compare_profiles.py" "$R/profiles"
python3 -B "$T/cost/model.py" --pc "$R/profiles" --profiles minimal,minimal_l3,minimal_plan,minimal_sparse,minimal_unique,handoff,handoff_l3 --compare minimal minimal_l3 --compare handoff handoff_l3
```

舊版主機計時與正確性重跑獨立於以上步驟。前 3 行只讀已有紀錄。後續若要重新量，主機保持空閒，Linux 步驟需已備妥本機 Docker 的 linux/arm64 gcc:11，且 Platform/build/claude-timing/linux 尚未存在。請用新 checkout 保留原始資料。

```bash
python3 -B tools/gemm/recheck_planner.py tools/gemm/evidence/guard
python3 -B tools/gemm/scalar/recheck.py tools/gemm/evidence/integration/scalar/linux
python3 -B tools/gemm/scalar/recheck.py tools/gemm/evidence/integration/scalar/mac

S=tools/gemm/scalar
D=Platform/build/claude-timing
mkdir -p "$D"
bash "$S/build.sh" "$D/mac"
bash "$S/l3.sh" "$D/mac"
python3 -B "$S/measure.py" "$D/mac" | tee "$D/mac/timing.log"
bash "$S/linux.sh" prepare
bash "$S/linux.sh" check
bash "$S/linux.sh" time
for env in mac linux; do
  python3 -B "$S/collect.py" "$D/$env" "$D/evidence/$env"
  python3 -B "$S/recheck.py" "$D/evidence/$env"
done
```

**原始錯誤與限制。** [driver 測試](evidence/integration/unit/driver-fixture-first.log)最初沿用只接受 sample 9 的 fixture，[配對工具](evidence/integration/unit/profile-compile-first.log.gz)曾用到與 FILE 相同的變數名，[診斷負測](evidence/integration/unit/diagnostic-first.log)最初改到 tensor 328 而非 op 328，[離線複核](evidence/integration/unit/offline-first.log)首次讀錯 cost.csv 路徑。各自修正後已重跑通過，[最後核對](evidence/integration/offline.log)可重現。沒有因連續三次修正失敗而跳過的項目。診斷 manifest 綁 `ab11927`，原版 runner 最後驗收綁 `5989a44`，離線程式重查兩份所用檔案 SHA 與交付版本一致。請以 native-final 和 pc 為準，native 和 step2 是較早的階段紀錄。

**複核包。** [打包程式](package_review.py)從 Git 讀取已提交檔案，包內含 [複審提示](CLAUDE_REVIEW.md)、新舊程式、變更 patch、原始 log、計數、壓縮的執行紀錄與 SHA 清單。解壓後跑 `python3 -B tools/gemm/verify_review.py`，標準函式庫即可，不需另外找 log。可還原量測和派工的計算，無法只靠 log 重新證明每個輸出 byte。重建推論需要原 repo 的模型、測資與完整工具鏈，Git 來源檢驗亦需原歷史。原始 log 含本機路徑，未對外傳送。

## 需要決定的選項

A 為建議的起點，未替團隊定案。所有硬體選項先對同一組 [FC 與 BMM 向量](evidence/integration/wire/wire.json)驗 D，再驗 Y。

| 決定者與問題 | A 的好處與代價 | B 的好處與代價 |
|---|---|---|
| 你和 TA，如何注入模型與開關？ | TA 提供 project.mk，維持全關預設。要確認評測端確實載入 | 經 TA 同意後採可提交的預設配置，乾淨 clone 可重現。需另審提交規則並重驗 |
| 你和少算表組員，何時使用 discard？ | 先保留作獨立驗收，等圖凍結並確認允許省略中間輸出。短期先用全算 | 確認規則後整合本版證明，省去無效運算。每次改圖要重新證明，失效時須停用 |
| NPU 組員，指令編碼？ | 先採 96-byte v1 同步命令，可直接用測試向量。須保留指令編號與解碼資源 | 沿用組員既有命令，RTL 修改少。driver 要轉接與重驗欄位 |
| NPU 組員，容量與 K？ | 64×64，硬體內部走完整 K，命令少。需支援尾塊與內部累加 | 縮小 tile 或軟體分 K，容量壓力低。命令變多，需定義跨塊累加 |
| NPU 組員，done 與超時？ | 等所有寫入回應後 done 加硬體 watchdog，CPU 邏輯簡單。硬體要能取消並排空 | 非阻塞提交和狀態查詢，CPU 可設期限。要管理序號、等待與錯誤回收 |
| NPU 組員，D 的格式？ | L2 緊密 signed int32，stride=4N，易逐項核對。寫回較多且 CPU 量化 | L3 回 int8，減少寫回。硬體須實作 bias、位移、捨入與飽和 |
| driver 和 NPU，誰扣零點？ | FC 由軟體 fold，硬體一律依命令扣，BMM 兩側照扣。要防重複補償 | 全用原始零點，較容易與公式核對。增加硬體零點運算或需額外補償 |
| driver 和 NPU，cache 誰負責？ | CPU 配獨占緩衝、clean、fence、完成後 invalidate。相容性高但有搬移與同步成本 | 若平台支援一致性或非快取區，可減少手動同步。須另證明可見性、可用容量與吞吐 |
