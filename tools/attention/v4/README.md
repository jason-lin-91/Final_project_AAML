# 正規化加速與 A 暫存擴充

**預設版五筆合計 21.147293 秒，官方 checker 5/5。** 2026-12-18，labpc2，Arty A7，測試來源 `729ca0c34ab1ccee206fbec2db7e36793041315c`。按五次 Invoke 累計 cycles 除以 65,000,000 計，平均每筆 4.229459 秒。相對 30 秒目標少 8.853 秒，比 [baf9cfa 乾淨基準](../profile/README.md)少 21.312 秒，耗時下降 50.19%。最終提交只追加測試、文件和證據，程式碼和硬體維持實測版本。

## 五筆公開測資

[逐筆輸出與雜湊](../evidence/v4/result.txt)。下表的對照組都使用同一份已擴容的 bitstream，差異在韌體。舊 64 KiB 數字取自之前的板測。

| 組別 | 五筆 cycles | 五筆秒數 | 比上一列少 | 官方 checker |
|---|---:|---:|---:|---|
| 舊 64 KiB，原正規化 | 2,759,873,780 | 42.459597 | — | 5/5 |
| 新 256 KiB，原正規化 | 2,725,192,922 | 41.926045 | 0.534 秒 | 5/5 |
| 新 256 KiB，軟體查表 | 1,509,512,462 | 23.223269 | 18.703 秒 | 5/5 |
| 新 256 KiB，縮放查表與專用指令 | **1,374,574,018** | **21.147293** | **2.076 秒** | **5/5** |

最大差異來自把逐項運算換成查表。預設版保留每組係數的縮放表，在相同硬體上將其餘二元表換成專用指令，合計再省 8.94%。若組員需要保留板上記憶體，值得另測縮小 A 暫存搭配專用指令，這個組合的效能待量。

| 測資 | 預設版 Invoke cycles | 秒 | 檢查 |
|---|---:|---:|---|
| 0 | 274,982,465 | 4.230499 | PASS |
| 1 | 274,993,735 | 4.230673 | PASS |
| 2 | 274,867,586 | 4.228732 | PASS |
| 3 | 274,976,255 | 4.230404 | PASS |
| 4 | 274,753,977 | 4.226984 | PASS |

## 驗證範圍與限制

[官方程式](../../../Platform/sw/models/bert_stream_fe_profile.cc#L110)先比較誤差再列印。預設版十個輸出都與舊基準印至小數六位相同。測資 2 的第一個輸出 0.017034，golden 0.017033，通過官方 0.000100 容差。板端沒有逐 byte 追蹤。兩組對照韌體的分數列印都含 NUL。十行錯誤與先前 profiling 的相同，發生原因尚未查明，兩組無法從文字核對分數。 解碼器預設拒絕損壞的小數文字。只有開啟 `--allow-damaged-control-print` 且對照組的十行原文與已知錯誤雜湊完全一致，才採納官方 PASS 與整數計時，仍印出警告。沒有替換或還原分數。

佈線後 WNS +0.063 ns、WHS +0.010 ns、WPWS +0.206 ns。整機 34,088/63,400 LUT、37,533/126,800 FF、89/135 BRAM、91/240 DSP。相對 [NPU v1](../../../docs/npu_v1_design.md) 整機增加 50 個 BRAM、5 個 DSP。時序餘裕有限，合併或修改時需重做佈線。原始 block design 的 `BD 41-2383` 連接寬度警告在前版和本版各有兩次，沒有修改該部分。

- 三組均只跑一次五筆，沒有統計誤差區間、板端隱藏輸入或更換模型測試。先前 profiling 版的 41.869 秒沒有用作加速比基準。
- 對照組只關閉相關軟體功能，同一顆新 NPU 仍保留所有硬體。相對舊基準的差異還包含新的佈線和韌體配置。比較查表與專用指令時，兩版都查縮放表，後者把四張大表換成硬體計算。這份比較不能分辨每個微小操作，也不能把全部省時歸功於硬體。
- 硬體版的指令已透過韌體反組譯核對。兩個對照組均無這些指令。Mac 有逐段派工計數，板端只用正式流程，沒有額外硬體命令計數。
- 燒錄檔 SHA-256 為 `aeaa73b5323a1d06931bd407e03c4dc6fdf080c7ecbeddd4e70f3e0ff811b512`。原始 commit 和本機 HEAD 可用 `git diff --exit-code 729ca0c HEAD -- Platform tflite-micro` 核對。

## 做了哪些改動

- [NPU.v](../../../Platform/hw/srcs/NPU.v) 保留原矩陣指令 funct3=6、原加法和 AXI 介面。把 A 暫存從 64 增至 256 KiB，修正 [三個舊位址截取](../../../Platform/hw/srcs/npu_gemm_v1.v#L359)。[原本的驅動](../../../Platform/sw/app/npu_isa.h#L71)透過 CAP 自動分段。回縮層深度為 2048 時，125 列從 32+32+32+29 變成一次送完。前七層五筆少發 105 道命令，按每次讀取 512 × 2048 個 int8 權重推算，少請求 105 MiB。這是請求量推算，沒有板上 DRAM 流量計數。
- [正規化](../../../Platform/sw/project/attention_norm.cc)僅處理前七層每層兩段投影後的殘差及正規化。Prepare 先用真實參數列舉 256 種反標準差與每段不同的 gamma，產生逐組縮放表。沒有根據測資取樣或預存推論結果。純軟體版另建每段四張 256 × 256 的表，分別處理殘差加、訊號乘、偏移減、最後加，共 3.5 MiB。兩個新版本另各保留 14 × 64 KiB 的縮放表空間。
- 硬體版用[新的四個 int8 指令](../../../Platform/hw/srcs/npu_norm4.v)取代四張大表。加減的兩個輸入各自先依 TFLM 規則縮放，將兩張各 256 項的 int32 貢獻表送入 NPU。乘法先扣零點，再乘有號 9 位元。兩者都經過獨立的 [npu_requant](../../../Platform/hw/srcs/npu_requant.v) 管線，保留原本每一步雙重捨入與 int8 截斷。每段開始時重載一次參數，這部分算在 Invoke 內。每條指令取兩個 32 位元輸入，由低位至高位依次算四個結果，不發出 AXI 或快取命令。
- [軟體端](../../../Platform/sw/project/attention_packed.h)核對指令版本和參數範圍。不支援時使用原本逐元素運算，保留共同的係數查表。模型漂移則由原有的圖檢查回到原始核心。其他組員的通用算子、輸入正規化與評測流程都沒有動。

### 跟硬體組員整合

保留 funct3=5 給以下操作。合併其他指令前先核對編碼沒有衝突，若重編須同步更新 NPU.v、attention_packed.h 和測試。單一 CPU 序列呼叫。每一段都先配置所有模式，重置或切換任務後須完整重載。ID 只說明版本，不代表舊設定仍有效。

| funct7 | 功能 | 兩個輸入或回傳值 |
|---|---|---|
| 0 | 版本 | 回傳 0x4e340001 |
| 1 | 選模式並將寫入位置清零 | 模式 0 到 3、乘數 |
| 2 | 參數 | rs1 從低位依序放 shift、輸出零點、左輸入零點、右輸入零點，各 8 位 |
| 3 | 每次填一對輸入貢獻，位址自動加一 | 左值、右值，含減法負號。模式 0、2、3 各 256 對 |
| 8–11 | 四通道殘差加、訊號乘、偏移減、最後加 | rs1 與 rs2 各四個有號 byte。輸出同順序 |

## Mac 驗收

- [結果](../evidence/v4/mac.json)與[原始 log](../evidence/v4/mac.tar.gz)。保留官方參考、舊五項、查表、專用指令模擬四組，各兩輪五筆。每組另跑 25 筆 × 358 個節點，對照原版資料與 metadata。每個優化版本每筆核對 11,086,301 個使用中的位元組，含 5,633,000 個合併步驟的中間值。原有略過或僅取首列的區域不要求未使用內容相同。兩個新版本各檢查每筆 14 段均命中指定路徑、兩種填充值、模型變更回退、專案程式的 ASan 和 UBSan。
- [全部二元組合](../evidence/v4/pairs-all.log)每個版本 14 × 4 × 65,536 對。先用原始 TFLM 節點核對純量結果，再以相同參數核對查表和硬體軟體模型。[RTL 完整重播](packed/README.md)另經 NPU 頂層驗證 917,504 道四通道運算，3,670,016 個結果吻合，並檢查重置、完成訊號與既有指令。[暫存測試](cap/README.md)用深度 2048、125 列、13 欄檢查資料、保護區、4 KiB 邊界、分段和超量拒絕。主機整模測試使用 CPU 矩陣核心，RTL 驗證獨立進行。

從 repo 根目錄重跑，需保留 3e32491 的 Git 物件和 Icarus Verilog。

```bash
set -eo pipefail
p=tools/attention/v4
python3 -B -c 'import sys; sys.path.insert(0,"tools/attention"); from verify import check_inputs,kernels; check_inputs(); kernels(3)'
python3 -B "$p/mac_verify.py" --out "Platform/build/attention/recheck-$(date +%Y%m%d-%H%M%S)"
python3 -B "$p/pairs.py" --all
python3 -B "$p/packed/run.py" --vectors Platform/build/attention/v4-all/vectors.txt
python3 -B "$p/cap/run.py" --before
python3 -B "$p/cap/run.py"
```

## 上板與離線重驗

每組從未編譯過的獨立來源開始，依序執行。先確認板子沒有人使用並載入課程的 Vivado、RISC-V 環境。韌體參數改變後勿沿用別組的編譯物。進到 `Platform` 執行 `make prog` 並核對時序，再按下表選一條命令。看到 `main>` 只送一次 `t`。

| 組別 | 韌體命令 |
|---|---|
| 預設，縮放查表與四通道指令 | `make run` |
| 大暫存加 CPU 二元查表 | `make run ATTENTION_TABLE=1 ATTENTION_CFU=0` |
| 大暫存搭配舊版正規化 | `make run ATTENTION_TABLE=0 ATTENTION_CFU=0` |

實際建置用 labpc2 上既有乾淨 clone 的 baf9cfa Git 物件加上本機 729ca0c 的六個變更檔。本機及板端在編譯前核對全部 869 個來源檔 SHA-256。為縮短等候，另預先用 make sw_build 編譯。主版本前置合成與編譯同時進行，記憶體不足時暫緩部分編譯再續跑。兩份對照各自用 make prog 載入已核對雜湊的同一個燒錄檔，再由 make run 連結、傳送和呼叫官方選單。沒有執行 profile 插樁。三組均保留 `start.sh`、`menu.py`、原始 board.log 與編譯 log。[主版本封存](../evidence/v4/board.tar.gz)另含硬體時序和資源報告，[查表](../evidence/v4/table/board.tar.gz)與[暫存](../evidence/v4/cap/board.tar.gz)各自封存。以下指令僅離線重驗，需有原始 commit 729ca0c。

```bash
set -eo pipefail
E="$PWD/tools/attention/evidence/v4"
D="$(mktemp -d)"
gzip -dc tools/attention/evidence/profile/baseline.log.gz > "$D/baseline.log"
for r in . table cap; do
  mkdir -p "$D/$r"
  tar -xzf "$E/$r/board.tar.gz" -C "$D/$r"
  cp "$E/$r/board.sha256" "$D/$r/"
  (cd "$D/$r" && shasum -a 256 -c board.sha256)
done
python3 -B tools/attention/v4/check.py "$D" --allow-damaged-control-print | tee "$D/result.txt"
diff -u "$E/result.txt" "$D/result.txt"
```
