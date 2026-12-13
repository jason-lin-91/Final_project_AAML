# GEMM 韌體離線驗證

本機可同時準備兩份帶診斷功能的 source tree，並用相同五筆公開輸入檢查結果。這些指令不連線、不燒錄，也不修改目前 checkout 的原始碼。[原版板測](REPORT.md)仍是實際量測基準。

已在 Mac 跑過 [all 的純 C++ 計算路徑](evidence/mock-board-host/all/build.log)和 [sprint 的原生運算及單一輸出擷取](evidence/mock-board-host/sprint/build.log)。兩組的原版與候選均通過 5/5，每輪 1,790 筆輸出雜湊和 metadata 與 PC 基準均吻合。保留 [all 建置來源](evidence/mock-board-host/all/manifest.json)、[sprint 建置來源](evidence/mock-board-host/sprint/manifest.json)及相同目錄下的兩份原始輸出。另用紀錄副本做[七項合成負測](evidence/mock-board-host/negative.log)，包含更改 sample 0、op 0 的第 499 號 byte，以及兩輪相同但 PC 參考值遭改動的情形。七項均按預期回傳非零。

第四輪增加 [handoff 純 C++ 診斷](evidence/guard/scalar/recheck.log)。建議比對時指定預期 `--config`。每筆須有一列完整派工，啟用時有 50 個 FC、16 個 BMM、有效工作量與相符的功能計數，off 時全為零。歷史版與新版的 planner 計數規則不同，舊設定兼容兩者，handoff 固定為 178。漏列、重複、偽裝成啟用、PC 參考不合等均拒絕，通過所有條件才輸出整體 PASS。[回歸測試](board_guard_test.py) · [結果](evidence/guard/mock-unit/board.log)

## 先在 Mac 驗證診斷程式

在 repo 根目錄執行以下指令。預設讀取 [PC 參考值](evidence/mock-pc/reference.csv)，也可以用 `--pc 路徑` 指定另一份完整的公開五筆紀錄。

```sh
python3 tools/gemm/board_smoke.py --config handoff --scalar --out Platform/build/host-handoff
python3 tools/gemm/board_smoke.py --config all --scalar --out Platform/build/host-all
python3 tools/gemm/board_smoke.py --config sprint --dump 0 0 --out Platform/build/host-sprint
```

[board_smoke.py](board_smoke.py) 在暫存樹執行課程的 `make config prepare-src`，從 `make -n link-binary` 檢查 app 和 TFLM 是否都套用編譯開關，再用 host compiler 編譯診斷用 runner、原 checker、TFLM 與相應 driver。Host 使用檔案載入原模型，略過 UART menu 和 RISC-V 啟動碼。`--scalar` 強制 mock 使用可攜式 C++ 算術。[原有 perf.h](../../Platform/sw/app/perf.h) 在非 RISC-V 上回傳 0 cycles。這項測試無法驗證 RISC-V 編譯、連結、UART 傳輸或板上行為。

## 產生兩份新的診斷樹

```sh
python3 tools/gemm/board_suite.py stage --config sprint
```

[board_suite.py](board_suite.py) 會印出 `Platform/build/gemm-board/stage-…` 下的新目錄，內含 `manifest.json` 和兩份獨立樹。需要保留各自的 `Platform/sw/project.mk`，其中模型、profile、arena、軟體 CFU 和兩處 C++ 編譯參數都已指定。兩份樹使用相同的課程 Makefile、選單和計數器。原始 checkout 的 `tflite-micro/` 與 `Platform/` 原始碼都保持不變。

- `reference/` 用 `git archive` 取出原版 `5ace82fd26a976fe0d868329087c823f4afa19cc`，僅在暫存樹加診斷。baseline 的開關欄位以 0 表示未啟用，未編入 mock。
- `candidate/` 以同一份來源為底，只疊入腳本 `OVERLAY` 列出的 GEMM 檔案。每份 manifest 記錄各檔 SHA-256、overlay HEAD、未提交狀態、編譯開關和同組識別碼。若有未提交修改，HEAD 不足以辨識實際輸入，須核對各檔 SHA-256。
- 可選 `all`（預設）、`all8`、`balanced`、`sprint`、`sparse`、`reduce32`、`reduce64`、`portable`、`handoff` 或 `off`。後續 [reduce64 的可攜版驗證](evidence/fast/scalar/build.log)已在 Mac 上以純 C++ 跑過，另有 [單工測試與額外開關](FAST.md)。每種設定均用 [build_config()](../../Platform/sw/app/gemm_driver.cc) 的編譯開關，於建立 interpreter 前套用。`off` 保留 mock 程式碼並停用派工。

## 比較完整紀錄

兩份板上紀錄都取得後，用同一組樹各跑一次完整五筆的 UART log 進行比較。若使用本機的兩份 smoke log，額外指定 `--host`。工具會拒絕把 host 紀錄當成 RISC-V 紀錄。

```sh
python3 tools/gemm/board_suite.py compare --config sprint reference.log candidate.log
python3 tools/gemm/board_suite.py compare --config handoff --host Platform/build/host-handoff/reference.log Platform/build/host-handoff/candidate.log
python3 tools/gemm/board_suite.py compare --host Platform/build/host-sprint/reference.log Platform/build/host-sprint/candidate.log
```

[board_trace.cc](board_trace.cc) 在每個 operator 完成後、暫存記憶體重用前，對輸出原始 bytes 做 FNV-1a 32-bit 雜湊。每筆 `GEMM_OP` 依序列出 sample、op、tensor id、dtype、輸出長度、雜湊與 kernel cycles。每筆樣本離開 Invoke 後才印出紀錄。每個 op 的計數包住 `registration->invoke`。整體 Invoke 仍含雜湊與診斷成本，且 mock 用 CPU 執行，不能用作 NPU 加速倍率。

比對器檢查兩輪課程 checker、每輪 5 × 358 筆紀錄、兩輪相互之間及各自與 PC 的 metadata 與雜湊。跨平台差異會另列第一個位置，任何一項不合即回傳非零。32-bit 雜湊有碰撞可能，完整逐 byte 比對仍以 [PC suite](pc_suite.py) 為準。

若板上原版與候選首個差異是 sample 0、op 12，可以用 `stage --config sprint --dump 0 12` 重新準備兩份對應樹，保留實際使用的 config。指定輸出會在被覆蓋前複製，稍後以 `GEMM_DATA` 印出。比較新紀錄會再檢查長度、雜湊和實際內容，回報首個不同的 byte offset 與兩個十六進位值。遇到板上專屬差異，保留原始 log，遵守 [AGENTS.md](../../AGENTS.md) 的停止條件。

## 第五輪驗收

`minimal` 是第一次 L2 對接，`handoff` 是第二步。正式原版 runner 的 host 驗收使用 [native_flow.py](native_flow.py) 搭配 [minimal.mk](minimal.mk)，不修改 runner 與 MicroGraph。以下診斷樹另外插入觀測，僅供驗證。

compare 預設讀取候選 log 旁的 manifest.json，可用 `--manifest 路徑`。請保留產生時的來源 commit。工具核對乾淨 overlay、兩份 log、開關、pair ID、Git 來源雜湊。前三輪歷史資料若有 dirty 或缺件，現在會拒絕。這些檢查不提供硬體執行證明。

`--config planned` 限明確選用的診斷樹。在 handoff 上加不複製的少算表。參考版仍核對完整 hash，候選只對已證實有效的前綴算 hash，metadata 仍全比。預期跳過與部分計算由 [量化及下游證明](live_table.py) 推得。需要重查被遮住的內容時，改用全算模式擷取 dump。
