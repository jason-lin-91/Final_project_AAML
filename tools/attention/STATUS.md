## 助教預設建置

2026-12-18。使用者已授權修正預設、推送 codex/gemm-attention-v1，並在 labpc2 從乾淨 clone 依[課程繳交流程](https://nycu-caslab.github.io/AAML2026/project/final_project.html#submission)執行一次 make prog && make run 和五筆。禁止合併或修改 main。官方 Makefile、runner、模型和硬體保持不變。a3186f1 的乾淨副本缺 project.mk，TFLM_MODEL_ENABLED=0。改用受版本控制的設定檔對齊 a96905b 實測參數。

預設建置提交時的檢查。Mac 從 git 暫存樹完整匯出，先驗證模型、測資、profile 與 runner SHA-256，再執行 make -C Platform/sw prepare-src 和 make -n -C Platform run。與停用 project.mk 並帶入 a96905b 實測參數的對照組相比，171 個編譯指令、連結與 objcopy 完全相同。另比對實測 log 中的正規化、算子註冊、reduce_common 與 fully_connected 旗標，均吻合。這一步只檢查編譯設定。

本輪目錄為 labpc2 的 ~/aaml/gemm-default-20261218-1421 與本機 ../GEMM-default-20261218-1421。labpc2 直接連線 GitHub 缺 repo 憑證，以 Mac 代接指定 repo 的唯讀 git-upload-pack，git clone 在 labpc2 執行。不向板端傳送本機私鑰或工作目錄。查看進度請先查 sent、exit.code、board.log。sent 一旦存在，禁止重送 t。

# 54d4695 審查後的改版

2026-12-18 已完成。codex/gemm-attention-v1，韌體 a96905b，沿用原模型與組員 NPU v1，五項功能全開。Mac 回歸 24 組各 25 筆、原 runner 兩輪 5/5、混編、注錯及配對完成。labpc2 唯一一次五筆 5/5，2,761,801,488 cycles ÷ 65 MHz = 42.489254 秒。相較組員 v1 的歷史數據快 6.45 倍，單一功能在板上的速度未拆測。[逐筆結果、限制與重驗方式](V3.md)。

遠端 ~/aaml/gemm-v3-20261218-1315。第一次燒錄失敗、同一份 bitstream 重試成功。接著修正 RV32 整數型別，在原硬體上完成 make run。13:57:37 僅送一次 t，13:58:41 正常結束，exit.code=0。本輪實板額度已用完，禁止再送 t 或重跑。已釋放本次測試的服務、裝置與鎖。

保留兩次中斷與最終完整紀錄於 [evidence/v3/board](evidence/v3/board) 以及本機 ../GEMM-board-a96905b/board-complete.log。從封存解開後重驗 15 個檔案 SHA-256、五筆分數、總 cycles 和時脈均通過。Mac 結果在 [evidence/v3/rv32](evidence/v3/rv32)。只在本機 commit，沒有 push、合併或更動 main。下一步若整合要帶入 README 指定的五項開關與編譯旗標，維持原模型並與 CPU 組員確認正規化分工。

## 54d4695 的結果

2026-12-18，在 codex/gemm-attention-v1 從 a108e49 繼續，加入逐列正規化與動態排列重用。兩項預設關閉。維持原模型、硬體、runner 和驗證器。僅本機，不 push、不合併、不上板。

- [實驗與重跑](EXPERIMENTS.md)已完成。原始檔 SHA、24 組各 25 筆、合開原 runner 兩輪五筆、兩種填充值與主機指令檢查通過。獨立精簡圖只在記憶體測試，25 筆相同。
- [五輪結果](evidence/v2/summary.json)來自 python3 -B tools/attention/experiments.py --out Platform/build/attention/v2/final。因絕對時間波動，另外用同一批執行檔[配對十二輪](evidence/v2/paired.log)，合開比上一版五筆 Invoke 省時中位數為 9.49%。完整原始紀錄在 evidence/v2。
- 下一步與 CPU 組員對齊投影後的正規化分工。若後續取得板測授權，再對比 v1、前三項、加正規化、合開。實際板上速度、記憶體與快取行為待驗。

## a108e49 的結果

2026-12-18。分支 codex/gemm-attention-v1，起點 4453172，僅本機。沒有修改 main、RTL、模型、checker、runner 或 MicroGraph。沒有 push、合併、上板。

- [八種開關組合與三輪計時](evidence/summary.json) 均已核對。每組 25 筆，兩種毒值，原 runner 合開連跑兩輪各 5/5。Mac 的五筆 Invoke 約 1.55×。初始化成本另列。
- [重跑與限制](README.md)。原始失敗記錄 proof-first.log 的使用者目錄前綴已移除，未改錯誤內容。未裁切的副本在 Platform/build/attention/proof-first-raw.log。最終完整測試使用 python3 -B tools/attention/verify.py --out Platform/build/attention/final。
- 待量的是實際 NPU、快取和搬移的整體時間。維持功能預設關閉，待團隊決定何時整合和上板。自訂模型只有分析。
