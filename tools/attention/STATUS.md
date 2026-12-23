## 2026-12-22 23:56 V6 預設實板完成

[四輪結果與復核](evidence/v6/README.md)。2c9b8de 5/5，622,700,666 cycles，9.580010 秒。實板同映像對照 11.469532 秒，逐列統計 10.666434 秒。14362fb 第二輪 11.453391 秒只有 Attention 專用矩陣開到重疊，不能代表完整矩陣。四輪均已結束並驗證原始 log，板鎖和暫存已釋放。未授權補做第五輪，不重送。只在 codex/gemm-on-non-gemm 本機提交。以下為歷史紀錄。

## V6 建置修正

14362fb 的專案巨集只作用於應用程式。比對 labpc2 ELF 後確認 TFLM 的全連接與一般批次矩陣沒有開到重疊。control、stats 兩組設定不受影響，原 overlap 組僅可代表局部啟用。使用 project.mk 既有入口將開關送到 TFLM CXXFLAGS，不改官方 Makefile。合開待驗。

## 2026-12-22 V6 實驗

在 1b7df21 上加入可獨立選用的寫回重疊與正規化逐列統計，預設合開。Mac 四種設定各通過 25 × 358 節點。四輪同硬體實測待驗。[V6 驗證方式](v6/README.md)。以下為歷史紀錄。

## 2026-12-22 21:43 預設版實板驗收完成

受測 410101d，codex/gemm-on-non-gemm，基底 d362173。後續只添加文件與離線證據。[完整驗收](evidence/final-default/README.md)含原始 log、完整 SHA、初始化和四組建置路徑比較。labpc2 乾淨 clone 重新合成，兩次傳輸未進入選單，保留錯誤。相同產物經官方 make prog、make run 恢復後送一次 t，5/5、750,231,923 cycles、11.542 秒。板鎖、UART 與服務已釋放。無待執行板測，不重送。只做本機提交，沒有推送或合併。

同學分支後續的 6d51fd4、0cb5d91 不在受測版本內。若整合需共同比對 NPU.v 及兩套向量指令，重做時序與正確性驗證。下方均為較早紀錄。

## 2026-12-22 助教流程預設開啟兩項軟體加速

本機 codex/gemm-on-non-gemm 上的 Platform/sw/project.mk 預設 ATTENTION_PACK_SUM=1 和 ATTENTION_QK=1。使用乾淨副本，進入 Platform，make prog && make run，看到 main> 後送一次 t。未更動 Makefile、runner、RTL、模型或 checker，未推送或合併，未啟動任何新板測。

[預設檢查](v5/check_defaults.py)對照 1e85551 的 both 實測。四種設定已重跑 Mac 兩輪各五筆、25×358 個節點與適用的防護測試，結果與前次一致。879 份非設定輸入 SHA 相同，Mac 乾淨副本比較預設與舊版明列兩項的編譯、連結、轉檔指令完全相同。跨主機對照編譯參數、連結選項與物件集合一致，連結順序有差異。11.592 秒屬於原始實測，未驗證新預設的板端秒數。遠端查核時 main 在 4453172，feat/non-gemm-acceleration 在 d362173。後者的五個提交已包含在此分支。

## 2026-12-22 16:36 兩項軟體六輪實板已完成

[重算和報告用語](v5/SW_PAIR.md)。四輪正式與兩輪診斷均為 5/5，同一硬體。932068a 的 cache、sum 分別為 12.895、12.196 秒。矩陣開關在 RV32 編譯遇多載歧義，1e85551 明確指定 int32_t，僅影響 QK=1 的原始碼。matrix 12.291 秒、both 11.592 秒。相同的兩個目標區間占比從 25.42% 降至 17.03%。只有 sum 的板上輸出小數完整，其餘五組可核對 checker 及整數時間。舊版資料仍採各自來源，當時兩個開關預設均為 0。未改 RTL、未推送、未合併。

本機 ../GEMM-sw-20261222-1544，labpc2 ~/aaml/gemm-sw-20261222-1544。兩次 USB 中斷均未送 t，原始紀錄已封存。每組成功送 t 恰一次，16:35:18 series done。原始 log 已取回並通過獨立解包重驗。裝置、服務和板鎖已釋放，本輪 RAM 暫存已回收，無進行中的任務。不要重送。下列待測狀態均為更早紀錄。

## 2026-12-22 V5 離線驗證

本機分支 codex/gemm-on-non-gemm，保留點 71f57df。正規化分組加總、QK 逐列界限兩個軟體選項已實作，預設都關。Mac 四種組合皆通過公開兩輪與 25 筆各 358 個節點。公開 QK 省 5,805 / 10,000 列，整體矩陣邏輯工作量減 0.4008%。RTL 寫回重疊另存獨立修改檔，原始 16 組加 4 組壓列形狀均通過 Icarus 兩版對照。詳見 [V5 實驗](v5/README.md)。沒有新板測、時序或資源報告。下一步須另外取得實板授權再做相同硬體的分項對比，沒有 push、merge 或進行中的板測。

## 2026-12-22 正規化係數重用

efb3480 加一份 attention_norm.cc 變更，對應 [V5 紀錄](v5/README.md)。labpc2 四輪已結束並釋放，無待送指令。預設輸入融合開啟時原為 13.504644 秒，啟用重用的獨立版本 12.899136 秒，兩者五筆皆通過。後者已逐檔核對後移入分支。沒有遠端更新。下列較早時間的待測說明為當時狀態。

## 2026-12-22 以組員分支繼續

本機分支 codex/gemm-on-non-gemm，從遠端 d362173 開新 worktree。aed1900 保留八份 patches、組員說明與原始量測。移入 6fa56dc 的硬體、軟體、測試及歷史資料，runner 與課程原版對齊，不含 profiler。已核對所有固定輸入 SHA 並重編 Mac 的 151 個單元。輸入 op 6–16 的整合開關 ATTENTION_EMBED 預設開啟，關閉作對照。

13:57 兩版 Mac 逐節點、公開兩輪、污染、模型防護、sanitizer 與軟體指令測試皆通過。Platform/build/check-1 及 usage-1 留存原始結果。八份組員修改全數保留，組員的快路徑每筆呼叫 169 次，整合後 23 次，輸入融合後 15 次。測試工具起初誤把開關傳給原始註冊程式，現已限於測試單元。傳統 14 段與新增 15 段的向量都已產生，前者與舊雜湊相符。

13:59 Icarus 全部通過，994,681 道指令含 983,040 道四路運算。[驗證說明](evidence/combined/README.md)及 26 份原始紀錄已封存並核對雜湊。整合版沒有 RV32 韌體或板測成績，不沿用前一輪個人分支的授權，未 push、未 merge。下一步若獲授權，以相同硬體分別乾淨編譯 ATTENTION_EMBED=0 與預設版，各量一次五筆，取得可比較的 Invoke cycles。以下紀錄為個人分支歷史。

## 30 秒目標

2026-12-18，從 3e32491 的 42.459597 秒正式基準出發，實作正規化查表、NPU 逐元素指令、256 KiB 暫存。使用者授權先在 Mac 測，再到 labpc2 以原流程量五筆。只留在 codex/gemm-attention-v1 本機，禁止 push 或 merge。

Mac 已完成。stock、3e32491、TABLE、TABLE+CFU 都通過公開兩輪 5/5、25×358 逐節點活資料核對。兩個新版本另驗污染、漂移、sanitizer、14×4×65536 組 int8，硬體通過 39313 筆指令與三種容量測試。證據在 evidence/v4、v4/cap 和 v4/packed。

[板測、限制與重跑](v4/README.md)已完成。測試版本 729ca0c，未推送、未合併。主版本 1,374,574,018 cycles，21.147293 秒，5/5，10 個印出分數全跟舊版相同。256 KiB 搭配 CPU 查表為 23.223269 秒，256 KiB 搭配舊版正規化為 41.926045 秒。兩組對照官方都是 5/5，分數小數含 NUL，無法從文字核對數字。各組五筆一次，無隱藏資料。Mac 另已補滿 RTL 917,504 道四通道運算的完整二元組合。

labpc2 ~/aaml/gemm-v4-20261218-1644，本機 ../GEMM-v4-20261218-1644，主版本在根目錄，table/、cap/ 是兩份對照。來源與硬體雜湊已對照。三組各送一次 t 並正常結束，均已回收原始紀錄，釋放板子及鎖，最後完成 17:21:10。板子最後載入的是 cap 對照版。無進行中工作。後續須以新授權另開板測，不重送。預設加速版與組員整合時須帶入 funct3=5、新子模組、A 暫存位址修正及軟體，再重驗 65 MHz 時序。

## 實板分項計時

2026-12-18。基底 baf9cfa（乾淨 clone 已驗 5/5，2,759,873,780 cycles ÷ 65 MHz = 42.459597 秒）。本輪授權 labpc2 一次五筆 profiling，可研究 NPU.v 但為可比性沿用同一份 v1 bitstream，禁止 push、merge 或修改 main。計時只加入獨立副本，不改官方 runner、MicroGraph、模型、checker 或預設韌體。

labpc2 ~/aaml/gemm-profile-20261218-1607，本機 ../GEMM-profile-20261218-1607。檢查 started、sent、exit.code 和 board.log，sent 一旦存在不可重送。

16:13:54 已完成唯一一份有效分項，官方 checker 5/5，2,721,489,697 cycles ÷ 65 MHz = 41.869072 秒。每筆 358 個節點、91 道命令。十個 PASS 旗標可讀，Actual/Golden 小數含 NUL，無法用此次文字比對數值。清單 16 個檔案已收回並驗證雜湊，已確認裝置和鎖釋放。五筆 25.65 秒在分支的正規化，5.78 秒在 NPU 命令。見[結果與限制](profile/README.md)。未改 NPU.v、未推送、未合併。停止板測，後續優化尚未實作。

首次診斷 ../GEMM-profile-20261218-1550（遠端 ~/aaml/gemm-profile-20261218-1550）五筆輸出通過，分項無效。PROFILE_BEGIN nodes=2 jobs=2097152 errors=2244，已中斷越界列印（exit 130）、收回原始失敗 log、釋放裝置。符號位置顯示四個計數欄位在 __bss_end 外。已改成集中狀態、明確清零和檢查列印上限。第二份獨立副本只替換 probe.cc，Mac 模擬 5/5、1,790 個節點、455 道命令和最終十一項負測試通過。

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
