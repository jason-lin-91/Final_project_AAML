# Non-GEMM 基底的 Attention 整合

工作分支 codex/gemm-on-non-gemm 以 feat/non-gemm-acceleration 的 d362173 為直接基底。保留其八份 kernel patches，從 6fa56dc 移入 Attention、256 KiB NPU 和配套測試。舊實驗的來源與數字只對應各自版本。只做本機提交，不推送、不合併、不動其他分支。

正式 runner 使用課程 4453172 版。保持官方 Makefile、AXI 介面、評分、模型、測資、tflite-micro 原樣。不得把固定答案、輸入樣本或追蹤資料帶入推論。從乾淨目錄使用 Git 追蹤的 Platform/sw/project.mk。更新做法時同步寫入 README 與 tools/attention/STATUS.md。

預設 ATTENTION_EMBED=1 把 op 6–16 納入正規化，對照設 0。兩版都要驗證 Mac 兩輪公開五筆、25 筆各 358 節點、融合暫存、兩種污染及模型不符回退。實板只在獲授權時於獨立目錄操作，確認板鎖、裝置和服務空閒，按官方 make prog、make run，選單送 t，驗證原始記錄。換設定必須乾淨重編。區分個人分支、Non-GEMM 歷史、整合對照與本次優化，分別列五次 Invoke 累計 cycles / 65 MHz。

V5 先留存 efb3480 加係數重用的實測來源。調整正規化與 QK 矩陣命令須分別查核，表只用模型參數或該次輸入，跨層、跨樣本不可沿用舊係數。板上數字只能歸給相應實測韌體，離線工作量與 RTL 模擬分開報告。見 tools/attention/v5/README.md。

V5 的 ATTENTION_PACK_SUM 和 ATTENTION_QK 已通過實板，project.mk 預設兩者啟用，助教流程不需參數。單項對照要明列兩個開關，避免沿用另一項的預設值。調整 QK 時，驗證每列保留決策、未省略分數與全部注意力機率，並核對模型不符及位址、容量、錯誤狀態的行為。V5 的寫回重疊原型只留在 tools/attention/v5/overlap.patch。重跑見 tools/attention/v5/README.md。

V5 軟體配對實驗已完成，見 tools/attention/v5/SW_PAIR.md。工作量以相同模型的命令與逐列重播計，時間以同硬體正式五筆計，細項占比用各自計時版的 Invoke 作分母。分數矩陣命令屬於分數處理的子集，不能重複加總。只在固定填值與整組係數重用的範圍內討論可省空間。

目前版本把 .sbss 併入啟動清零，以 -ffile-prefix-map 正規化專案絕對路徑，註冊時列出模型檢查與額外 Prepare 耗時。它們不屬於 Invoke。改動一般矩陣派工要執行 tools/attention/v5/gemm_status.py，包括部分寫回、分塊與 BUSY。核對韌體時同時記錄 Git 樹、工具鏈、連結順序、ELF 區段與 main.bin SHA。1e85551 和 da7d5e2 的舊證據保持原樣，新的實測另存。

V6 延用 V5 軟體配對。正式硬體支援 SET_CTRL[4] 寫回重疊與 funct3=5 的正規化逐列統計，兩個軟體選項 ATTENTION_OVERLAP 和 ATTENTION_NORM_STATS 預設 1。獲授權做完整對照時，兩者都關、只開前項、只開後項、預設合開各跑一次 t，四輪同一 out.bit，每輪從空白軟體建置目錄編譯。此輪 14362fb 第二組只能作局部重疊對照。完整重疊的已量差值限於正規化開啟時，見 tools/attention/evidence/v6/README.md。保留 SET_CTRL[3]、原始 NPU.v 外部介面、模型與課程 runner。驗證方式見 tools/attention/v6/README.md。

檢查 SET_CTRL[4] 不可只看 APP_DEFINES。課程 Makefile 的 TFLM 核心只讀 CXXFLAGS。修改 project.mk 時，要核對 fully_connected.cc 和 batch_matmul.cc 兩條編譯命令、應用程式命令及程式實際 SET_CTRL。助教預設流程維持 make prog && make run，與對照實驗的選項分開。
