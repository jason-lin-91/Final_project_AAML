# 給下一位獨立審查者的 prompt

請用繁體中文，對本包 COMMITS.txt 首行的 GEMM commit 做獨立、唯讀 code review。對照 before-9c7c491 與 reference-5ace82f。先讀 AGENTS.md，勿預設 Codex 的判斷或先前審查正確。只在本機審查，不改檔、不發送程式、不連實驗室、不跑探針、不上板、不碰 RTL、不做 Git 寫入。

先查 README.md 和 REVIEW-SHA256.txt，再執行 `python3 -B tools/gemm/verify_review.py`。可在自己的暫存目錄對 log 副本做反例。若只有 ZIP，請明確區分可複算的結果和必須用原 repo 才能驗的項目。

1. 追查 FC/BMM 的 Init、Prepare、Eval。確認沒有依賴診斷 hooks，兩輪五筆、開關、預設全關與來源 SHA 的證據是否足夠。注意重複 interpreter、部分失敗、重用 arena 和 make 旗標。
2. 確認 minimal 只有 fold、tile 64、L2，沒有偷偷開啟 handoff 的功能。檢查每個命令來源與 96-byte 欄位、符號、列距、尾端、容量、綁定、錯誤狀態和 D 的寫回。不要把軟體 cache 記帳當硬體同步。
3. 獨立重算六層 MUL 的 256 值範圍，檢查證明是否漏掉另一個 consumer、量化條件、alias、reshape 或 reduction。從 353 逆追 row 0。優先找會讓未算的資料流入有效輸出，或讓錯誤被遮罩吃掉的最小反例。檢查 exact 的原始答案是否可能外流到其他模式。
4. 交叉檢查 30 組 planner 資料、full callback、copy、頭數、預期命令與派工。嘗試找 dirty、換 SHA、換設定、錯誤 manifest、計數缺漏或雜湊不同仍可能 PASS 的條件。核對先前 7 項是否回歸。
5. 從原始 log 獨立核算 Mac NEON 的 FC+BMM、全部 op，以及 Linux 純 C++ 的 pure/off/tile/int8。分清歷史版本與當前版本、工作量與 cycles、程序時間與 Invoke。檢查五項 CPU 成本的分母、計數是否重複、probe 是否可能被最佳化掉，列出仍欠的硬體證據。不要執行 probe。
6. 最後對照 tools/gemm/INTEGRATION.md。按嚴重性列出每個發現的檔案、行號、觸發條件、預期與實際、可重跑反例及最小修法。沒有證據的項目標未驗，無缺陷也交代覆蓋界線。分別判斷能否進入 RTL 對接、是否可當作可提交版本、是否足以宣稱板上加速。
