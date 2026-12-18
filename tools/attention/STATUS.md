# 54d4695 審查後的改版

2026-12-18。使用者本輪授權實作、Mac 驗證後上板一次。codex/gemm-attention-v1，校驗並傳輸 f04f46b，使用原模型與組員 v1 硬體，五個開關合開。只做本機 commit，不 push、不合併、不改 main。Mac 24 組各 25 筆、兩輪五筆、混編、注錯及八輪配對已通過，詳見 [V3](V3.md)。

labpc2 的 ~/aaml/gemm-v3-20261218-1315，tmux -L gemm-v3-20261218-1315 同名 session，執行 bash tools/attention/board/once.sh f04f46bd5fa5185212321a96374709a19cd6c3b7。核對 started、sent、exit.code、board.log。sent 表示已要求送出 t，禁止重送。先前 SSH 沙箱回 Operation not permitted，授權後連線成功。

13:39，65 MHz 佈線時序 WNS +0.162 ns、WHS +0.011 ns。第一次寫入 [Labtools 27-3165] End of startup status: LOW，未送 t。相同 bitstream 再 make prog 成功，JTAG 確認已載入。第一次 make run 板端編譯 attention_norm.cc:66 因 std::min 的 int/long 型別差異停止，尚未上傳或送 t。改用 int32_t，Mac 新舊物件 SHA 一致，全開 2×5 與 25×358 複驗通過，完整回歸在 session 45092。封存前兩份紀錄於 attempt-1 和 attempt-2 後只接續 make run，使用已驗證的 bitstream。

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
