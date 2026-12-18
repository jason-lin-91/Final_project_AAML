# 54d4695 審查後的改版

2026-12-18，使用者授權修正三項問題並實作正規化係數共用。先在 Mac 驗證，再於 labpc2 新目錄使用原版模型、v1 硬體和五項合開跑一次五筆。只做本機 commit，不 push、不改 main、不合併。原輸入 SHA 通過，原版 runner 兩輪各 5/5。SSH 沙箱第一次連線回 Operation not permitted，授權後成功，初查 210319BE75FD 未被占用。尚未上板。Mac 暫存位置為 Platform/build/attention/v3。

Mac 已通過 24 組、兩輪五筆、額外混編與故障檢查，詳見 [V3](V3.md)。下一步在 labpc2 的 ~/aaml/gemm-v3-20261218-1315 啟動一次，tmux 同名。以 started、sent、exit.code 與 board.log 核對進度，sent 存在就不可重送。若失敗先取回原始紀錄。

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
