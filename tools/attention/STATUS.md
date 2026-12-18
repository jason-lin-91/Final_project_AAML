# Mac 驗證完成

2026-12-18。分支 codex/gemm-attention-v1，起點 4453172，僅本機。沒有修改 main、RTL、模型、checker、runner 或 MicroGraph。沒有 push、合併、上板。

- [八種開關組合與三輪計時](evidence/summary.json) 均已核對。每組 25 筆，兩種毒值，原 runner 合開連跑兩輪各 5/5。Mac 的五筆 Invoke 約 1.55×。初始化成本另列。
- [重跑與限制](README.md)。原始失敗記錄 proof-first.log 的使用者目錄前綴已移除，未改錯誤內容。未裁切的副本在 Platform/build/attention/proof-first-raw.log。最終完整測試使用 python3 -B tools/attention/verify.py --out Platform/build/attention/final。
- 待量的是實際 NPU、快取和搬移的整體時間。維持功能預設關閉，待團隊決定何時整合和上板。自訂模型只有分析。
