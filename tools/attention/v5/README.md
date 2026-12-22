# V5 分項實驗

基底 efb3480。先分別對照正規化與矩陣命令，最後驗證兩者合用。官方評分仍採實板五筆 Invoke 累計 cycles / 65 MHz，Mac 僅驗證運算與工作量。上板前保留已測設定。

## 實板對照

2026-12-22，labpc2，使用相同 65 MHz、256 KiB、組員的八份 kernel patches 與課程 runner。各自乾淨建置，make prog、make run、主選單送一次 t。各量一輪公開五筆。四組都是課程 checker 5/5、10 個 PASS。只有對照版的十個小數可以從文字獨立核對，另外三組十進位列含 NUL，僅可驗證判定旗標和整數計時。未測隱藏資料。

| 版本 | 五筆 Invoke cycles | 秒 |
|---|---:|---:|
| efb3480 關閉輸入融合 | 1,079,068,319 | 16.601051 |
| efb3480 預設 | 877,801,855 | 13.504644 |
| efb3480 加計時探針 | 878,441,308 | 13.514482 |
| efb3480 加係數重用 | 838,443,815 | 12.899136 |

[逐筆資料](../evidence/v5/board/all-cases.csv)與[分項](../evidence/v5/board/results.txt)。[離線包](../evidence/v5/board/review.tar.gz)內有原始 log、來源、測試與來源清單，解開後在 evidence 下執行 `python3 -B verify_evidence.py`。係數重用版 attention_norm.cc 的 SHA-256 為 `8739cdd749e5e874aafeda93ffe2213c8de907198f823c2145d74f6da9b55434`。唯一改動為這個檔案，五筆少 39,358,040 cycles。15 段正規化中，平均與反標準差相同時才能共用一整列係數。公開重播共 5,565 / 9,375 列命中，其他輸入若命中少，新增的讀寫可能抵銷收益。不同工作負載的加速幅度待量。
