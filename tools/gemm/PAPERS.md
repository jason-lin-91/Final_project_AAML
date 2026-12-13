# 讀 15 篇原論文，怎麼用在 AAML 的 GEMM driver

**先把每個輸出算到底，再一起做量化、寫回。** 接著測資料重用。最後才試跨層串接與少算。這樣每次發現錯誤，都能退回上一個算對的版本定位。這份筆記把原論文的做法和本專案的實驗提案分開。實作進度看[驗證紀錄](REPORT.md)，與組員的分工看[介面草案](TEAM_HANDOFF.md)。

只看[本模型的矩陣尺寸](evidence/workload.txt#L361)，單筆 3,273,991,168 次乘加中，兩層前饋網路（FFN）的八組 FC 占 64.05%，Q、K、V 與輸出投影合計占 32.03%，兩種 BMM 合計占 3.91%。這個分母只含 FC 與 BMM。**實際時間占比和板上加速倍率都待量**。原版五筆 [Invoke 共 263,304,313,514 cycles](evidence/final-baseline-20261212T155844Z-27746/uart.txt)。後續看同五筆的總時間比，mock 用來驗算與記帳，不能代替板測。

| 想改善的項目 | 第一個對照實驗 | 什麼情況會推翻這個方向 |
|---|---|---|
| 指令太多，反覆搬中間和 | op 47 的 K=2048 分 32 段，每段 64 項。先比較分段發命令和一次發完整 K，再單獨比較中間和的位置 | 原設計已讓 K 在片內跑完、只發一次命令 |
| 每項都扣零點，CPU 後處理重 | op 46、47 先只改 bias，再比回傳 int32 或最終 int8 | 扣零點已藏在運算管線，或量化單元拖慢整體時脈 |
| BMM 轉置或打包太重 | op 23 保留原排列，op 31 比較完整轉置、分塊打包和直接按跨度讀 | 反覆讀取不連續資料，比轉置一次再重用更慢 |
| 重讀投影輸入或 FFN 中間值 | 先固定 tile 尺寸，再分開測 QKV 留輸入和 FFN 留中間值 | 留住資料使 tile 縮小，增加的權重搬移反而更多 |
| 想跳過無效運算 | op 47 先旁路統計真正的量化零值，另統計能整塊略過的比例 | 零值零散、硬體仍跑滿每個 lane，或略過後任何 op 有一個 byte 不同 |

以上 op 編號從 0 起算，對應[第一層 attention](evidence/workload.txt#L20) 與 [FFN](evidence/workload.txt#L49)。下文除標明板測或 mock 記帳的數字，其餘為模型尺寸、推導上界或排程估算。

## 這輪真的用了哪些

| 先讀 | 移植到這個模型的部分 | 目前結果 |
|---|---|---|
| Jacob、FBGEMM | Prepare 時折 bias，整個 K 結束再做一次 int8 量化 | [真實數值範例](README.md)，所有設定保持逐 byte 一致 |
| Gemmini、Eyeriss、DORY | 保留部分和，分別重用輸入與權重，測試不同 tile 和暫存限制 | [命令數與讀寫](evidence/account.csv)可見兩種重用互有代價 |
| GETT、Ivanov | BMM 直接讀原排列，QKV 共用一份輸入，保留三套量化參數 | [QKV](evidence/mock-pc/qkv.log)每筆 8 次載入、16 次命中 |
| Fused-Layer CNN Accelerators | FFN 兩層串接，先還原完整中間值做核對 | 目前權重重讀太多，保留作對照 |
| SCNN、Goto | 找到保證為零的整組 K，重排成現有稠密矩陣再計算 | [Mac 單工計時](RESULTS.md)每 32 列一組的中位數最低 |
| FlashAttention、ByteTransformer、SpAtten | 核對能否保留所有中間值 | 未使用替代 softmax、按長度刪列或近似剪枝 |

## 一、區塊怎麼切，資料放哪裡

設 A 有 M 列，每列 K 個元素。B 的每個輸出欄也對應 K 個元素。一次算出 m × n 個輸出叫一個 tile。每輪餵入 k 個相乘項，累加到完整 K。保留 m × n 個結果所需的記憶體與同時工作的乘法器數量可以分開選。

**1　Goto 與 van de Geijn，先考慮資料排列。** [Anatomy of High-Performance Matrix Multiplication，§4.2.4、§5.1 與 Fig. 8](https://www.cs.utexas.edu/~pingali/CS378/2011sp/papers/gotoPaper.pdf#page=10) 把常用的子矩陣打包成連續記憶體，分析複製和重用。這裡的 [FC 權重已是每列 K 項](inspect_workload.cc#L107)。先測直接用原權重和列距，再測一次依硬體順序打包。假設同一份權重重用 q 次，要有 `q × (原單次時間 − 新單次時間) > 一次打包時間`，且多一份副本仍放得下。原文的 CPU cache、TLB 最佳尺寸不能直接當 FPGA 參數。若前處理在 [Invoke 計時區間外](../../Platform/sw/app/tflm_runner.cc#L53)，另報準備時間、常駐 bytes 與含準備的總時間。

**2　Chen 等人的 Eyeriss，用相同容量比較留權重或留輸出。** [§IV-A、IV-B](https://eems.mit.edu/wp-content/uploads/2016/04/eyeriss_isca_2016.pdf#page=4) 比較保留權重（weight stationary）和保留輸出中間和（output stationary）的資料流。用在 FFN 時，固定總容量、乘法器和輸出精度。第一版先留 int32 中間和。第二版嘗試多留一塊 B 給下一批輸入列重用。每多搬出、搬回一格 int32 成本為 8 B。只比較有效 bytes 時，省下的 B 必須多於新增的中間和、A 與其他讀寫。若兩者能同時留下，另列第三版。原文針對卷積的視窗重用和能耗結果無法直接推成此處的 latency。

**3　Genc 等人的 Gemmini，把片內累加寫進合約。** [§III-A、III-B](https://people.eecs.berkeley.edu/~ysshao/assets/papers/genc2021-dac.pdf#page=2) 區分存放輸入的小型片內記憶體與較寬的累加器，軟體依硬體參數切塊。對接時先約好「誰跑完整 K」。若 driver 分次送，第一段清零、後續累加，最後才加一次 bias、量化與寫出。若 NPU 自己分段，一個命令就能涵蓋完整 K。**命令數和搬移量分開記**。即使每段一個命令，也可能全程留在片內。

以每 64 項一段估算，若每個段落交界都把 int32 送出再讀回，單筆額外搬移 `Σ batch × M × N × (ceil(K/64) − 1) × 8 = 360,476,784 B`。[公式](inspect_workload.cc#L42)與[逐尺寸結果](evidence/workload.txt#L370)只算有效值。這是相對「每段都寫回」的差額，對已留片內的設計差額為零。合約不能先假定隊友的 NPU 已有 Gemmini 的指令或 DMA。

**4　Burrello 等人的 DORY，先排除裝不下的組合。** [§4.2.1–4.2.3](https://arxiv.org/pdf/2008.07127#page=6) 將緩衝容量、雙緩衝和目標硬體限制帶入選塊。這裡若 A、B 各有兩組 int8 緩衝，另留一組 int32 累加值，光資料就需 `2k(m+n)+4mn` B。k=64 時，32×32 需 12 KiB，64×64 需 32 KiB。[模型估算](evidence/workload.txt#L373)中 A+B+最終 Y 從 213,503,682 B 降至 109,943,938 B，假設每個輸出 tile 各自讀 A 和 B。再計 bias、對齊、bank、QKV 或 FFN 暫存後才判斷放得下。也要試長方形，例如 16×64 與 64×16，分開看 A、B 重讀。

兩組緩衝要有獨立搬運能力才可能重疊。理想穩態每段可從 `搬運時間 + 計算時間` 接近兩者的較大值。把首段預載、末段排空、同步與因容量縮小增加的重讀都算入後，總時間更短才保留。軟體排出兩組陣列不能證明有重疊。

## 二、保留原 TFLM 的每一步整數語意

**5　Jacob 等人，先把扣零點移出內積。** [Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference，§2.2–2.4、式 (7)](https://arxiv.org/pdf/1712.05877#page=3) 展開零點修正。令 zA、zB 為量化後代表實數零的整數，B[j,k] 表示第 j 個輸出欄的第 k 項。依本案符號可得

```text
D[i,j] = Σ A[i,k] B[j,k] − zB Σ A[i,k] − zA Σ B[j,k] + K zA zB
FC 若 zB = 0，S[i,j] = Σ A[i,k] B[j,k] + folded_bias[j]
folded_bias[j] = bias[j] − zA Σ B[j,k]
```

所有求和只涵蓋有效 K。[本模型的 FC](inspect_workload.cc#L107) 已確認權重零點為 0，無 bias 的欄位先當 0。可預算每欄修正值，運算時只做 signed int8 內積加一次修正。保留原 bias 的路徑作對照。[37,378 個 FC 輸出通道的保守上界](evidence/workload.txt#L368)在重新量化前為 18,061,607，依[權重絕對值與 int64 推導](inspect_workload.cc#L119)可容於 int32。這個證明限於此模型 FC 與這段加總，不涵蓋後續移位。

[op 31](evidence/workload.txt#L34) 的兩個零點是 −128 與 −13，兩個輸入皆隨推論改變。先保留直接擴位相減的對照，例如 127 − (−128) = 255 無法放回 signed int8。再試打包時順算兩組和。K=125 若兩端原始資料都補整數 0 湊成 128，直接扣零點會平白加上 `3 × 128 × 13 = 4,992`。最簡單是禁用越界項。也可各補自己的零點，但展開式的 K、內積與兩組和須涵蓋同一範圍。

**6　Khudia 等人的 FBGEMM，把最後一道轉換接到完整的累加結果。** [§2.1–2.3、Fig. 1](https://arxiv.org/pdf/2101.05615#page=2) 將常數權重打包、動態行和與輸出轉換放在合適的階段。此處可比較先寫回 int32 交 CPU 處理，以及片內完成 bias、重新量化、加輸出零點、限制上下界後才送 int8。若所有 [6,120,514 個輸出](evidence/workload.txt#L369) 都在同一個邊界各寫一次，光輸出寫入就相差 `3 × 6,120,514 = 18,361,542 B`。只走部分 op 時要換成實際命中的元素數。另計 bias、量化參數與 CPU 讀回路徑。

保留 [FC 的順序](../../tflite-micro/tensorflow/lite/kernels/internal/reference/integer_ops/fully_connected.h#L139)、[此版 kernel 的單組 multiplier 與 shift](../../tflite-micro/tensorflow/lite/micro/kernels/fully_connected_common.cc#L55) 和[雙重捨入](../../tflite-micro/tensorflow/lite/kernels/internal/common.h#L253)。即使[模型權重有多個 scale](evidence/model-audit.txt#L2)，擅自改用每通道乘數也會改變參考計算。不要在 K 分段邊界捨入。用[小矩陣向量](evidence/interface_examples.json)依序比 D、加 bias 的 S、最終 Y，再測負數捨入、飽和與無 bias。

## 三、重排、共享與串接要連同前後層一起算

**7　Springer 與 Bientinesi 的 GETT，把轉置併入必要的打包。** [§3.2、§3.4](https://arxiv.org/pdf/1607.00145#page=11) 在打包子張量時調整維度順序，將打包成本納入選擇。對照[模型兩種 BMM](evidence/workload.txt#L26)與 [BatchMatMul 的 Eval](../../Platform/sw/tflm_patches/tensorflow/lite/micro/kernels/batch_matmul.cc#L480)。op 23 的右側每個 head 已是 [N,K]=[125,64]。op 31 原始 V 則是 [K,N]=[125,64]，邏輯上要讀出 [64,125]。兩者原始形狀相同，方向不同。若沿用已完成轉置的緩衝就不能再轉一次。只有直接取得原始 V 時才可計入省下的轉置。比較時間從取原始張量到寫完 BMM，包含重複打包和非連續存取。

**8　Ivanov 等人，QKV 先共享輸入。** [Data Movement Is All You Need，§6.1–6.2](https://arxiv.org/pdf/2007.00072#page=8) 把前後算子的排列限制放在一起選，討論 QKV 合併。這裡的 [op 17、20、28](evidence/model-audit.txt#L3) 分別產生 K、Q、V，共用輸入 166，輸出量化參數各自不同。[原圖](evidence/workload.txt#L20)中間穿插轉置、BMM、Softmax。先讓 mock 保留同一筆、同層、同一份有效輸入，三個 FC 各自完成原運算。換樣本、換層或暫存遭覆蓋即失效，不能只比指標。跨三次呼叫留輸入與一次算完三組投影要分成兩項實驗。

假設每個投影原來各完整讀一次 X，改成一份常駐只需讀一次，每層省下 `2 × 125 × 512 = 128,000 B`。若原排程每個 N tile 都重讀 X，則用實際重讀次數重算。整份 X 需 64,000 B，假設只有 32 KiB 就放不下。改成只留 32 列需 16,384 B，但必須讓同一批列在被覆蓋前完成三個投影，還要解決原圖執行次序與輸出生命週期。未能滿足時，維持三次獨立計算。

**9　Alwani 等人的 Fused-Layer CNN Accelerators，別為了省中間值而重讀更多權重。** [§III-A–C](https://compas.cs.stonybrook.edu/~mferdman/downloads.php/MICRO16_Fused_Layer_CNN_Accelerators.pdf#page=3) 比較跨層留取中間資料與重算的代價。套用到 [op 46 → 47](evidence/workload.txt#L49) 時，先完成第一層全部 K、bias、原量化和 ReLU，得到與原 tensor 196 相同的 int8，再供第二層使用。可測每次留 8、16、32 列，分別需要 16、32、64 KiB，另加工作緩衝。若仍有軟體消費者需要原張量，就要實際保留。驗證用讀回也要單獨列帳。

**反例**　假設原來中間值完整寫一次又讀一次，理想每層省下 `2 × 125 × 2048 = 512,000 B`。若串接令第二層權重比對照組多讀整整一遍，光增加 `512 × 2048 = 1,048,576 B` 就已超過節省量。原排程也可能因為切塊重讀中間值，屆時要逐項用兩版的讀寫差額重算。只有真正省下的搬移時間蓋過額外讀取、排程和同步才值得保留。

## 四、哪些少算可以和原版逐 byte 對齊

**10　Parashar 等人的 SCNN，先找乘積確定為零的項。** [§III-B、IV](https://arxiv.org/pdf/1708.04485#page=5) 透過非零值及其位置做乘加，再送到對應累加器。這裡可先統計 [op 47 的輸入](evidence/workload.txt#L49) 等於 −128 的比例，以及相同 k 位置在整組 m 列都為 −128 的比例。後者才可能讓整組跳過該 k 並免讀對應權重。比較省下的乘加與讀取時間，是否大於找零、建立索引、分派和空轉的成本。[實作](../../Platform/sw/app/gemm_driver.cc#L166)進一步在 CPU 端找出整組為量化零的欄位，將 A 和 B 的同一組 K 壓緊，再交給原本的稠密 GEMM。這個變形不需硬體認識稀疏索引。公開五筆以每 64 列分組時，[FC 與 BMM 合計少 22.84% MAC](RESULTS.md)，代價是重排張量。

**折 bias 與跳零不能直接疊加。** 以 zA=−128、A=−128、權重 2、bias=0 為例，原本中心化的乘積是 0。折 bias 後，同一項是 `−256 + 256 = 0`。若略過原始乘積卻保留全 K 的修正，結果變成 256。要跳過就使用中心化後的零，或只對實際參與計算的項做修正。這個例子由上方 Jacob 等人的展開式直接推得。

**11　Dao 等人的 FlashAttention，只借用減少中間矩陣往返的思路。** [§3.1、Algorithm 1](https://arxiv.org/pdf/2205.14135#page=4) 分塊處理 Q、K、V，維持每列最大值和正規化資訊，避免整張 attention 矩陣反覆送到 GPU 外部記憶體。本模型在[兩個 BMM 之間](evidence/workload.txt#L26)還有逐步量化的 MUL、ADD、ADD、SOFTMAX。直接以線上正規化取代會失去這些中間值的等價保證，也超出 GEMM 分工。先只做 BMM 內部的分塊和排列。若將來另開跨算子研究，需證明原每個中間 byte 相同，再比較節省的搬移和新增重算。

**12　Zhai 等人的 ByteTransformer，長度資訊先只用來估算。** [§III-D、Fig. 4](https://arxiv.org/pdf/2210.03052#page=4) 把有效 token 排在一起，保留原位置供後續算子使用。[公開五筆 mask 的 1 個數](evidence/workload.txt#L2) 為 12、2、20、45、125。個數無法保證有效位置連續，也無法證明 padding 的每一列 FC 輸出都相同。mask 影響 key 的得分、刪除 query 列、縮短第二個 BMM 的 K 是三件事。先對全長、有洞的 mask 和短序列逐 op 比對，無證明就維持全算。即使能還原所有 bytes，仍要讓省下的時間大於壓縮、索引和還原成本。全長案例尤其容易只增加成本。

**13　Wang 等人的 SpAtten，拿來界定近似法的限制。** [§III-A–D](https://arxiv.org/pdf/2012.09852#page=4) 依重要性逐步裁掉 token、head，並研究漸進式量化。低重要性不能保證對每個 int8 輸出貢獻為零。本案依[逐 byte 要求](../../AGENTS.md)，不使用重要性剪枝、降精度或以公開答案替代計算。若要探索，就只記錄候選跳過項目與全量參考的差異，不把近似輸出交給下一層。

## 五、把差額與位元拆開看

**14　Mahmoud、Siu 與 Moshovos 的 Diffy。** [論文摘要及 §I](https://www.academia.edu/76801572/Diffy_a_D%C3%A9j%C3%A0_vu_Free_Differential_Deep_Neural_Network_Accelerator)利用影像 CNN 的空間相關性，以 activation 的差額來處理部分資料。[出版紀錄](https://doi.org/10.1109/MICRO.2018.00020)　本案改為從目前 125 列的同一欄找眾數，以這一個值代表共同部分。每列減掉共同值，差額正好為零時才跳過。用哪個代表值、怎麼保留 int8 和何時重算 bias 都是本案的選擇。實驗顯示[少做乘加未必縮短時間](FFN1.md)。

**15　Albericio 等人的 Bit-Pragmatic。** [摘要及 §I](https://arxiv.org/pdf/1610.06920#page=1)討論乘法器內由零位元產生的無效部分積，提出只處理有效位元的架構。本案另外設計 7 個高位加 1 個低位的[精確上界試驗](ffn1_bound.cc)，目的是判斷能否省去低位計算。若硬體每步仍付出完整 int8 乘法的成本，位元數變少也可能增加工作。詳見[逐層證據](evidence/ffn1/bound.csv)。兩篇的硬體數字均未用來預測本板倍率。

## 怎麼決定最後要合哪些

1. **先固定正確性。** 全關對原版，再單開、成對開、全開。保留每個 op 的第一個差異位置，另跑尾塊、雙非零 zero point、取整邊界、無 bias、不同輸入重用同一位址。官方 golden 與「候選對原版逐 byte」分開記錄，[兩種檢查的差別見原版報告](REPORT.md)。
2. **一次只換一個因素。** 同形狀、同容量、同輸入，分列命令數、有效 MAC、A/B/bias/輸出與片內讀寫、驗證讀回、CPU 轉置與打包。再比較最佳組合和每次少一個功能的版本。兩個功能若消掉同一筆搬移，只能算一次。mock 記錄的邏輯 bytes、AXI 實際傳輸和等待 cycles 分開報。
3. **上板時用同一條算式。** 組員接好硬體、驗證通過後，單獨看 GEMM 用同範圍的 FC+BMM 時間比，包含 driver 成本。整體則看 [Invoke](../../Platform/sw/app/tflm_runner.cc#L81) 的五筆總時間比 `(Σ原 cycles / 原頻率) ÷ (Σ新 cycles / 新頻率)`。保留條件是正確、時序合格且總時間下降。若沒有兩版同範圍的 GEMM 計時，就把這一欄記為待量。
