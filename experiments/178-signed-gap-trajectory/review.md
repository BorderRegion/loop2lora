# 固定浅轮前两名后，过去的分差运动只在部分文本上有效

在 E177 的 206 个 BF16 分差为 0.125 的位置，A 是四轮首选，B 是同处第二名。八轮选 A、B、其他词分别有 80、51、75 处。在旧差向 A 扩大时，Wiki 有 19/36 处维持 A，向 B 收窄时为 12/44；PG 为 24/58 和 21/58。排除一切浅轮分差差异后，以过去运动排序是否维持 A 的 AUC 在这个子集为 0.621 [0.523,0.703] / 0.536 [0.461,0.599]。扩展到全部位置，但仍只比较同域、浅轮分差完全相同的正反例，AUC 为 0.495 [0.462,0.532] / 0.539 [0.514,0.559]。区间按文档重抽样。让真实第五轮第一层 Q 重读历史，再投影到 A/B，全部位置的对应 AUC 为 0.534 / 0.507。[每个词、方向和最终选择](../../evidence/178/pairs.npz)

细分同一分差后，事后零分歧的组数很容易被高估。用浅轮分差和完整运动量任意查表，Wiki / PG 能放行 877 / 992 处。把这个量在同域同分差内随机互换，128 次的平均是 878 / 973，真实数均落在错配的 95% 区间内。仅用运动符号时真实为 315 / 321，错配均值 324 / 310。连续值可为某些词单独编号，以此拟合的面板内放行数不能证明可迁移性。[同等细分和错配](../../evidence/178/summary.json)

在另一语料校准 1% 误放率，将原分差与分差运动线性组合。Wiki 选择零运动系数，放行 129/1,536 处，2 处误放。PG 选择系数 1，放行 67/2,048 处，3 处误放。拒绝后要付第二次完整出口，另取上轮同一候选对需读 Coda 和两条词表行。计入条件费用后的矩阵比 0.968 / 0.900。即使额外读数和拒绝的出口都免费，也只有 1.038 / 1.014。关闭这个分差运动门槛；直接考察前八提名的不同新信息。固定历史的首选一致尚不涉及后继 KV 或采样。

冻结 Huginn `bb6621b65e90b6a4b9b29ef88dc83866d450470c`，WikiText-2 raw `b08601e04326c79dfdd32d625aee71d232d685c3`，E022 锁定的 8 个 PG-19 窗口。复用 E114/E125 的全部 3,584 个位置和真实分数。本机 CPU 用时 0.45 秒，零卡时。

~~~sh
OPENBLAS_NUM_THREADS=1 timeout 90 /tmp/attention-reader-venv/bin/python scripts/signed_gap_trajectory.py evidence/114/margins.jsonl evidence/125/capture.jsonl evidence/125/observations.npz evidence/125/envelopes.npz evidence/125/packing.json evidence/172/summary.json evidence/117/summary.json experiments/178-signed-gap-trajectory/protocol.md evidence/178/pairs.npz > evidence/178/summary.json
~~~
