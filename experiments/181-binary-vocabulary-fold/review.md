# 两组之间的一次分数调整可消去七成四至八轮的输出 KL

这里的读取优势以 BF16 普通深度和合并 LoRA 为对照。E183 在相同位置补齐常规低位权重，普通四位八轮已优于 BF16 四轮加理想二分。改用四位四轮、幅度跨域固定，要在两域保住 1.15 倍，沿用自由幅度的最优成员可额外支付 0.117 GB/词；把成员对准部署幅度重新求最优则为 0.193 GB/词。[普通低位对照](../183-quantized-membership-lookahead/review.md) · [固定增益和受限候选](../187-shortlist-membership/review.md)

Huginn 同一真实前缀的四轮分布为 $p$，八轮为 $q$。向词表子集 $S$ 的所有 logits 加同一实数 $\delta$。记 $P=p(S), Q=q(S)$。完整词表 KL 的变化精确等于

$$
\log(1-P+P e^\delta)-Q\delta.
$$

对 $\delta$ 求导得最优值 $\operatorname{logit}Q-\operatorname{logit}P$，能消去的 KL 恰为 $D_\mathrm{KL}(\mathrm{Bern}(Q)\Vert\mathrm{Bern}(P))$。所有组可实现的 $(P,Q)$ 是向量 $(p_i,q_i)$ 的子集和。其凸包是这些线段的闵可夫斯基和；伯努利 KL 关于两种概率联合凸，最大值必有一个落在顶点。顶点沿某方向最大化线性函数，所以取入的词满足 $a p_i+b q_i>0$，对应似然比阈值；补集给相同的 KL。排序后遍历并列值的边界即可求全局最优。56 组小词表穷举验证误差小于 $1.2\times10^{-15}$，896 个真实前缀直接改写 65,536 个分数核对后，最大绝对误差 $1.06\times10^{-13}$。该阈值原理在统计检测的量化理论中已有研究。[原理先例](https://arxiv.org/abs/math/0608556) · [对照和限制](protocol.md)

| 分组与打分办法 | Wiki 教师 KL | PG-19 教师 KL |
|---|---:|---:|
| 原生四轮 | 0.36691 | 0.42084 |
| 普通四轮合并 LoRA 加 E180 时序 | 0.24405 | 0.30747 |
| 原生五轮 | 0.21011 | 0.25130 |
| 原生六轮 | 0.11200 | 0.13210 |
| 事后最优组员和增益 | 0.09775 | 0.12060 |
| 同样最优组员，增益固定为另一语料校准值 | 0.15126 | 0.16721 |
| 仅按当前分数排序，免费给每处最佳阈值和增益 | 0.26561 | 0.31676 |
| 仅按三至四轮的分数变化排序，同样给最佳阈值和增益 | 0.26799 | 0.32197 |
| 在词之间置换这个变化，同样先知选阈值 | 0.28784 | 0.33978 |
| 用过去的真实两轮自行选组，免费给八轮组质量 | 0.31775 | 0.37718 |
| 用过去两轮自行选组、增益倍率从另一语料拟合 | 0.36779 | 0.42206 |

事后最优分组在八轮中要抬高的词数中位为 13,262.5 / 12,203.5。上调组的四轮概率质量中位数为 0.305 / 0.273，八轮为 0.664 / 0.656。每个词只需两个修正档位，成员名单却能携带大量上下文信息。单个调整量从另一语料带来时，对上调组加 1.730 / 1.615 logits，即保留完全先知 KL 改善的 80.1% / 84.5%。这一幅度归因是事后追加的小型 CPU 检查；它的组员仍由每个被测位置的八轮提供。[增益与组员分解](../../evidence/181/membership.json)

在 E180 完整固定控制的同 KL 矩阵包络上，完全先知分组若免费得到，相当于 1.435 / 1.420 倍；固定增益后为 1.271 / 1.309 倍。后者若要留出 1.15 倍，两域额外矩阵预算最多 1.791 / 2.343 GB/词。四轮只按实时分数排序，即使阈值和增益都免费准确，也已输给同价合并四轮时序。过去分数变化更差，获取第三轮完整输出还需要 2.274 GB 的尾段矩阵。关闭两种顺序的调参。能否廉价取得语境特异的词表组员仍未解决。[逐词概率质量、阈值、词数与输出](../../evidence/181/positions.jsonl) · [强基线和两个成本口径](../../evidence/181/summary.json)

上游冻结 Huginn bb6621b65e90b6a4b9b29ef88dc83866d450470c、WikiText-2 raw b08601e04326c79dfdd32d625aee71d232d685c3、PG-19 清单 df092833f5f1497441d38f6a9866bb23d836607b30f396411db1d2c0d2664d56。使用每四个位置预定一个的 E140 同一面板，Wiki 384 处、PG 512 处。原始 BF16 logits 逐文件 SHA 在 E140。远端 CPU 单线程 39.29 秒，峰值 139.15 MB，零 GPU 时间。

理想成员有一个直接的参数化。设 $u_4,u_8$ 是最终归一化后、进入同一词表头的两个向量，词表行 $w_i$。在输出乘法舍入前，$\log(q_i/p_i)=w_i^\top(u_8-u_4)+c$，其中 $c$ 与词无关。于是理想组在词向量空间中是一个半空间。E181 的精确数值排序用已舍入的原始 BF16 logits。若有廉价的当前词方向估计，计算词表符号可与原读出同批；单独再读全套 BF16 词表头为 0.692 GB/词。在已经达到本文固定增益和理想成员质量的条件下，再单读词表头后，预测方向的矩阵预算至多 1.099 / 1.651 GB/词。当前实际的三至四轮方向与异域掩码都没有这项质量。[相近前缀之间能否复用理想组](../182-transferred-vocabulary-groups/review.md)

~~~sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 timeout -k 3 120 /usr/bin/python -u scripts/binary_vocabulary_fold.py evidence/140/capture.jsonl scratch/sparse-scores-140 evidence/180/positions.npz evidence/180/summary.json evidence/117/summary.json experiments/181-binary-vocabulary-fold/protocol.md evidence/181/positions.jsonl > evidence/181/summary.json
OPENBLAS_NUM_THREADS=1 timeout 30 /tmp/attention-reader-venv/bin/python scripts/binary_membership_price.py evidence/181/positions.jsonl evidence/181/summary.json evidence/180/summary.json > evidence/181/membership.json
~~~
