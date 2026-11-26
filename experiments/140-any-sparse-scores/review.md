# 自由选择的 32 个词足以跨过六轮的分布质量，浅轮前 32 的主要损失在分数估计

从固定 Huginn 前缀分组抽取 WikiText 384 处、PG-19 512 处。对每处都允许查看八轮的整个分布，在 65,536 个词中任选八个或三十二个词，赋予任意 logit 改动。每处分别给出了一个确实达到的解和覆盖所有支持集合的全局下界，间隙不超过 0.000200 nat。表内是给定前缀的全词表教师 KL，越小越好。[每个位置可达的词 ID、浅轮排名和证书](../../evidence/140/positions.jsonl) · [事前定义](protocol.md)

| 选择哪几个词及如何改分 | WikiText | PG-19 |
|---|---:|---:|
| 原生四轮 / 五轮 / 六轮 | 0.36691 / 0.21011 / 0.11200 | 0.42084 / 0.25130 / 0.13210 |
| 任意 8 词和任意分数，全局最优区间 | [0.12014, 0.12027] | [0.14424, 0.14438] |
| 四轮前 8，给它们精确分数 | 0.18155 | 0.23527 |
| 任意 32 词和任意分数，全局最优区间 | **[0.07181, 0.07195]** | **[0.08411, 0.08424]** |
| 四轮前 32，给它们精确分数 | 0.11865 | 0.14970 |
| 三到四轮变化选 32，给它们精确分数 | 0.15689 | 0.19629 |
| 严格过去的有符号错词计数与当前概率一起选 32，给它们精确分数 | 0.25731 | 0.27993 |
| 四轮前 32，实际沿用一次各词的对数概率变化 | 0.51406 | 0.63623 |

表中区间端点向外取整。任意八词在这两个有限面板上的最优均值与真实六轮仍有约 0.008 / 0.012 KL 差距，逐篇重抽样区间含零。任意三十二词的可达解分别比六轮低 0.04006 [0.02496, 0.05623] / 0.04787 [0.03602, 0.06185]。直接取四轮前 32、只向教师要分数，与六轮均值的差只有 +0.00665 / +0.01759。把三到四轮的逐词对数概率变化直接当下一段修正，会把完整分布推得比四轮更远。观察到的深度变化地址同样不及当前概率排名。转向在便宜名单中估计分数，停止对这种变化排序调阈值。[分项成绩及区间](../../evidence/140/summary.json)

在求解器给出的 32 词解中，只有约 52.8% / 51.7% 处于当时的四轮前 32。浅轮排名超过 128 的词分别有 2,389/12,288、3,272/16,384 项。近最优解可能有多个，这些排名只描述逐处保存的那组解。总 KL 会受到不少中低概率词的影响。词表头的实际执行、候选分数和自生成前缀都需要另外验证。此处用四、五、六、八轮对同一前缀的原始选词和似然计量。

PG-19 第 24553 号书的固定窗口位置 208 是一个事后选出的例子。作者写到 “the method of the Creator's temporal”，接下去用的是 “government”。四轮把 “power” 放在第一，把 “government” 排到第 90。五轮、六轮仍首选 “power”，八轮才选 “government”。若只给浅轮前 32 的精确概率，KL 为 1.689。预算同为 32，允许在整个词表挑选，保存的解选回原文词，KL 为 0.284。限定这 896 处中八轮与原文同词、浅轮排名在 32 外、而且两个近似选出不同结果，符合这组条件的样本仅此一处。它展示了机制，频率按上方全体记录计算。[原词与版本](../../evidence/140/witness.json) · [原生各深度的选择](../../evidence/132/sources.jsonl)

## 全词表的条件最优界

给定名单 $S$，把其余词合成一个“其他”类别，记合并后的分布为 $p^+,\hat q^+$。只修改 $S$ 内的原始分数时，KL 的链式法则给出

$$
D(p\Vert\hat q)
= D(p^+\Vert\hat q^+) + p(T)D\big(p(\cdot\mid T)\Vert q(\cdot\mid T)\big),\qquad T=\bar S.
$$

第一项是给名单内每个词和“其他”估分造成的损失，有正确分数就能降到零。第二项只取决于名单外部保留下来的相对概率，对这个名单上的任意估分函数都相同。用它可以分别量出重新选词以及改变打分能回收多少 KL。

设 $p$ 为八轮、$q$ 为四轮，$T$ 为没有独立改分的词。给其余词目标概率 $p_j$ 后，尾部的最佳分布为 $q_jp(T)/q(T)$。对全词表选址等价于从非负广义 KL 项 $d_j(c)=p_j\log(p_j/(cq_j))-p_j+cq_j$ 中去掉最大的 $K$ 项，再对标量 $c$ 最小化。给定一组词，缩放 $c=p(T)/q(T)$ 立刻给出可达解。为涵盖区间内部可能出现的不同支持，取 $-\log c$ 的切线。每个支持的切线下界关于 $c$ 是仿射函数，所有这些函数的最小值是凹的，因此区间最小值在端点。配合对数区间的插值余项给出全局下界，即使最优词集随 $c$ 改变也成立。数据上的区间求值次数中位数为 12–14，每处最多 28 次。常规的信息投影理论和删减散度有数学先例，公式在这里用于约束深浅循环的稀疏 logit 修正。[全局求解与小词表穷举](../../scripts/sparse_score_bound.py) · [Csiszár 的 I-divergence](https://web.mit.edu/course/6/6.291/www/handouts/csiszar_Idiv.pdf)

Huginn 版本 bb6621b65e90b6a4b9b29ef88dc83866d450470c，WikiText-2 raw 版本 b08601e04326c79dfdd32d625aee71d232d685c3。PG-19 采用 E114 的八个窗口。S4000 采集 20.82 秒，硬限 75 秒。三、四、八轮采样 logit 无损保存 BF16 位型，暂存 352,327,824 字节。CPU 单线程求解 100.81 秒，硬限 240 秒。四与八轮首选逐词复现，采样四轮 KL 与原生 FP32 读出误差在 $10^{-5}$ 内。81 个小词表问题枚举了所有支持，另逐实例核对最优概率的归一化和直接 KL。另取两语料各三处、两种预算，用独立的固定网格和逐词直接求和重验 12 个完整词表问题，网格界宽最多 0.0000720，各自与自适应证书相交。此实验是在既有公开测试面板上做机制研究。[独立网格](../../evidence/140/verification.json) · [文档与采样指纹](../../evidence/140/capture.jsonl) · [提取程序](../../scripts/sparse_score_capture.py) · [复算程序](../../scripts/sparse_score_report.py)

~~~sh
OPENBLAS_NUM_THREADS=1 /tmp/attention-reader-venv/bin/python scripts/sparse_score_bound.py check
export PYTHONPATH=../looped-rope-quant/hf4 OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1
timeout --kill-after=2 75s /usr/bin/python -u scripts/sparse_score_capture.py ../looped-rope-quant/assets ../looped-rope-quant/pg19.json evidence/132/sources.jsonl evidence/114/margins.jsonl scratch/sparse-scores-140 evidence/140/capture.jsonl
OMP_NUM_THREADS=1 timeout 240s /usr/bin/python -u scripts/sparse_score_bound.py solve evidence/140/capture.jsonl evidence/132/sources.jsonl scratch/sparse-scores-140 evidence/140/positions.jsonl
OMP_NUM_THREADS=1 timeout 40s /usr/bin/python scripts/sparse_score_bound.py audit evidence/140/capture.jsonl evidence/140/positions.jsonl scratch/sparse-scores-140 > evidence/140/verification.json
timeout 40s python3 scripts/sparse_score_report.py evidence/140/positions.jsonl evidence/140/capture.jsonl evidence/132/sources.jsonl > evidence/140/summary.json
~~~
