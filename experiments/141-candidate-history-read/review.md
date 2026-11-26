# 已知哪个词在前文被预测过，仍难以算出它的深轮分数

固定当前四轮概率最高的 32 个词，读取每个候选在各个较早位置的两项事实。当时给它的浅轮概率是多少，后来它是否真的出现。每个历史源只保存前 32 的词 ID、概率及实际下一词。分别用 55 个原生输出端注意力头的严格过去权重聚合，允许各头对两项证据赋予不同权重。当前词的分数、排名、熵、名单质量及词 ID 偏置一同入模。原模型、前四轮、原始 KV 和输出矩阵全部沿用。每个估计分数与尾部一起重新归一化。[事前方案](protocol.md) · [原始逐词成绩](../../evidence/141/estimates.jsonl)

| 方法 | Wiki 教师 KL / 真实词 NLL | PG-19 教师 KL / 真实词 NLL | 相对四轮纠正 / 改坏的八轮首选，Wiki / PG |
|---|---:|---:|---|
| 原生四轮 | 0.38320 / 3.8692 | 0.41568 / 3.6704 | 0 / 0，0 / 0 |
| 只看当前分数及词身份 | 0.38295 / 3.8585 | 0.42050 / 3.6780 | 26 / 29，33 / 39 |
| 加均匀历史 | 0.38287 / 3.8588 | 0.42031 / 3.6777 | 23 / 28，31 / 38 |
| 等宽度，各头读倒序的过去 | 0.38349 / 3.8606 | 0.42074 / 3.6783 | 26 / 30，32 / 42 |
| **各头正确地址读过去** | **0.38273 / 3.8576** | **0.42079 / 3.6771** | 32 / 29，34 / 42 |
| 原生五轮 | 0.22285 / 3.7028 | 0.24345 / 3.5126 | 142 / 66，243 / 102 |
| 同样 32 词，给精确的八轮修正 | 0.13778 / 3.6233 | 0.14248 / 3.4050 | 442 / 0，708 / 0 |

与仅看当前读数相比，正确地址的 KL 变化为 −0.00022 [−0.00079,+0.00034] / +0.00029 [−0.00016,+0.00076]。对原生四轮为 −0.00047 / +0.00512，PG 的后一个差的逐篇配对区间为 [+0.00338,+0.00689]。可估计的修正离真实五轮仍差 0.15988 / 0.17735。结束这一组历史观测的拟合，未触发新域采集、自由生成或速度测试。把完全正确的 32 项分数加回去的实验仍具有很大空间，这批可见特征只回收理想 KL 改善的 0.19% / −1.87%。[分项与配对区间](../../evidence/141/summary.json)

该名单的最优加分有明确目标。给定浅轮 $q$、八轮 $p$、名单 $S$，每个名单内词 $j$ 的理想修正为 $\log(p_j/q_j)-\log(p(\bar S)/q(\bar S))$。真实预测器用当前可见特征给出 $\eta_j$，完整 KL 的变化精确为

$$
\log\!\left(q(\bar S)+\sum_{j\in S}q_j e^{\eta_j}\right)-\sum_{j\in S}p_j\eta_j .
$$

直接优化这个目标可同时改变组内排名和进入名单的总概率。96 篇训练文章 9,216 处与测试文章分别核查，2,451 个有足够校准观测的词有独立偏置。CPU 首次求解倒序控制在 180 次迭代后，正则化训练最优性误差上界仍为 0.00613。改用原四轮概率的 Fisher 矩阵对白化坐标预处理，同一损失、特征及正则化全部保留。四个解均在 14–17 次迭代完成，最优性间隙上界不超过 $3.9\times10^{-12}$。学习系数在独立测试前存盘，并重新载入评分。额外训练精度难以解释这组分数的缺口。[拟合目标与可复核算法](../../scripts/candidate_history_fit.py) · [系数](../../evidence/141/weights.npz)

若每个源用 32 个四字节 ID、32 个 BF16 概率和一个四字节的已揭晓词 ID，需要 196 B/源词。若把各头注意力权重写出一次再按名单聚合，仅权重暂存另有 110 B/源词/查询，读回、匹配和归约仍需支付。末端只改 32 项，原始浅轮词表可继续给后续词写入浅预测。当前采集中通过稠密张量精确模拟这些访问。评估均给定真实前缀。快速权重、神经缓存和浅轮排名构成三项对照。此读法未过预设质量线。

模型版本 bb6621b65e90b6a4b9b29ef88dc83866d450470c。WikiText-2 raw 版本 b08601e04326c79dfdd32d625aee71d232d685c3，PG-19 同 E114 八本固定书。训练采用 E020 首 96 篇的原生四、八轮冻结状态。逐文哈希、训练资产 SHA256、原生选择与完整似然核对见采集清单。S4000 采集 26.27 秒，硬限 100 秒，不因 CPU 求解重跑。临时特征 187,603,600 字节。预处理后的 CPU 拟合及评估 5.50 秒，系数文件 107,354 字节。[原始版本、文档及数值核查](../../evidence/141/capture.jsonl) · [特征读取](../../scripts/candidate_history_read.py)

独立用 E140 存下的 65,536 维原始词表重建 896 个位置的四种拟合输出和理想输出。首次复核发现理想输出在两个位置上遇到 BF16 教师并列，先减再加浅轮分数会使并列相差一个双精度舍入单位。保存理想分布时直接使用教师对数概率，并列按原生词 ID 次序取首。修正后的 4,480 次核对全部选中同一首词。与逐词直接归一化对比，KL 最大绝对偏差为 $7.22\times10^{-6}$，真实词 NLL 为 $2.26\times10^{-5}$。四个可部署估计的首词在首次与最终复核均一致。[全词表核查](../../evidence/141/verification.json) · [复核程序](../../scripts/candidate_history_audit.py)

~~~sh
export PYTHONPATH=../looped-rope-quant/hf4 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
timeout 40s /usr/bin/python scripts/candidate_history_read.py --check
/usr/bin/python scripts/candidate_history_fit.py --check
OMP_NUM_THREADS=6 timeout --kill-after=2 100s /usr/bin/python -u scripts/candidate_history_read.py ../looped-rope-quant/assets ../looped-rope-quant/pg19.json evidence/132/sources.jsonl evidence/114/margins.jsonl scratch/control020-training.pt evidence/020/train_panel.json scratch/candidate-read-141 evidence/141/capture.jsonl
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 timeout 155s /usr/bin/python -u scripts/candidate_history_fit.py evidence/141/capture.jsonl evidence/132/sources.jsonl scratch/candidate-read-141 evidence/141/weights.npz evidence/141/estimates.jsonl
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 timeout 45s /usr/bin/python scripts/candidate_history_audit.py evidence/140/capture.jsonl scratch/sparse-scores-140 evidence/141/capture.jsonl scratch/candidate-read-141 evidence/141/weights.npz evidence/141/estimates.jsonl > evidence/141/verification.json
timeout 40s python3 scripts/candidate_history_report.py evidence/141/estimates.jsonl evidence/141/capture.jsonl evidence/132/sources.jsonl evidence/141/weights.npz > evidence/141/summary.json
~~~
