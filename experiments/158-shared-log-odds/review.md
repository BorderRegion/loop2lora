# 两个上下文共用的最佳分数能精确求解，从别处取到这组分数仍然很难

固定冻结 Huginn 的末四轮输出 $s_i(v)$ 和八轮教师 $p_i(v)$。两篇文章在当前词相同的两个位置，允许对全部 65,536 个下一词共用任意加分 $b_v$。每个位置仍有自己的浅层分布，输出为 $q_i(v)=s_i(v)\exp(b_v)/Z_i$。两处浅层首两名的分差若完全相等，共用加分会把这个分差向同一方向推。这个限制可以在完整词表上定量求解。

取均值前的 KL 和，关于 $b_v$ 的导数为 $q_1(v)+q_2(v)-p_1(v)-p_2(v)$。损失凸，最优时每词的两处预测质量之和必须等于 $m_v=p_1(v)+p_2(v)$。共享偏置还要求两处概率比保留原来上下文比值，乘以一个与词无关的常数。令 $d_v=\log(s_1(v)/s_2(v))$，由此得到

$$
q_1(v)=m_v\,\sigma(d_v+\eta),\qquad q_2(v)=m_v-q_1(v),\qquad
\sum_v m_v\,\sigma(d_v+\eta)=1 .
$$

固定模型的所有概率均为正，最后一个式子的左侧严格递增，从 0 到 2，存在唯一实根。两处分布因此唯一，偏置只差一个共同常数。给四篇校准文本时同样只需求三个独立的行归一化量。该结论使用经典的边际矩阵缩放；原文研究了固定边际下的信息投影。[I 投影](https://web.mit.edu/course/6/6.291/www/handouts/csiszar_Idiv.pdf) · [逐位置求解](../../scripts/shared_log_odds.py)

| 测试上下文如何配对 | WikiText 原样 → 该对最优 KL | PG-19 原样 → 该对最优 KL |
|---|---:|---:|
| 不同文档、相同当前词 | 0.15316 → 0.01505 | 0.10353 → 0.01020 |
| 相同一组位置，重新组合为不同当前词 | 0.15316 → 0.00681 | 0.10353 → 0.00393 |

WikiText 233 对、PG-19 234 对，两个位置来自不同文档，合计覆盖 934/2,048 处。每对均可事后看见教师、拥有独立的任意共享分数。同词对最优去掉 90.18% / 90.15% KL，异词对反而去掉 95.55% / 96.21%。实测教师词表概率重叠系数，同词对为 0.2221 / 0.1830，错开位置后为 0.0702 / 0.0526。两个分布质量集中在不同候选上时，一张全宽偏置可以分别照顾各自候选。若同词的不同对强制共用一组真实偏置，约束会更强。把未配对处全部视为免费精确时，整个面板对于任意每词固定偏置的 KL 下界为 0.00685 / 0.00466，这个界仍给训练质量留下很大空间。[配对与逐项最优误差](../../evidence/158/odds.jsonl) · [概率重叠复核](../../evidence/158/amplitude.json)

再用 16 篇 WikiText train 中的 24 个常见输入词，为每个词从四篇不同训练文各取一处，精确求最佳共享表并存为 FP16。新 WikiText 命中 299/1,024 个位置，新 PG-19 命中 182/1,024，未命中沿用原样。实际全体结果如下。

| 可用的词表分数 | WikiText KL | PG-19 KL |
|---|---:|---:|
| 直接末四轮 | 0.15858 | 0.12262 |
| 跨文真地址、全量修正 | 0.17101 | 0.12995 |
| 跨文真地址、半量修正 | 0.16001 | 0.12429 |
| 置换地址、全量修正 | 0.17554 | 0.13438 |

全量相对末四轮的逐篇配对差区间为 [+0.00910,+0.01543] / [+0.00608,+0.00864]。表只对 24 个地址分配 3 MiB，命中读 131,072 字节。普通末四轮就能在两域三个指标同时配平实测全量、半量结果。[实际 FP16 表](../../evidence/158/bias.npz) · [质量及成本](../../evidence/158/summary.json)

事后用原始分布给每个命中位置免费选择任意 $a\in[0,1]$，方向固定为实存的校准偏置。损失导数为 $E_{q_a}b-E_pb$，二阶导数为 $\operatorname{Var}_{q_a}(b)$，用单调求根和区间边界可得这整段上的最小值。全域的理想 KL 为 0.15492 / 0.12216，连查表费用一起免收后，分别与已有普通深度及已测入口策略配平 KL，字节比至多 **1.00568× / 1.00001×**（后一数向上取整到五位小数）。终止给该组跨文固定方向调幅和扩表。更丰富的上下文观测、其他估计器或对量化模型的结论不在这个条件界内。[附加预案](amplitude.md) · [逐处强度证据](../../evidence/158/amplitude.json)

完整词表的两个 BF16 见证对已经保存。CPU 复核对它们做交替行列缩放，和标量求根得到的逐位置 KL 最大差 $1.1\times10^{-14}$。所有同词对的行和误差小于 $8.3\times10^{-15}$。正式预测之前已将每个测试位置的浅轮 KL、原文 NLL、被选词与 E156 逐项核对。模型 `bb6621b65e90b6a4b9b29ef88dc83866d450470c`，WikiText-2 raw `b08601e04326c79dfdd32d625aee71d232d685c3`，PG-19 原书哈希、所有词 ID 和随机种子均随清单存档。单 S4000 采集 30.25 秒，CPU 主计算 20.13 秒，重叠与强度复核 4.85 秒。这些实验评价给定前缀的分布，尚无自由生成或墙钟收益。[原始见证](../../evidence/158/witness.npz) · [版本及输入](../../evidence/158/manifest.json) · [事前预案](protocol.md)

~~~sh
PYTHONPATH=../looped-rope-quant/hf4 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 timeout -k 4 65 /usr/bin/python -u scripts/shared_log_odds_collect.py ../looped-rope-quant/assets ../looped-rope-quant/pg19.json scratch/wikitext-train-b08601e.parquet evidence/155/entries.jsonl evidence/156/entries.jsonl experiments/158-shared-log-odds/protocol.md scratch/shared-log-odds-158.npy evidence/158/manifest.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 timeout -k 3 150 /usr/bin/python -u scripts/shared_log_odds.py evidence/158/manifest.json scratch/shared-log-odds-158.npy evidence/156/entries.jsonl experiments/158-shared-log-odds/protocol.md evidence/158/bias.npz evidence/158/witness.npz evidence/158/odds.jsonl
OPENBLAS_NUM_THREADS=1 /tmp/attention-reader-venv/bin/python scripts/shared_log_odds_report.py evidence/158/odds.jsonl evidence/158/manifest.json evidence/158/bias.npz evidence/158/witness.npz evidence/156/entries.jsonl evidence/155/entries.jsonl evidence/156/summary.json experiments/158-shared-log-odds/protocol.md > evidence/158/summary.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 timeout -k 2 30 /usr/bin/python -u scripts/shared_log_odds_audit.py scratch/shared-log-odds-158.npy evidence/158/manifest.json evidence/158/odds.jsonl evidence/158/bias.npz evidence/158/summary.json evidence/156/summary.json experiments/158-shared-log-odds/amplitude.md evidence/158/amplitude.json
~~~
