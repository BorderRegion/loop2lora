# 浅轮风险确实能排序，完整读出后的补算价格限制了收益

在 E155/156 的 2,048 个固定前缀上，给当前词的末四轮、真正的前四轮以及可接续至校准末五轮的预备状态共享大矩阵读取。未收额外活跃行的运算与 KV 费用。可以追加 1、3、4 次 Core，分别得到校准末五轮、原生七轮、原生八轮。若决定依赖当前完整词表，补算的词要另读 Coda 和输出头 2,273,525,760 字节。下表给各语料所有位置都能看见教师，跨文任意分配、在所有预算中择优，能达到的最高等 KL 逻辑矩阵字节比。比较方是可行的普通深度及已有末四/五轮入口混合。

| 可购买的真实输出 | 免费在第一次读出前决定，Wiki / PG | 付第二次读出，Wiki / PG |
|---|---:|---:|
| 末五轮 | 1.10642 / 1.10075 | 1.07702 / 1.06838 |
| 原生七轮 | 1.10099 / 1.09110 | 1.07544 / 1.06458 |
| 原生八轮 | 1.20209 / 1.17159 | 1.16604 / 1.13547 |
| 三种都可选 | 1.24978 / 1.20544 | 1.19457 / 1.15372 |

每个位置的可行成本–KL 下凸包由相邻行动产生边。把所有位置的边按每字节改善从大到小合并，得到任意预算下含随机化的最优。参考曲线同为分段线性，两条曲线每段的等质成本比为分式线性，最大值出现在端点或参考质量交点。两域两种读出条件在最优点分别用独立的逐词线性规划复核。若目标固定为现行校准末五轮的质量，即使三种补算都允许，付第二次读出的上限仅 1.11659× / 1.10139×。任何一类方法的上限均只覆盖指定的精确历史、动作及价格。[逐预算最优点、独立 LP 和固定目标价](../../evidence/159/frontier.json)

用隔离的 16 篇 WikiText train、1,536 处校准。在线只读本词浅轮分数与严格过去四词已经完成的深浅分歧，其中包括它们给当前两名候选分差的改动。阈值事先取各算法训练风险的第 75 百分位。浅轮特征在两域付费 23.34% / 30.18%，KL 为 0.10325 / 0.07369；加入历史后付费 28.71% / 34.47%，KL 为 0.09016 / 0.06164。付费率也增加，逐域等 KL 比为 0.96816× / 1.00065×。让比较方在每个语料同时配平 KL、原文 NLL、教师首选，并使用相同固定阈值菜单中的分差、熵与浅轮回归后，历史信号的理想矩阵比仅 **1.02368×**。相同真实历史、不同词的分歧对排序有信息，未触发实速或扩模。[已保存训练系数、阈值与逐词风险](../../evidence/159/signals.jsonl)

关闭单次付费救回末五轮和这组历史风险回归。适合进一步定价的机制是用补算时的权重为后继词预付可延续的原生状态。模型 `bb6621b65e90b6a4b9b29ef88dc83866d450470c`，WikiText-2 raw `b08601e04326c79dfdd32d625aee71d232d685c3`，PG-19、上下文及种子由 E158 清单固定。CPU 单线程信号采集 12.66 秒，全程无卡时。首次复算时 FP64 与原设备浅轮 KL 差异超过临时采用的 $2\times10^{-6}$ 检查，改回 E158 此类复核的 $2\times10^{-5}$ 标准，实际最大差 $2.93\times10^{-6}$。阈值、动作和原始质量沿用原方案。[事前预案](protocol.md) · [信号构造](../../scripts/completion_signals.py) · [前沿复算](../../scripts/completion_frontier.py)

~~~sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 timeout -k 3 90 /usr/bin/python -u scripts/completion_signals.py scratch/shared-log-odds-158.npy evidence/158/manifest.json experiments/159-selective-completion/protocol.md evidence/159/signals.jsonl
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 timeout 90 /tmp/attention-reader-venv/bin/python scripts/completion_frontier.py evidence/159/signals.jsonl evidence/156/entries.jsonl evidence/155/entries.jsonl evidence/156/summary.json evidence/117/summary.json evidence/158/manifest.json experiments/159-selective-completion/protocol.md > evidence/159/frontier.json
~~~
