# 真实的 32 个深轮概率能帮助名单外的词，上一次变化的读出输给原生四轮

冻结 Huginn，在 E140 的相同 896 个给定前缀上，用另一语料的成对词表快照做岭回归。每处用该处四轮列出的 32 个词作为观测坐标。WikiText 测试窗的字典来自 512 个 PG-19 位置，书籍上的字典来自 384 个 WikiText 位置。包含 16 篇文章和 8 本书。两份面板都曾用于机制研究。下表给八轮分布到结果的前向 KL，单位 nat，越低越好。[预案](protocol.md) · [逐词观测和对照](../../evidence/148/positions.jsonl) · [配对结果](../../evidence/148/summary.json)

| 用于推断的输入及输出 | WikiText | PG-19 |
|---|---:|---:|
| 原生四轮 | 0.36691 | 0.42084 |
| 仅用当前 32 个对数概率做稠密校正 | 0.45352 | 0.47091 |
| 仅用这 32 词的三至四轮变化 | 0.39060 | 0.44205 |
| 当前值和变化一起 | 0.46443 | 0.48552 |
| 在校准文内错配变化后一起使用 | 0.46157 | 0.48906 |
| 给予准确 32 个概率，保留浅轮尾部条件分布 | 0.11865 | 0.14970 |
| 给予准确 32 个概率，再用它们重建尾部 | 0.10537 | 0.13081 |
| 原生五轮 | 0.21011 | 0.25130 |
| 原生六轮 | 0.11200 | 0.13210 |

八轮的 32 个真值包含归一化信息。给回这些概率及剩余总质量后，全部 KL 来自名单外的条件分布。按文档配对，尾部重建带来的 KL 差为 −0.01328 [−0.01785, −0.00908]、−0.01889 [−0.02472, −0.01337]。两域的相对改善 11.19%、12.62%，均低于预定 20%。特权臂样本均值接近六轮，二者差的区间都包含零。可执行的联合读出相对直接四轮，真实词 NLL 从 3.7433/3.6149 升至 3.8404/3.6574，八轮首选命中从 267/384、324/512 降至 248/384、303/512。结束这组字典及观测的调参。[四轮前 32 的固定支持最优界](../140-any-sparse-scores/review.md) · [从缺测坐标重建快照的方法](https://opg.optica.org/josaa/abstract.cfm?uri=josaa-12-8-1657)

按 BF16 全扫描校准词表差字典，比较两个语料时每词需分别读取 67.11 MB、50.33 MB，尚有坐标提取及系数求解。原生四轮含输出为 16.953 GB 矩阵，五轮为 20.227 GB。以五轮质量为目标，要有 1.15× 的逻辑字节比，新增矩阵预算约 636 MB。可执行臂在质量比较中出局，未计部署时延。远端四线程 CPU 用时 30.84 秒，预定上限 150 秒。[原生矩阵账本](../../evidence/131/bounds.json)

模型 `bb6621b65e90b6a4b9b29ef88dc83866d450470c`，WikiText-2 raw `b08601e04326c79dfdd32d625aee71d232d685c3`，PG-19 八本来自 E140 固定窗。原始首行保存两份数据 SHA256、捕获文件及参照校验和。运行环境 NumPy 1.25.0。[拟合实现](../../scripts/vocabulary_observations.py) · [汇总实现](../../scripts/vocabulary_observations_report.py)

~~~sh
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 timeout -k 3 150 /usr/bin/python scripts/vocabulary_observations.py evidence/140/capture.jsonl evidence/140/positions.jsonl scratch/sparse-scores-140 evidence/148/positions.jsonl
python3 scripts/vocabulary_observations_report.py evidence/148/positions.jsonl evidence/140/positions.jsonl evidence/131/bounds.json > evidence/148/summary.json
~~~
