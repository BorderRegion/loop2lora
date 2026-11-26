# 保留前两轮的收益在普通六轮对照上复现，直接晚入在同样五次扫描下更好

冻结 Huginn，在八篇新 WikiText test 文章和 PG-19 八本已用书的非重叠新窗口各测 1,024 个位置，每段 128 词。所有位置使用相同的原生七轮严格过去。当前词先做 $p$ 个真循环，从 $p+3$ 轮继续到第七轮，三条路径都要五次权重扫描。连续末五轮对应 Late Entry 在 Huginn 上从预训练模型的标准初态直接进入晚轮的定义。原论文另有联合微调及多词验证；这里考察的是冻结单词读出的这部分机制。[原作附录 H](https://arxiv.org/html/2611.24576v1) · [预案与输入定义](protocol.md)

| 当前词的五次扫描，相对八轮教师 KL，越小越好 | WikiText | PG-19 |
|---|---:|---:|
| 普通五轮 | 0.30025 | 0.27319 |
| 普通六轮（六次扫描） | 0.16018 | 0.14593 |
| 保留前两轮，接 5、6、7 | 0.13870 | 0.11305 |
| 保留第一轮，接 4、5、6、7 | 0.11421 | 0.09217 |
| **连续末五轮 3、4、5、6、7** | **0.10265** | **0.08038** |
| 给连续末五轮校准逐通道入口 | 0.09640 | 0.07779 |
| 给连续末五轮校准逐通道和秩 32 入口 | 0.09456 | 0.07781 |
| 给两真三晚同样的秩 32 入口 | 0.13463 | 0.11262 |
| 普通七轮 | 0.05667 | 0.04821 |

未校准的两真三晚相对连续末五轮多 0.03605 / 0.03267 KL，按文档配对重抽样的区间分别为 [0.02893,0.04381] / [0.02514,0.04097]。连续末五轮同时胜在原文 NLL，3.40404 / 3.84312 对 3.44936 / 3.87322，教师首选命中为 835 / 833 对 810 / 790。相对普通原生混合，两真三晚的三指标等质字节比看似 1.24263×；加入同为 20.227 GB 的已有连续末五轮就降到 **1.00000×**。相同训练分区、同等入口容量也没有逆转顺序。秩 32 入口本身约 1.09 MB，直接晚入加它后对未加的连续末五轮及原生混合，理想等质字节比仅 1.04421×。[逐词证据](../../evidence/155/entries.jsonl) · [两域共同策略与配对区间](../../evidence/155/summary.json) · [实际 FP16 系数](../../evidence/155/entry-weights.npz)

事后在 CPU 再给当前路由全部教师信息。每个位置可从九条已实算的路径任选一条，即三个插入位置各有原样、逐通道、秩 32 三种入口。由于严格过去由同一原生历史供给，选哪个当前分布不会改变后面的历史。在给定前缀的 KL 上逐处取最小就是这个有限动作集的精确最优。两域降到 0.06940 / 0.06005。全部路由和入口开销已免收，相对可执行的连续末五轮及其固定校准、原生混合，逐语料等 KL 字节比仍至多 **1.12926× / 1.11076×**。对于这一具体逐词最小 KL 选择，其实际 NLL 和首选数也纳入共同配平时，字节比为 1.13506×。这不是任意隐藏状态或任意新观测的上界。[精确选址与成本程序](../../scripts/middle_entry_report.py)

结束当前分割点和这套入口路由的训练及计时。若保持两真三晚已达到的质量，已有方法每词 20.227 GB 即够。在相同带宽、权重主导且额外计算免费的模型里，要让新方法达到 1.15×，每词最多 17.589 GB，必须从五次固定读取中实际省出约 2.638 GB；四次扫描的 16.953 GB 则剩约 0.636 GB。这个预算对当前质量和已有五扫描参考有效，换成四次扫描还要与连续末四轮直接比较。物理行宽、分槽 KV 和自由生成的实付收益仍未测量。

训练为与测试分开的 16 篇 WikiText train、1,536 处。全部三个真实跳跃入口恢复原生七轮的完整词表，逐元素相同。显式双精度注意力增量复核的最大相对差小于 $7.0\times10^{-7}$，含 BF16 归约时的最大输出相对差 0.00418。拟合时 FP32 BLAS 构建 Gram 报过一次浮点警告，有限值与独立的落盘系数复核见下方。模型 `bb6621b65e90b6a4b9b29ef88dc83866d450470c`，WikiText-2 raw `b08601e04326c79dfdd32d625aee71d232d685c3`，PG-19 源和每个新窗的词 ID、起始位置、指纹均已保存。单 S4000，Torch 2.11.0.post1、Transformers 4.57.3，采集和拟合共 34.12 秒。[采集与入口拟合](../../scripts/middle_entry.py) · [数值复核的预案](numeric-audit.md)

独立复核重新计算全部 1,536 个训练位置的输入和目标，直接用 FP64 内积逐样本核对四列 Gram，最大相对差 $1.17\times10^{-7}$。用实际落盘的 FP16 系数检验两组输入各 11 个通道、8 个输出坐标的原始正规方程，最大相对残差 $8.77\times10^{-5}$。复核 19.00 秒。数值预案中的八篇为每域八篇，独立质量测试实际合计十六篇。[原始双精度核验](../../evidence/155/verification.json) · [复核程序](../../scripts/middle_entry_audit.py)

~~~sh
PYTHONPATH=../looped-rope-quant/hf4 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 timeout -k 4 145 /usr/bin/python -u scripts/middle_entry.py ../looped-rope-quant/assets ../looped-rope-quant/pg19.json scratch/wikitext-train-b08601e.parquet evidence/151/outcomes.jsonl evidence/151/calibration.json experiments/155-middle-entry/protocol.md evidence/155/entry-weights.npz evidence/155/entries.jsonl
OPENBLAS_NUM_THREADS=1 /tmp/attention-reader-venv/bin/python scripts/middle_entry_report.py evidence/155/entries.jsonl evidence/155/entry-weights.npz evidence/151/outcomes.jsonl evidence/152/summary.json experiments/155-middle-entry/protocol.md > evidence/155/summary.json
PYTHONPATH=../looped-rope-quant/hf4 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 timeout -k 4 70 /usr/bin/python -u scripts/middle_entry_audit.py ../looped-rope-quant/assets scratch/wikitext-train-b08601e.parquet evidence/155/entries.jsonl evidence/155/entry-weights.npz experiments/155-middle-entry/numeric-audit.md evidence/155/verification.json
~~~
