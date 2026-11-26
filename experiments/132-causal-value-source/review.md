# 新 V 的收益主要来自严格过去的位置，错配内容大幅削弱效果

固定第四轮的键，当前 Q 随每条路径自身演化。把新值带来的注意力变化按源词到查询词的距离分开。每个部分轮四层合计选 110 个查询头，每层更新 9,216 个 FFN 神经元。下表为连续两个部分轮后，原生八轮教师对实际全词表输出的 KL。[事前预算](protocol.md) · [逐词选择、分差与独立核查](../../evidence/132/sources.jsonl) · [汇总及价格](../../evidence/132/summary.json)

| 哪些源词给出新 V | WikiText KL | PG-19 KL | 相对全新 V 的 KL 改善，Wiki / PG |
|---|---:|---:|---:|
| 全旧 | 0.22398 | 0.25891 | 0 / 0 |
| 仅当前词 | 0.21624 | 0.25140 | 15.7% / 12.9% |
| 仅严格过去 | 0.18219 | 0.20573 | **85.0% / 91.2%** |
| 仅最近八个过去词 | 0.18893 | 0.21959 | 71.3% / 67.5% |
| 仅八个位置以外 | 0.21582 | 0.24246 | 16.6% / 28.2% |
| 过去位置错配到前一个源词的增量 | 0.22217 | 0.24366 | 3.7% / 26.2% |
| 全部 | 0.17481 | 0.20063 | 100% / 100% |

严格过去对错配的逐文改善为 0.03998 / 0.03793，文档配对重抽样区间分别为 [0.03274, 0.04738] / [0.02902, 0.04623]。两语料四轮近分差位置上，仅过去分别新纠正 138 / 215 处八轮首选，损失原有一致 47 / 62 处；全旧为纠正 113 / 171、损失 54 / 59。回到 E130 的四分之一宽度，两次更新中仅过去仍恢复全新 V 收益的 86.7% / 90.4%。较宽第二步中，八词以外吸收的注意力概率质量为 51.8% / 58.5%，对最终 KL 的贡献明显弱于近八词。各自干预随后通过非线性层，表中四类质量改善不要求可加。

每个位置独立计算当前 Q、固定 K 和新旧 V，严格因果地叠加加权值差。给两个语料各一篇，在位置 0、41 物理切出单头投影并独立组装该查询的前缀，共 352 次，最大相对误差 0.00207。相同路径上本词、过去八词、更远词的头响应相加，最大相对平方重构误差低于 $10^{-12}$。原生四至八轮和 E130 的两种窄读者端点逐词复现。显式 FP32 权重与原融合注意力在宽、窄、一步、两步上的平均 KL 最大偏差 0.00032，首选最大差异率 1.13%。[实验程序](../../scripts/causal_value_source.py) · [价格与文档配对](../../scripts/causal_value_source_report.py)

较宽方案两次实际生产全头 V 的矩阵成本共 3.451 GB，等 KL 原生混合的逻辑字节比仅 1.065 / 1.052。将 FFN 提至每层 11,040 个，并免费提供这条较宽路径的完整当前 K/V，两次消费者仍需 3.467 GB，KL 为 0.14678 / 0.16750，分别比原生六轮高 0.02803 / 0.03786。该有利价下的等 KL 字节比为 1.108 / 1.098；按生成 K/V 的实际权重计价为 1.061 / 1.052。PG 达到事先终止线，结束为这个两次部分更新读者训练小缓存。此处产生的当前 K/V 沿各自部分路径，和额外做完整第六轮的教师 K/V 有明确区别。

下一项问题转到五次完整循环的读者，检验历史词在第五轮结束时已经可见的状态能否便宜地产生它的下一轮 V 修正。跨词延迟执行完整循环和读取更深历史均已有直接先例，仓库早已收录 Loop-Behind。在此基础上的新增问题限于能否节省生产深信息的实际权重读取。[Loop-Behind 作者原文](https://huggingface.co/blog/XijieGong/loop-behind-rethinking-where-extra-loops-pay-off-i) · [Looped Latent Attention](https://arxiv.org/abs/2607.15456)

单 S4000 主体用时 60.80 秒，硬限 115 秒。BF16 Huginn `bb6621b65e90b6a4b9b29ef88dc83866d450470c`，WikiText-2 raw `b08601e04326c79dfdd32d625aee71d232d685c3`，PG-19 为 E114 同一八本书；16 篇测试文章和八个书籍窗口，共 3,584 个位置。Torch 2.11.0.post1，Transformers 4.57.3。固定文本只用于机制检验，账本尚无部署时延。

~~~sh
export PYTHONPATH=../looped-rope-quant/hf4 OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1
timeout --kill-after=2 115s /usr/bin/python -u scripts/causal_value_source.py ../looped-rope-quant/assets ../looped-rope-quant/pg19.json evidence/114/margins.jsonl evidence/130/history.jsonl evidence/132/sources.jsonl
python3 scripts/causal_value_source_report.py evidence/132/sources.jsonl evidence/130/history.jsonl evidence/131/bounds.json > evidence/132/summary.json
~~~
