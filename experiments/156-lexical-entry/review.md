# 早轮的上下文从两条路径进入，词型查表只能恢复很少的输出质量

Huginn 冻结，WikiText test 八篇与 PG-19 八本各 128 个已知前缀，逐处对照 E155。先固定零初态，改变前三轮能看到的信息，四个真实晚轮、严格过去的深轮 K/V 和 Coda 完全相同。表中是给定同一前缀时相对八轮教师的平均前向 KL，越低越好。

| 前三轮可见的输入 | WikiText | PG-19 |
|---|---:|---:|
| 孤立词的 Prelude，只看自己，可预先查表 | 0.41044 | 0.29134 |
| 句中真实 Prelude，只看自己 | 0.40956 | 0.30295 |
| 孤立词的 Prelude，可读原生早轮过去 | 0.12494 | 0.09209 |
| 句中真实 Prelude，可读原生早轮过去 | 0.05710 | 0.05017 |
| 常规初态、真实三轮交接，恢复原生七轮 | 0.05667 | 0.04821 |
| 无额外观测，标准随机初态直接进末四轮 | 0.15858 | 0.12262 |

当早轮只看本词，把 Prelude 换成句中向量带来的 KL 改善为 +0.00088 / −0.01161。相同操作在能读过去时带来的改善为 0.06784 / 0.04193。固定句中 Prelude，打开早轮历史的改善达 **0.35246 / 0.25278**，按文档配对重抽样区间为 [0.29248,0.41303] / [0.21168,0.29104]。效应是在昂贵的三轮干预中观察到的，不能直接记作廉价一次读取的可回收收益。[逐位置与全部控制](../../evidence/156/entries.jsonl)

用同一份 1,536 处 WikiText train，拟合从随机初态、上下文 Prelude 到原生三轮状态的位移，再加入真实词表行或相同容量、重新训练的置换词表。前者的秩 32 入口为 0.15672 / 0.12199，置换地址为 0.15753 / 0.12437。普通直接末四轮是 0.15858 / 0.12262。相比直接末四轮，真表秩 32 的按篇差区间两域均跨零。测试词中有 461/1,024 与 590/1,024 个位置的词 ID 未在训练位置出现。训练及测试所需的全部 2,984 个真实和置换键均由同一个无上下文、无标签的冻权函数生成。完整 BF16 状态表容量 692,060,160 字节，每词只取 10,560 字节，本次没有物化全词表。三枚独立词的单行/批量 BF16 三轮状态相对差为 1.16%–1.27%。[实存系数](../../evidence/156/weights.npz) · [冻结查表构造与干预](../../scripts/lexical_entry.py)

两域共同配平 KL、真实词 NLL 和教师首选后，真表逐通道校准相对普通深度及已有四/五扫入口的理想矩阵字节比为 **1.01309×**，秩 32 为 **1.01208×**。逐词免费知道教师后，在九种实测四扫入口中取最小 KL，两域各自等 KL 的字节比上界仅 1.13881× / 1.12826×。同一事后选择若按六指标共同配平，字节比为 1.18144×，两个标准约束不同。关闭当前词表构造、入口拟合和在线挑选的投入。早轮访问真实过去的干预越过预设 0.025 的线，允许检验更廉价的历史读法。[成本证书与配对区间](../../evidence/156/summary.json)

原生三轮入口在所有测试位置逐元素复原原生七轮全部词表。历史替换的显式 FP64 增量相对差最大为 $5.0\times10^{-7}$。训练的 BLAS Gram 曾发出浮点警告，独立重建了全组训练输入和词表哈希，用 FP64 直接内积复核四个样本列，最大相对差 $1.17\times10^{-7}$。实际落盘的 FP16 系数在选定正规方程上的最大相对残差 $1.15\times10^{-4}$。模型版本 `bb6621b65e90b6a4b9b29ef88dc83866d450470c`，WikiText-2 raw `b08601e04326c79dfdd32d625aee71d232d685c3`，PG-19 与文本窗均由 E155 SHA-256 固定。单 S4000，主体 41.29 秒，复核 23.22 秒。这些时长包含研究干预和校准。[独立验算](../../evidence/156/verification.json) · [预案](protocol.md)

~~~sh
PYTHONPATH=../looped-rope-quant/hf4 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 timeout -k 4 150 /usr/bin/python -u scripts/lexical_entry.py ../looped-rope-quant/assets ../looped-rope-quant/pg19.json scratch/wikitext-train-b08601e.parquet evidence/155/entries.jsonl experiments/156-lexical-entry/protocol.md evidence/156/weights.npz evidence/156/entries.jsonl
OPENBLAS_NUM_THREADS=1 /tmp/attention-reader-venv/bin/python scripts/lexical_entry_report.py evidence/156/entries.jsonl evidence/156/weights.npz evidence/155/entries.jsonl evidence/155/summary.json experiments/156-lexical-entry/protocol.md > evidence/156/summary.json
PYTHONPATH=../looped-rope-quant/hf4 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 timeout -k 3 58 /usr/bin/python -u scripts/lexical_entry_audit.py ../looped-rope-quant/assets scratch/wikitext-train-b08601e.parquet evidence/155/entries.jsonl evidence/156/entries.jsonl evidence/156/weights.npz experiments/156-lexical-entry/numerics.md evidence/156/verification.json
~~~
