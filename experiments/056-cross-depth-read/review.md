# 对齐的深浅 KV 差分经过输出端训练，留出篇章仍更适合直接 14

Ouro-1.4B 冻结版本 `574fa66cb8bf5abdc979642d01cf2b79b16bfab1`。WikiText 和 PG-19 各用两篇校准、两篇独立评价。每篇评价 64 个真实下一词，均给定准确、严格较早的四轮历史。候选的自身 K/V 始终来自当前实际隐藏状态。两个模型各做 24 次相同的 32 位置更新，直接最小化最终教师 KL。独立组合有 768 个系数，加入同一历史词的路由和值联合变化后有 1,152 个。[原始全套系数、梯度、位置与留出预测](../../evidence/056/read.jsonl) · [书籍固定版本](../../evidence/055/books.json)

| 当前词计算 | Wiki 教师 KL | PG-19 教师 KL | Wiki / PG-19 真实词 NLL 增量 |
|---|---:|---:|---:|
| 真实 123 | 0.03857 | 0.07335 | +0.0407 / +0.0935 |
| 真实 134 | **0.00929** | **0.01530** | +0.0161 / +0.0086 |
| 真实 14 | 0.04801 | 0.08911 | +0.0522 / +0.0705 |
| 第一次直接读第三轮，再读第四轮 | 1.35763 | 1.74853 | +1.2864 / +1.6368 |
| 两次均读第四轮 | 1.33233 | 1.69009 | +1.2470 / +1.5948 |
| 可训练的路由与值独立组合 | 0.07394 | 0.19036 | +0.1150 / +0.1891 |
| 再加同词联合差分 | 0.08967 | 0.15937 | +0.1213 / +0.1185 |

直接把首次查询送到晚缓存会产生很大的分布差距。保留第一轮、再做真实第三轮的结果则在两种短文上都接近完整四轮。两种学习的两次访问路径均没有超越简易 14，结束这组交互项的搜索。这个结果覆盖预先选定的有界系数、训练量及原生历史条件。

八篇的四轮独立单词重放全部通过原生一致性门槛。BF16 中分开累计严格历史和本词贡献产生的小差异，最大逐篇平均 KL 为 0.000611、最大单词 KL 为 0.004429。小矩阵双精度等价核查通过。作业用时 29.85 秒。[复算汇总](../../evidence/056/summary.json)

```sh
PYTHONPATH=scratch/ouro-hf:../looped-rope-quant/hf4 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 /usr/bin/python -u scripts/cross_depth_read.py assets/ouro evidence/028/model.json ../looped-rope-quant/assets/test.parquet scratch/pg19-055 evidence/055/books.json evidence/056/read.jsonl --exclude-wiki evidence/022/shortlist.jsonl evidence/032/natural.jsonl evidence/034/natural.jsonl
python3 scripts/cross_depth_read_report.py evidence/056/read.jsonl
```
