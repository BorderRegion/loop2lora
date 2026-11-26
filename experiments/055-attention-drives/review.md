# 首轮的 24 个注意力残差不足以给两轮真实 FFN 提供有效的中间输入

Ouro-1.4B 冻结版本 `574fa66cb8bf5abdc979642d01cf2b79b16bfab1`，S4000 BF16。WikiText 排除 E022/032/034 用过的篇章，PG-19 排除 E022/034 的书号。取两篇 WikiText 和两本 PG-19，每篇 384 个原生四轮前缀词和 64 个评分位置。真实第 4 轮读取原生前缀和候选在追加词上自己的第 4 轮历史。所有方法的中间真实 FFN、归一化及残差计算相同。给定教师真正的 48 个中间注意力残差，四篇的 h3 与末端词分布均精确复现。[新书版本](../../evidence/055/books.json) · [逐词标签、预测与各层误差](../../evidence/055/drives.jsonl)

| 方法 | Wiki 教师 KL | PG-19 教师 KL |
|---|---:|---:|
| 真实 134 | 0.01290 | 0.02117 |
| 真实 14 | 0.09885 | 0.09364 |
| 原样回放同层首轮注意力，保留两轮中间 FFN | 0.11216 | 0.11811 |
| 仅用各层中间残差的前缀均值 | 0.38039 | 0.39543 |
| 同层首轮按前缀均值平移 | 0.15724 | 0.15725 |
| 校准前缀拟合跨层系数 | 0.15686 | 0.16038 |
| 逐词看教师，投影到同一 24 维空间 | 0.16009 | 0.14826 |

相对用前缀均值预测 48 处注意力残差，逐词投影的平方误差为 0.851/0.835，固定系数为 0.895/0.881，原样回放较高，为 1.493/1.361。按残差平方误差选择会得到与最终下一词 KL 不同的排序。这里的逐词投影是局部残差的最小二乘参照，并未优化最终词表损失。

四篇上所有候选都跨过不利停止线。S4000 实验 19.32 秒结束，免去后四篇和 32K 计时。停止用首轮残差的线性组合作为中间两轮注意力输入。E056 改用严格较早的深层历史信息，并直接通过末轮词表 KL 拟合。[预案](protocol.md) · [逐篇复算](../../evidence/055/summary.json)

```sh
python3 scripts/fetch_independent_books.py evidence/022/shortlist.jsonl scratch/pg19-055 evidence/055/books.json --exclude-panel evidence/034/books.json --seed 65501 --count 4
PYTHONPATH=scratch/ouro-hf:../looped-rope-quant/hf4 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 /usr/bin/python -u scripts/attention_drives.py assets/ouro evidence/028/model.json ../looped-rope-quant/assets/test.parquet scratch/pg19-055 evidence/055/books.json evidence/055/drives.jsonl --exclude-wiki evidence/022/shortlist.jsonl evidence/032/natural.jsonl evidence/034/natural.jsonl
python3 scripts/attention_drives_report.py evidence/055/drives.jsonl
```
