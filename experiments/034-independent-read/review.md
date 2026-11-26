# 新文本中只更新远端质量更好，反事实检索的所有对照均满分

按预案锁定 E033 的八样本、系数 1 配对差分。8 篇独立 WikiText 与 8 本新 PG-19 的窗口各 1,024 个输入，评分末 128 个位置。固定差分的教师 KL 为 0.0472/0.0526，远小于普通采样的 0.1131/0.1033。但在同样的八个样本上，只更新远端注意力的总质量、沿用原锚点的远端条件 V 均值，得到 **0.0282/0.0431**。固定差分相对这个新对照的 KL 高 67.2%/22.2%，未通过独立自然文本门槛。只更新质量的 NLL 为 2.1550/2.4029，原生四轮 2.1340/2.3812；固定差分为 2.1619/2.4218。只更新质量相对固定差分的配对 KL 差 95% 自助区间为 [−0.0302,−0.0066]/[−0.0215,0.0012]。两组样本量均为八篇，书籍区间跨零。

相同面板，前两轮全读后锁定支撑、交错两次锚点后固定遗漏质量和值、继承两个 8 词远块的 KL 分别为 0.1266/0.0963、0.0406/0.0610、0.0711/0.0656。原生三轮为 0.0497/0.0582。此处的正面机制线索是用少量当前轮的 K 分数调整旧远端均值应该占的权重，独立数据没有支持额外估计远端 V 的变化。

8 对 1,536 词的检索提示只交换两个登记项的颜色。原生三/四轮、双块稀疏、普通采样、只校正质量、固定配对的 16/16 个无约束首词均正确，8/8 对在交换前后均答对。该面板证实了对两个远词改变的响应，但没有区分候选和便宜基线。自然文本与检索的作业分别为 107.19 秒和 131.83 秒，上限为 300/360 秒。不进入固定配对差分的部署计时。

PG-19 的公开对象名、generation、MD5、SHA256 在 `evidence/034/books.json`，原文只放在忽略目录。排除了先前八本书和测试过的两批 Wiki 文章。每篇的真实词指纹、文章或字符偏移、检索提示指纹及两个交换位置、各颜色 logits、原始分数与核查摘要都在 `evidence/034/`。

```sh
python3 scripts/fetch_independent_books.py evidence/022/shortlist.jsonl scratch/pg19-034 evidence/034/books.json
PYTHONPATH=scratch/ouro-hf:../looped-rope-quant/hf4 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 /usr/bin/python -u scripts/independent_history.py text assets/ouro evidence/028/model.json ../looped-rope-quant/assets scratch/pg19-034 evidence/034/books.json evidence/022/shortlist.jsonl evidence/032/natural.jsonl evidence/034/natural.jsonl
PYTHONPATH=scratch/ouro-hf:../looped-rope-quant/hf4 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 /usr/bin/python -u scripts/independent_history.py retrieval assets/ouro evidence/028/model.json ../looped-rope-quant/assets scratch/pg19-034 evidence/034/books.json evidence/022/shortlist.jsonl evidence/032/natural.jsonl evidence/034/retrieval.jsonl
python3 scripts/independent_history_report.py evidence/034/natural.jsonl
python3 scripts/independent_history_report.py evidence/034/retrieval.jsonl
```
