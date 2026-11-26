# 廉价加宽普通支撑反超质量补偿，少一整次全读后补偿退化

固定 E034 独立文本（此处复用作前沿诊断），四轮 Ouro 每层在第 1、3 轮全读，8 远词加 8 个采样 K 核对原只更新质量的 KL 0.0282/0.0431。将普通支撑直接扩成 256 个远词，KL 已到 **0.0058/0.0053**（WikiText/PG-19）。32K 账本中这两种路径分别为 22.975 和 23.071 GB/token，差 0.42%。该局部估计器在很窄的槽数约束下有效，不具备相应的质量匹配带宽优势。

只有第 1 轮全读，后续普通 256/512 词支撑分别为 0.0164/0.0158 和 **0.0045/0.0043**。单锚点 8 词加质量校正为 0.3535/0.3628，256 词加质量校正为 0.1084/0.1168；明显差于单锚点直接读同一 256 个远词。256 词加校正的 NLL 相对双锚点 256 词基线高 0.114/0.102。两个语料均未接近预设门槛，停止只更新远端质量的部署与搜索。宽支撑单锚点的收益应归给常规块稀疏，不构成新算法贡献。

质量在长度 1,024、末 128 个位置上测得；此时单锚点 512 词支撑在评分区间的实际 K/V 对数为 335,104，双锚点 256 为 321,792（每个物理层、头累计）。32K 是不同的流量工作点，前者理论总字节 16.839 GB，后者 23.071 GB；当前实验没有验证这种质量排序能外推到 32K。纯粹减去一次完整历史扫描有较大空间，但以当前方法无法同时保留关键质量收益。

只更新质量的实现消除了采样 V 的 gather，与 E034 双锚点逐篇原指标吻合；评估仍是稠密掩码模拟。总用时 111.98 秒，上限 240 秒，固定权重、数据文件与 E034 相同。各臂有效读槽、32K 字节、原始指标与汇总在 `evidence/035/`。

```sh
PYTHONPATH=scratch/ouro-hf:../looped-rope-quant/hf4 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 /usr/bin/python -u scripts/scan_frontier.py assets/ouro ../looped-rope-quant/assets scratch/pg19-034 evidence/034/books.json evidence/022/shortlist.jsonl evidence/032/natural.jsonl evidence/034/natural.jsonl evidence/028/ouro.jsonl evidence/035/scans.jsonl
python3 scripts/report.py evidence/035/scans.jsonl --corpus wiki --reference two_top256
python3 scripts/report.py evidence/035/scans.jsonl --corpus pg19 --reference two_top256
```
