# 对确实变化的列补读细位，十六轮通过两域成本门槛

冻结 Huginn 的常规四位码。每轮两位粗权重完整处理当前输入；首轮读全四位，以后每次仅更新输入改变最大的四分之一列。上轮未读列的误差继续累积到下次选列，处理的是原模型四位权重与粗权重之差。选列依据是当前差的绝对值乘上离线残差列范数。每种方法在其自身原生因果历史上展开；E163 中另四篇 Wiki 与另四本 PG 的新窗各 256 处。无需训练。[机制、已有方法与设计门槛](protocol.md) · [逐词全词表得分和取码](../../evidence/172/columns.jsonl)

| 16 轮策略 | Wiki KL | PG KL | 理想总矩阵 GB/词 |
|---|---:|---:|---:|
| 普通固定三位 | 0.19434 | 0.16647 | 15.529 |
| 普通固定四位 | 0.06176 | 0.05742 | 18.692 |
| 四分之一列，按当前绝对幅值读 | 0.13756 | 0.13489 | 14.248 |
| 四分之一列，始终以首轮为更新基点 | 0.17758 | 0.13809 | 14.248 |
| 轮流更新四分之一列 | 0.09986 | 0.08280 | 14.244 |
| 每四轮全读一次，其他轮复用上次残差 | 0.11470 | 0.09562 | 13.947 |
| 四分之一列，保留每列最近一次更新位置 | **0.06674** | **0.05838** | **14.248** |

在普通 BF16、两三四位、同一四位码的粗两位、十一种深度的下包络上，等 KL 矩阵读取比分别为 1.27060× / 1.29221×。加入同样可部署的当前幅值、轮转、周期全读、固定锚点对照后为 **1.23420× / 1.24710×**。共同同时匹配两域 KL、原词 NLL 和教师首选的比值 1.675×，这数值对短面板的 NLL 波动敏感。十二轮该法相对全部对照为 1.106× / 1.164×，只推进 16 轮、四分之一列。16 轮每次一半列也过线，但额外读取更贵。[逐域和联合质量、价格及数值审计](../../evidence/172/summary.json)

一次存储四位和分组尺度 815.78 MB，列范数再需 0.270 MB。每个同时执行的词暂存输入和 FP32 残差总计 1,265,920 B。抽两篇 16 个矩阵检查，16 轮时四分之一列平均覆盖约 76.9% / 76.8% 的列范数加权变化能量；递增残差与直接重建在所审计位置相对完整输出范数的最大差为 0.00437 / 0.00365。16 份真实权重切片的两位粗码和列向细码逐比特独立回放。若粗、细分两遍读，16 轮还需多读 1.483 GB 粗码，并可能再读不超过 0.376 GB 尺度。低位真实核、稀疏访问与排序耗时决定实际收益；本实验仅模拟数值。

MTT S4000 主体 77.59 秒。模型 `bb6621b65e90b6a4b9b29ef88dc83866d450470c`、WikiText-2 raw `b08601e04326c79dfdd32d625aee71d232d685c3`、PG-19 输入清单 `df092833f5f1497441d38f6a9866bb23d836607b30f396411db1d2c0d2664d56`。所用八篇、种子和原生八轮首选均回放。[原始清单](../../evidence/163/trajectory.jsonl)

~~~sh
PYTHONPATH=../looped-rope-quant/hf4 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 timeout -k 3 175 /usr/bin/python -u scripts/progressive_column_refresh.py ../looped-rope-quant/assets evidence/163/trajectory.jsonl experiments/172-progressive-column-refresh/protocol.md evidence/172/columns.jsonl
OPENBLAS_NUM_THREADS=1 /tmp/attention-reader-venv/bin/python scripts/column_refresh_report.py evidence/172/columns.jsonl evidence/163/trajectory.jsonl evidence/171/summary.json experiments/172-progressive-column-refresh/protocol.md scripts/progressive_column_refresh.py > evidence/172/summary.json
~~~
