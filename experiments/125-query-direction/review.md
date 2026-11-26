# 新查询使 86 处重新可达，旧查询为 93 处，倒置历史值也为 86 处

冻结 BF16 Huginn，重读同一物理块第四轮最近至多 16 个过去位置的 K/V，当前词自身排除。裁切权重独立计算的第五轮首层 Q 在全部 24 篇上与原生 Q 逐元素相同。取加权 V 的变化，经该层输出投影与末端词表行，给浅轮前 32 名一个新分数。以下计数都允许提前知道八轮答案、每个位置分别选两个任意实数系数。[方案与资源上限](protocol.md) · [按文身份与 Q 确认](../../evidence/125/capture.jsonl) · [原始方向](../../evidence/125/observations.npz)

| 位置与选择 | WikiText-2 | PG-19 |
|---|---:|---:|
| 第五轮修正、旧分数直线无法抵达的位置 | 48 | 97 |
| 加入真实新 Q 的重读后可达 | 32 | 54 |
| 加入更早两次 Q 的重读差后可达 | 33 | 60 |
| 用新 Q 的权重，倒置窗口内的 V 后可达 | 28 | 58 |
| 新 Q 二维上界，全部位置 | 1,390 / 1,536 | 1,806 / 2,048 |
| 旧 Q 二维上界，全部位置 | 1,389 / 1,536 | 1,818 / 2,048 |
| 倒置 V 二维上界，全部位置 | 1,393 / 1,536 | 1,808 / 2,048 |

同一个困难位置上配对，当前 Q 独有、旧 Q 独有的成功数分别为 7 对 8 和 17 对 23。当前 Q 独有、倒置 V 独有分别为 11 对 7 和 15 对 19。在第五轮的全部 142 / 243 次修正中，按预先定义的正号，当前方向把教师词相对浅轮错误首选推高 73 / 115 次，反向 65 / 124 次，其余均为零。两语料未通过相比更强同维对照领先 10 个百分点的条件。停止为这一窗口与直接词表投影拟合步长及开发内核。结果限定于第一物理块的局部重读与此读出方式；下游几层实际如何使用注意力，可以产生其他方向。[逐文证书](../../evidence/125/proofs.jsonl) · [配对计数与预算](../../evidence/125/summary.json)

全词表中，名单外每个词的分数只依赖第一个系数。保留它们的上包络、只在交点并列的词、名单与目标，平均每个位置仅需 41.54 行。每次二维判定将竞争词产生的半平面按第二个系数消元。可行时给出两个有理数；不可行时给出不等式的正整数组合，使系数抵消而常数矛盾。全部 681 个旧方向不可达位置乘三个读法均已核验，895 组可行系数在原始 65,536 词上用整数重算赢得首选，1,148 份矛盾证书与原始分数吻合。1,440 个含并列的小问题另与全词表线性规划核对。前例中的句号仍不可达，在新 Q 的平面上由词 ID 44、59、291 三条约束就能证明。[紧凑词表](../../evidence/125/envelopes.npz) · [原词表核验](../../evidence/125/verification.json) · [消元程序](../../scripts/logit_plane.py)

E123 的两次完整尾端读出都付费，再给新 Q、输出投影、候选词表行及 K/V 共 223.70 MB，短历史每个大矩阵读一次的相对六轮字节比为 1.208。此处没有训练实际系数或计量部署加速。直接沿注意力值与输出矩阵跟踪词表作用，已有 OV 电路分析；循环分数对比亦有先例。[Transformer Circuits](https://transformer-circuits.pub/2021/framework/index.html) · [LoopCD](https://arxiv.org/abs/2610.02185)

S4000 采集 21.23 秒，CPU 压紧词表 72.47 秒，求解 1.78 秒，独立全词表核验 9.37 秒。Huginn 固定 bb6621b65e90b6a4b9b29ef88dc83866d450470c，WikiText-2 raw 固定 b08601e04326c79dfdd32d625aee71d232d685c3，PG-19 使用 E114 的八书定窗。PyTorch 2.11.0.post1、Transformers 4.57.3。以下输出应写入新的工作目录，已有原始证据使用独占创建。[采集程序](../../scripts/query_direction.py) · [复算程序](../../scripts/query_direction_report.py)

~~~sh
export PYTHONPATH=../looped-rope-quant/hf4 OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1
mkdir -p evidence/125
timeout 120s /usr/bin/python -u scripts/query_direction.py ../looped-rope-quant/assets ../looped-rope-quant/pg19.json evidence/114/margins.jsonl evidence/123/capture.jsonl scratch/logit-direction-123 evidence/125/observations.npz evidence/125/capture.jsonl
/usr/bin/python scripts/logit_plane.py
/usr/bin/python scripts/query_direction_report.py pack evidence/114/margins.jsonl evidence/125/capture.jsonl evidence/125/observations.npz evidence/123/capture.jsonl scratch/logit-direction-123 evidence/125/envelopes.npz > evidence/125/packing.json
/usr/bin/python scripts/query_direction_report.py solve evidence/114/margins.jsonl evidence/125/capture.jsonl evidence/125/observations.npz evidence/123/witnesses.jsonl evidence/125/envelopes.npz evidence/125/packing.json evidence/125/proofs.jsonl > evidence/125/summary.json
/usr/bin/python scripts/query_direction_report.py verify evidence/114/margins.jsonl evidence/125/capture.jsonl evidence/125/observations.npz evidence/123/capture.jsonl scratch/logit-direction-123 evidence/125/proofs.jsonl > evidence/125/verification.json
~~~
