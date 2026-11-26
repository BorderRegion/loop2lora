# 完整保留题干最后一个位置比补写浅轮预测的 V 更影响选项结果

从 ARC-Challenge 原 1,172 题中，按原生四、八轮「均对、相同选项均错、换选项均错、改对、改错」五类分别抽 32 题。五类原总体各 258、565、121、161、67 题。表中准确率以各类占原题库的比例加权。除原生四、八轮已有全体题目外，这些准确率只是在 160 题上的分层估计。实际评分包括每个选项的全部词元，按原方案对字符数归一化。[预案](protocol.md) · [逐题原始选项分数](../../evidence/136/answers.jsonl) · [分层结果、配对区间及账本](../../evidence/136/summary.json)

| 执行方式 | 分层正确率估计 | 完整八轮与该方式的矩阵运算比 |
|---|---:|---:|
| 原生四轮 | 27.73% | 1.814× |
| 原生六轮 | 32.40% | 1.289× |
| 原生八轮 | 35.75% | 1.000× |
| 题干八轮，题干之后的分支四轮 | 29.95% | 1.191× |
| 整个题干四轮，分支八轮 | 31.91% | 1.405× |
| 最后一个题干位置和分支八轮，其余题干四轮 | **34.45%** | **1.387×** |
| 同上，题干从四轮升到六轮 | 32.84% | 1.162× |
| 同上，四轮题干补写每个后续轮的 32 维 V | **34.13%** | **1.357×** |
| 四轮题干，给全部真实深 V | 33.81% | 教师诊断 |
| 四轮题干，给全部真实深 K/V | 35.28% | 教师诊断 |

保留题干最后一个位置的八轮计算只增加每题一个深节点，它负责本题各个选项首词的评分。相对整段浅题干，在这批题中改对 12 题、改错 7 题。相对于该强对照，补写 V 后又改变 22 个选择，其中 7 题改对、8 题改错、7 题从一个错项换到另一个。分层准确率差为 **−0.32 个百分点**，有限总体分层配对近似区间 [−3.06, +2.41] 个百分点。与六轮题干的差为 +1.29 [−2.47, +5.05] 个百分点。投影路径取回四到八轮净改善的 79.8%，但相同边界下的实际增量未过预定 2.5 个百分点，结束这项投影的全题扩测与内核开发。各普通策略的点估计顺序有抽样误差，不能据此判定深题干普遍减分。

新方法的浅题干从自己的真实四轮状态出发，每次重放原本就已生成的第四轮分支，形成对应第五至八轮的紧凑值坐标。边界和分支在各轮使用自己算出的键和值。在显式模拟中，候选额外深轮在浅题干上产生的稠密副产物均被替换；没有借用八轮的题干状态来写候选缓存。独立给出真实深 K/V 时，边界和所有分支的最终状态与八轮真实值逐元素相同，剩余差异来自 Coda 看到的浅题干。160 题的原生四、八轮全部选项分数逐项复现 E016。第一物理层第一次 32 维写入与真实下一轮投影的相对误差 0.00537。效果观测来自实跑冻结模型；速度列沿 E135 的共享树，仅为矩阵运算比，评测本身采用稠密掩码。没有实测同质量加速。浅预填与保持决策边界的深度已有公开对照。[执行程序](../../scripts/arc_question_history.py) · [逐题复算](../../scripts/arc_question_history_report.py) · [LoopDuet](https://arxiv.org/abs/2611.07211)

单 S4000 用时 107.50 秒，硬限 155 秒。BF16 Huginn `bb6621b65e90b6a4b9b29ef88dc83866d450470c`，ARC-Challenge `210d026faf9955653af8916fad021475a3f00453`，同 E016/E135 的 tokenizer、问题与选项路径。Torch 2.11.0.post1，Transformers 4.57.3。剩余 1,012 题未用于筛查近似路径。

~~~sh
export PYTHONPATH=../looped-rope-quant/hf4 OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1
timeout --kill-after=2 155s /usr/bin/python -u scripts/arc_question_history.py ../looped-rope-quant/assets scratch/arc-challenge-210d026.parquet evidence/016/arc.jsonl evidence/134/questions.jsonl evidence/135/prefixes.jsonl evidence/136/answers.jsonl
python3 scripts/arc_question_history_report.py evidence/136/answers.jsonl evidence/016/arc.jsonl evidence/134/questions.jsonl evidence/135/summary.json evidence/133/summary.json > evidence/136/summary.json
~~~
