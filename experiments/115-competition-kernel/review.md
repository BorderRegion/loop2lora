# 64 个参照点的高斯核成本可控，但对提高候选选择的一致率无增益

沿用 E114 的冻权 Huginn、四位 Core 数值模拟、训练分片和 3,584 个评估位置。S4000，Torch 2.11.0.post1 与 Transformers 4.57.3。选 64 个仅来自校准集的上下文与 64 个校准候选词做参照。将单位长度的当前上下文与参照上下文比较，将候选输出行与参照词比较，训练一个 65×64 的系数矩阵拟合深浅相对分数。内积对照和高斯核用同一份参照和回归目标。小矩阵求解与独立稠密岭回归一致，实际四项拟合的相对正规方程残差均低于 0.00018。每篇四位四轮及 BF16 八轮的首选、KL、NLL 均复现 E114。[预案](protocol.md) · [逐位置结果](../../evidence/115/kernel.jsonl) · [参数及归一化常数](../../evidence/115/kernel.pt) · [指标与成本](../../evidence/115/summary.json)

| 路径 | WikiText 教师首选一致率 | PG-19 教师首选一致率 |
|---|---:|---:|
| 四位四轮 | 68.23% | 63.18% |
| 同宽线性特征重排前八 | 68.23% | 62.01% |
| 高斯核重排前八 | 67.71% | 62.45% |
| 高斯核修正整个词表 | 67.51% | 62.45% |
| 真四位五轮 | 73.11% | 69.87% |

高斯核的首选更动在 WikiText 纠正 32 个、破坏 40 个，在 PG-19 纠正 35 个、破坏 50 个。即使看教师逐词决定是否采用这项修正，两语料最多能达到 70.31% / 64.89%。校准基准的候选分差均方误差为 1.33777，内积和高斯核各为 1.29249、1.29241。把标准化高斯特征按最小二乘投影到同组内积特征的张成空间，未解释平方能量在上下文端只有 **1.51%**、词向量端为 **1.91%**。这个比例描述两套有限特征在校准集的几何关系。这里的高斯核与内积给出的特征很相似，两个模型的成绩不能判定一般非线性方法的上限。按预案结束这种全状态/词向量度量，不在已见面板搜核宽和参照数。

对前八做高精度读出的一次逻辑计数为 **384,832 次乘加**，含上下文与参照 337,920 次，系数混合 4,160 次，八个核分数 512 次，八个候选的 FP32 重读 42,240 次。另有向量归一化、指数、选词与访存。预计算全词表 FP32 特征为 16 MiB，每次前八只取 2 KiB；FP32 上下文参照常数需要 1.29 MiB。打包推理速度尚未测量。两次近似都没过质量线，本次实验含构建、拟合、校验共 34.06 秒，硬限 150 秒。

**困难位置的净改变。** 在四位四轮分差不超过 0.5 的 1,398 处，真正多算一轮，相对八轮 BF16 教师净增加 **177** 个正确首选（改对 286 个，改错 109 个）。它在所有 3,584 处合计净增 212 个；该近分差区占位置的 39.0%，贡献净增量的 83.5%。同一批困难位置，E114 的秩 16 分差拟合净减 97 个，高斯核净减 16 个。已知哪里容易改选，仍需要获得能判断改变方向的证据。这是对给定历史的完整路径分层复算，不能直接折算为按词早退的时延。

PG-19 的 9931 号书、首个评估窗口内索引 145 提供一个具体例子。`K. carried her to the elevator.` 之后，四位四轮将 `She` 排在 `He` 前 0.1875；四位五轮、八轮 BF16 和原文下一词都是 `He`。BF16 八轮的这对分差为 −0.25，高斯核仍选 `She`。这是事后为解释选取的例子，所有比例均使用全体样本。[输入身份与分差](../../evidence/114/margins.jsonl)

已知相关方法包括上下文表征相似度的连续缓存、kNN-LM 和循环对比解码。当前结果支持“浅轮可定位到许多相近候选”。单凭全状态相似度重打分，以及靠浅层末端分数的统一修正，均未构成可部署的新方法。[Continuous Cache](https://arxiv.org/abs/1612.04426) · [kNN-LM](https://arxiv.org/abs/1911.00172) · [LoopCD](https://arxiv.org/abs/2610.02185)

```sh
export PYTHONPATH=../looped-rope-quant/hf4 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
/usr/bin/python -u scripts/competition_kernel.py ../looped-rope-quant/assets scratch/control020-training.pt evidence/020/train_panel.json ../looped-rope-quant/pg19.json evidence/114/margins.jsonl evidence/115 --check
timeout 150s /usr/bin/python -u scripts/competition_kernel.py ../looped-rope-quant/assets scratch/control020-training.pt evidence/020/train_panel.json ../looped-rope-quant/pg19.json evidence/114/margins.jsonl evidence/115
python3 scripts/competition_kernel_report.py evidence/115/kernel.jsonl evidence/114/margins.jsonl evidence/115/kernel.pt
```
