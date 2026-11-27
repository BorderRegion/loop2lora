# 四位码的时间平均能严格恢复，闭环推理仍输给普通三位

每个真实权重存两个共用比特和两个单独的比特。相位 A、B 各只读其中一个单独比特，各自读三位；两相位解码均值恰为该权重的四位可加码值。真实模型 16 个 Core 矩阵各抽一组 128 个权重，逐位打包并用独立 CPU 实现解码。包括群尺度，两相位合计持久存储 815,784,960 B，每轮逻辑读取 618,101,760 B，另有未量化的 111,513,600 B 适配器和每词 3.855 GB 的边界矩阵。[方案、物理位宽与先验门槛](protocol.md) · [真实采样码位和逐词原始结果](../../evidence/171/planes.jsonl)

每种方法从原生随机初态开始，在自身的完整上下文与隐藏轨迹上执行。Wiki test 和 PG-19 各四篇 64 词窗，每域 256 个位置。以下是对相同原生 BF16 32 轮教师的全词表 KL。

| Core 每轮读取 | 12 轮 Wiki / PG | 16 轮 Wiki / PG |
|---|---:|---:|
| 普通固定三位 | 0.21770 / 0.19517 | 0.19404 / 0.16511 |
| 普通固定四位 | 0.08975 / 0.08388 | 0.05570 / 0.05223 |
| 固定四位可加码，直接读两相位的精确均值 | 0.10288 / 0.09485 | 0.06281 / 0.06143 |
| 每轮交替 ABAB，实际每次三位 | 0.42961 / 0.38426 | 0.40137 / 0.35814 |
| 四轮 ABBA | 0.56665 / 0.46651 | 0.53494 / 0.44589 |
| 四轮 BAAB | 0.56937 / 0.51678 | 0.55280 / 0.50403 |
| 相同 A/B 次数、与 ABBA 相同首末相位、集中连续运行 | 0.69437 / 0.62038 | 0.75659 / 0.66372 |

原 E013 两域的普通位宽/深度下包络，十二轮保住 1.15× 须追回固定三、四位 KL 差的 92.5% / 93.7%。本批重新计算为 90.5% / 91.4%。交替比集中成段好，但每种日程均比普通三位差，结束这份码本、调度和打包内核的投入。ABAB 在当前普通策略集合中十二轮两域等 KL 矩阵比均仅 0.76857×。此次使用已验证逻辑码位的 BF16 数值模拟，未做三位整模型内核；相位均值在 BF16 舍入后相对误差抽样最大 0.00295。[实际曲线、原 E013 门槛及同次数对照](../../evidence/171/summary.json)

事后在 CPU 上对码本设计采用的标准高斯分布精确积分。对标量 $X$ 和两个读数 $A,B$，令 $M=(A+B)/2$，则两相位的平均平方误差严格为 $\mathbb E(X-M)^2 + \mathbb E[(A-B)^2]/4$。前项 0.01015；后项 0.13270，普通静态三位为 0.03455。固定本次 16 个分区、共用位划分和精确均值，每个粗分组内的一侧加常数、另一侧减同一常数，是保持四个平均值的所有自由度。解析最小化后，平均单相误差仍至少 0.12940，即普通三位的 **3.75 倍**。这是该分区下权重失真的下界，实际词表输出另外经模型测量。后续若再考虑时间分位，须先证明单相自身有竞争力，才能依赖真实动力学抵消剩余误差。

S4000 主体 40.17 秒，含准备各权重数值 10.19 秒。Huginn `bb6621b65e90b6a4b9b29ef88dc83866d450470c`，WikiText-2 raw `b08601e04326c79dfdd32d625aee71d232d685c3`，PG-19 固定清单 SHA-256 `df092833f5f1497441d38f6a9866bb23d836607b30f396411db1d2c0d2664d56`。E163 中选中文档的原生八轮首选逐词复现。[固定文档、词号和种子](../../evidence/163/trajectory.jsonl)

~~~sh
PYTHONPATH=../looped-rope-quant/hf4 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 timeout -k 3 190 /usr/bin/python -u scripts/complementary_weight_planes.py ../looped-rope-quant/assets evidence/163/trajectory.jsonl experiments/171-complementary-weight-planes/protocol.md evidence/171/planes.jsonl
OPENBLAS_NUM_THREADS=1 /tmp/attention-reader-venv/bin/python scripts/weight_planes_report.py evidence/171/planes.jsonl evidence/163/trajectory.jsonl evidence/163/outcomes.json evidence/013/frontier.json experiments/171-complementary-weight-planes/protocol.md scripts/complementary_weight_planes.py > evidence/171/summary.json
~~~
