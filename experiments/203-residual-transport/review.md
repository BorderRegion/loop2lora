# 第六轮的 82 个真实修正里，81 个教师词在第五轮已排入前八

这 82 处同时满足四个条件。两次独立 BF16 八轮都选中同一词，普通四位五轮选错，第六轮和第八轮都选回它。该词在五轮时有 59 处排第二，22 处排第三至第八，1 处排第九。以下结果追踪同一批具体位置。整体验收另用 896 个固定位置并检查全部 3,584 个留出位置。[逐词名次、竞争词和原始分差](../../evidence/203/positions.npz)

| 第六轮读出前给回的真实变化 | Wiki 修回 / 33 | PG-19 修回 / 49 | 合计 / 82 |
|---|---:|---:|---:|
| 只沿原适配器及残差传递第五轮的状态变化 | 7 | 16 | 23 |
| 加入注意力写入变化 | 15 | 28 | 43 |
| 加入前馈写入变化 | 21 | 34 | 55 |
| 同时加入注意力与前馈写入变化 | 32 | 48 | 80 |
| 再加入归一化与舍入余项 | 33 | 49 | 82 |

写入均来自完整原生四位轨迹。在四个 sandwich 块中，每个注意力或前馈向量先乘本次及后续实际归一化增益，再加到该类来源中。因而单给注意力也会携带前面前馈层对其输入的影响，两类聚合量都已包含真实后续分母。八种干预允许逐项给回来源，在各自得到的整个前缀上单独运行原生 Coda。在本组干预的所有成功组合中，有 23 个位置必须含注意力，有 36 个必须含前馈。对三个来源的六种加入次序取平均，两域前馈对教师词与第五轮最强对手的分差贡献为 +0.644 / +0.536 logit，注意力为 +0.195 / +0.283。到第八轮，给两类真实写入、保留锚点显式分母时，找回 179/181 个真实深轮修正。[干预组合、分差、原本命中的损坏](../../evidence/203/summary.json)

## 花得起的观测能找回多少

旧状态经过共享矩阵 W 及固定对角通道系数 D，锚点八个归一化分母给出逐词系数 s。以 L=sDW 传播，付费方案读取矩阵 P=L+L²+L³ 和 Q=3I+2L+L²。第一张作用于第四至五轮的状态差，第二张作用于同期注意力和前馈写入变化的校准组合。s 的四个中心取自 96 篇训练文章，八张 BF16 矩阵实际生成并逐张核对了 SHA。每词只读所选档的两张，该方案与谱相同的随机符号共轭、以及便宜的无矩阵来源校正分别校准。全部使用冻结的原模型权重。两域分别为 Wiki / PG。

| 执行路径 | 逻辑 GB/词 | 对 BF16 八轮的 KL | 教师首选 / 384、512 | 命中 181 个深轮修正 |
|---|---:|---:|---:|---:|
| 普通五轮 | 8.491 | 0.24667 / 0.27377 | 285 / 354 | 0 |
| 单张真实传播矩阵 | 8.548 | 0.24515 / 0.28286 | 286 / 362 | 40 |
| 两张真实矩阵与两类旧写入变化 | 8.614 | 0.24242 / 0.27993 | 289 / 361 | 37 |
| 同价随机通道符号共轭 | 8.614 | 0.32794 / 0.34230 | 271 / 336 | 25 |
| 只使用两类旧写入变化 | 8.502 | 0.24638 / 0.27109 | 286 / 360 | 12 |
| 后三轮真实重算注意力，复用第五轮前馈写入 | 9.517 | 0.30907 / 0.35454 | 281 / 341 | 46 |
| 普通八轮 | 11.273 | 0.03735 / 0.02746 | 347 / 461 | 181 |

真实通道选择有作用。与同谱共轭比较，3,584 个位置按文档配对的 KL 差为 −0.08113 / −0.05639，95% 区间为 [−0.09288, −0.07107] / [−0.06802, −0.04438]。对普通五轮，两域差为 −0.00070 / +0.00672。双矩阵方案在稳定位置修对 16 / 28 处，同时改坏 11 / 17 处，实际等 KL 读量比仅 0.902 / 0.917。单独实算后续注意力、让前馈输出一直留在第五轮，即使恢复 46 个深轮修正，全域 KL 也比普通五轮高。闭环控制包含实际变化的注意力输入与本臂新写的全部深轮 KV。[校准曲线与矩阵指纹](../../evidence/203/calibration.json) · [端到端质量与配对结果](../../evidence/203/summary.json)

## 逐词知道该买哪类真实计算后，仍有多大空间

只追求这次双矩阵方案的最低验收质量，五轮之后可付 0.122327 GB/词。额外在 CPU 上给选择器每个位置的教师答案，允许从已测输出中选择。选取真实注意力来源时只收后三轮对应的原生四位注意力矩阵共 0.690371 GB，真实前馈为 1.756984 GB。给予免费深态输入、免费分母、免费适配器、免费历史和输出选择。菜单含普通五轮及两个免费基准。各条记录来自各自固定前缀，允许混选输出不另收并行维护历史的费用。普通深度对照也可以逐位置知道答案，从同一五轮起点选第 5、6、7 或 8 轮。每域同时满足全词表 KL、原词 NLL、教师首选三项门槛。

| 允许的逐词选择 | Wiki 最少新增 GB/词的下界及可行上界 | PG-19 下界及可行上界 |
|---|---:|---:|
| 至多选一个真实来源家族 | 1.08647 至 1.08736 | 1.28168 至 1.28419 |
| 也可同时选两类来源 | 0.65885 至 0.65891 | 0.74879 至 0.74912 |
| 逐词选普通深度 | 0.76573 至 0.76792 | 0.85904 至 0.86029 |

下界以线性松弛求乘子，再用有理数逐词取最小费用独立认证，上界由逐词整数选择直接复核。计入相同五轮基座，给来源采购的待遇已经很宽，它相对同样预知答案的普通深度选择，最高总读量比仍仅为 **1.01192 / 1.01207**。要在双矩阵费用处兑现这些真来源提供的质量，获取它们的额外读量至少还要缩小 5.39 / 6.12 倍。这一界适用于按上述原矩阵收费、选择已记录输出和这组三项固定质量门槛。共同计算两个来源或重新产生整条历史的其他方法需按自己的实际费用和输出定价。[上下界与各档计数](../../evidence/203/source-cost.json) · [逐词整数解及对偶证书](../../evidence/203/source-cost-witness.json)

按预案结束这组矩阵分档、写入外推和按来源读取原矩阵的优化。已查到离散受迫系统的卷积解、按归一化投影分解残差、缓存非线性层和循环块记忆等先例。本次的区分点是共享物理矩阵的逐词复合、将真实跨轮写入逐项移除，以及给同样知道答案的普通深度计价。这次没有得到可在单卡等质量加速的候选。[离散线性系统](https://kostasmargellos.github.io/assets/downloads/notes/notes_A2_DiscreteSystems.pdf) · [Logit Prisms](https://neuralblog.github.io/logit-prisms/) · [Learning to Cache](https://arxiv.org/abs/2406.01733) · [Loopback Transformer](https://arxiv.org/abs/2611.07226)

## 复现与数值误差

Huginn-0125 修订 `bb6621b65e90b6a4b9b29ef88dc83866d450470c`。WikiText-2 raw 修订 `b08601e04326c79dfdd32d625aee71d232d685c3`。PG-19 清单 SHA-256 为 `df092833f5f1497441d38f6a9866bb23d836607b30f396411db1d2c0d2664d56`。沿用 E202 的原生四位数值、Prelude 和种子，主干用 BF16 展开四位权重执行。96 篇训练、12 篇单独选模、24 篇留出。S4000 上 torch 2.11.0.post1、Transformers 4.57.3。普通四、五、六、八轮逐位置复现，BF16 教师首选、KL、原文 NLL 最大差为零。

首次用 FP32 加法重建八轮状态，最大相对差约 10⁻⁶，经过 BF16 Coda 后有 8/4,352 处首选不同。保留完整首测。更稳定的干预把真实舍入归于余项，保留余项的组合从原生状态移去缺失来源。全部可部署输出和所有无余项组合在两次测量间逐词逐项一致。最终全来源重放与原生指标逐位置相同，这项恒等由构造保证。另在三段各九词的前缀，独立用 CPU FP64 从前向写入加法展开，三个前缀的完整词表 logits 都与原生逐元素一致，状态最大相对差 7.90×10⁻¹⁶。额外用真正逐词持久缓存复核，双矩阵只创建两层 Coda，实算注意力另创建 12 层 Core，九词分别占 380,160 / 2,661,120 B。三段两条路径都复现相应前缀首选。评估采用给定文本，矩阵账未测量物理带宽或延迟。[数值修订条件](numerics.md) · [首次重放](../../evidence/203/first-eval.jsonl) · [最终逐文核查](../../evidence/203/eval.jsonl)

校准含加载 51.83 秒，首次和稳定评估分别为 43.00、46.96 秒，三个作业合计 141.79 秒，最大已分配显存 11.22 GiB。命令从空输出目录运行，拟合前用 CPU 封存定价。归档的首次评估可由当前评估源码应用 `evidence/203/first-eval.patch` 恢复，用原命令运行并保留其 `eval.jsonl`、`positions.npz` 为 `first-eval.jsonl`、`first-positions.npz`。稳定评估实际写单独临时目录，经哈希检查后归档。

~~~sh
export PYTHONPATH=../looped-rope-quant/hf4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
protocol=experiments/203-residual-transport/protocol.md
assets=../looped-rope-quant/assets
/usr/bin/python scripts/residual_transport_price.py evidence > evidence/203/preflight.json
timeout 165s /usr/bin/python -u scripts/residual_transport_fit.py "$assets" evidence/202/capture.jsonl scratch/reversible-202 "$protocol" evidence/203/preflight.json evidence/203
mkdir -p scratch/transport-eval203
timeout 104s /usr/bin/python -u scripts/residual_transport_eval.py "$assets" evidence/202/capture.jsonl scratch/reversible-202 "$protocol" evidence/203/calibration.json evidence/202/positions.npz scratch/transport-eval203
cp scratch/transport-eval203/eval.jsonl scratch/transport-eval203/positions.npz evidence/203/
/usr/bin/python scripts/residual_source_budget.py fit evidence evidence/203/source-cost-witness.json > evidence/203/source-cost.json
/usr/bin/python scripts/residual_source_budget.py verify evidence evidence/203/source-cost-witness.json
/usr/bin/python scripts/residual_transport_report.py evidence "$protocol"
~~~
