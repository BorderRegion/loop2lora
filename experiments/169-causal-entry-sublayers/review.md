# 末段 MLP 能决定反超，单独执行它却恶化全词表

冻结 Huginn 预训练权重，固定同一八轮严格过去，比较连续末四与末五轮。唯一额外循环从同一随机初态进入原生第四轮历史。给每个物理子层单独设开关，计算实际入口，再经相同的 5–8 轮及输出段。记录最浅路线的首两名 A、B，以及每个反事实对它们最终分差和全词表分布的影响。先在 CPU 用 KL 链式分解验证，只把 A、B 的质量和相对分配修至教师、保留名单外的相对概率，最大等 KL 矩阵比仅 **1.11359× / 1.10371×**，不足以作为主要性能来源。[事前经济和物理定义](protocol.md) · [逐词分差、候选及各路线真实输出](../../evidence/169/entries.jsonl)

两个测试域各 512 个位置。八轮把 B 排过 A 的有 71 / 66 处，末五也排 B 在 A 前的有 40 / 42 处，其中双方全词表第一均为 B 的有 28 / 33 处。对这 40 / 42 处按物理执行顺序逐步加入子层，首次反超后又退回 A 的有 13 / 8 处。最后一个 MLP 让反超最终稳定下来的是 **17 / 13 处**。从完整多付循环中移除首个注意力，两个域各有 17 处回到 A；移除最后一个 MLP，有 17 / 13 处回到 A。这些计数是同一给定执行顺序和干预下的因果差异，并不意味着每处都有唯一负责的模块。[全部子层的充分、移除及反转计数](../../evidence/169/summary.json)

| 使用额外循环的哪部分 | Wiki KL | PG KL |
|---|---:|---:|
| 普通末四轮 | 0.12293 | 0.08661 |
| 适配器和最后一个 MLP | 0.25472 | 0.17190 |
| 前七个子层 | 0.08828 | 0.06369 |
| 完整末五轮 | 0.06058 | 0.04423 |

训练文档选出的固定动作保留除第三块 MLP 外的七项，两域等 KL 矩阵比 1.01624× / 1.01005×，共同匹配 KL、原词 NLL、教师首选为 1.02047×。各域事后最好的固定动作也仅 1.02217× / 1.01134×。每处可提前看到教师后，从实测子层动作中任选并支付其真实矩阵费，相对普通固定深度混合最高 1.20602× / 1.17350×。把逐处先知也给普通深度和既有校准，再添全套实测动作，贯穿所有等 KL 工作点的额外上限仅 **1.04529× / 1.03888×**。各位置凸包和独立预算 LP 的最优 KL 一致。结束这组掩码的路由和实现。最后 MLP 同时依赖进入它的状态与内部乘积，允许另测能否在同次权重扫描中同时取得两条轨迹的这些信息。[真实矩阵价、前沿工作点和 LP 证人](../../evidence/169/summary.json)

训练 16 篇 Wiki、测试 Wiki 8 篇、PG-19 8 本，每篇 64 个位置。模型 `bb6621b65e90b6a4b9b29ef88dc83866d450470c`，WikiText-2 raw `b08601e04326c79dfdd32d625aee71d232d685c3`，PG-19 清单 SHA-256 `df092833f5f1497441d38f6a9866bb23d836607b30f396411db1d2c0d2664d56`。全部词号和种子来自 E163。原始末四、末五和原生八轮逐词复现；累积条件分差变化等于两端实际差。单 S4000 主体 52.89 秒，含教师和对照；读量不含历史补完和实际内核延迟。[版本和原生轨迹](../../evidence/163/trajectory.jsonl)

~~~sh
PYTHONPATH=../looped-rope-quant/hf4 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 timeout -k 3 155 /usr/bin/python -u scripts/causal_entry_sublayers.py ../looped-rope-quant/assets evidence/163/trajectory.jsonl evidence/163/observations.npz experiments/169-causal-entry-sublayers/protocol.md evidence/169/entries.jsonl
OPENBLAS_NUM_THREADS=1 /tmp/attention-reader-venv/bin/python scripts/entry_sublayer_report.py evidence/169/entries.jsonl evidence/163/trajectory.jsonl evidence/163/observations.npz evidence/163/outcomes.json experiments/169-causal-entry-sublayers/protocol.md scripts/causal_entry_sublayers.py > evidence/169/summary.json
~~~
