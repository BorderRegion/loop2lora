# 用真实后续循环训练替代两轮的模块，四种配置都选回了分组回归

同一四轮合并状态出发，尝试用一个小模块直接预测再走两轮原四位 Core 后的状态。训练时交叉比较两个因素。一是读取注意力加权的过去词值或只读具有相同概率质量的本词值。二是只对齐当前输出，或还对齐再经过 1、2 轮真实 Core 后的输出。后续计算使用学生整段前缀产生的状态和 KV。输出分布以教师到学生的 KL 比较。[预案](protocol.md) · [代理和初始化](../../scripts/future_step_model.py)

96 篇 Wiki 训练文本提供 7,680 个位置。先用第四轮状态、Prelude、第三至第四轮的状态差对真实两轮增量拟合带正则的分组仿射回归。55 组各有 96 个输出，岭系数为每组协方差平均对角元的 0.03 倍。四种配置从同一回归起步，额外给全局 256 宽的非线性分支、按通道的门，以及每个锚点注意力头 16 个值坐标。锚点概率排除当前位置并保留原归一化。每种配置训练四个 epoch，共 96 次梯度更新。训练、验证文章无重合。12 篇验证文本的 768 个位置按对原始 BF16 八轮的平均 KL 选择检查点，包括已从数据拟合的初值。[采集与数据版本](../../evidence/196/capture.jsonl) · [训练曲线](../../evidence/196/fit.jsonl)

| 输入与目标 | 梯度训练后最低验证 KL | 该值所在 epoch | 含回归初值的所选 epoch |
|---|---:|---:|---:|
| 本词，当前输出 | 0.29463 | 2 | 0 |
| 过去，当前输出 | 0.28014 | 2 | 0 |
| 本词，含后续输出 | 0.31563 | 4 | 0 |
| 过去，含后续输出 | 0.27808 | 2 | 0 |

初值的验证 KL 为 0.26843。四份所选 BF16 权重逐字节相同。两张额外写出矩阵在所选检查点均为零，保留分组权重、偏置和缩放即可精确重建有效参数，共 3,051,842 B。包括因果读取在内的完整候选原本有 35,492,162 B，过去的值码另需 1,760 B/历史词，独立读取锚点键另需 10,560 B/历史词。故所选模型下把历史值错开一词也得到相同输出。这里能判断这组训练和选模没有取得收益，无法从完全相同的所选模型估计历史信息本身的贡献。[可还原的 BF16 有效权重](../../evidence/196/grouped.npz) · [权重形状与哈希](../../evidence/196/grouped.json)

| 896 个定价位置 | Wiki KL | PG-19 KL | 八轮首选命中，Wiki /384，PG /512 | 原文 NLL，Wiki / PG |
|---|---:|---:|---:|---:|
| 四轮起点 | 0.26804 | 0.32823 | 293 / 348 | 3.54010 / 3.45844 |
| 所选分组回归 | 0.27183 | 0.33434 | 286 / 339 | 3.54748 / 3.45784 |
| 真实再走两轮 | 0.11559 | 0.12217 | 333 / 415 | 3.41552 / 3.25985 |

相对四轮起点，回归使到六轮隐态的均方误差在两个域分别降低 8.91% 和 6.42%，与原八轮的首选命中合计却从 641 减到 625。对两种八轮初态均同意的词，回归分别修回 7 / 7 处、损坏 12 / 14 处。全部 3,584 个测试位置的命中也从 1,128 / 1,396 变为 1,116 / 1,391。在代理之后再执行一次相同原 Core，相对对应的真实延续目标，KL 从 0.11636 / 0.13975 降至 0.11155 / 0.13328。这个后续响应的改善没有满足当前输出门槛。[逐词分数、状态误差及后续响应](../../evidence/196/positions.npz)

按原生低位和混合深度的已测对照定价，回归的等 KL 逻辑矩阵字节比为 0.995 / 0.993，等首选命中字节比为 0.967 / 0.960。按完整模块计费且恰好复现目标六轮质量时，针对该六轮的条件比值为 1.239。两域实测均未达到 1.15。按预案关闭这四种训练配置。固定文本前缀上的质量和逻辑矩阵读量是此处观测范围。[完整定价和文档配对区间](../../evidence/196/summary.json)

Huginn-0125 修订 `bb6621b65e90b6a4b9b29ef88dc83866d450470c`，WikiText-2 raw 修订 `b08601e04326c79dfdd32d625aee71d232d685c3`。E024 适配器 SHA-256 以 `0ca9d3a0022f` 开头，PG-19 清单以 `df092833f5f1` 开头。采集记录保留完整哈希、四个 E180 增益和逐文种子。MTT S4000 采集 12,032 个位置用时 43.82 秒，训练用时 60.37 秒，4,352 个位置的冻结评估用时 27.04 秒，合计 131.23 秒。三个进程的活跃显存峰值为 16.909、12.214、11.178 GB。远端可重建特征 1,163,709,792 B，检查点 177,475,905 B。锚点注意力抽检最大绝对误差为 3.53×10⁻⁷，冻结评估的前缀截断校验和对 E193 端点的误差均为零。[冻结评估清单](../../evidence/196/eval.jsonl)

~~~sh
PYTHONPATH=../looped-rope-quant/hf4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false timeout -k 3 115 /usr/bin/python -u scripts/future_step_capture.py ../looped-rope-quant/assets scratch/wikitext-train-b08601e.parquet ../looped-rope-quant/pg19.json evidence/024/lora.pt evidence/185/capture.jsonl scratch/folded-gate-185 evidence/193/capture.jsonl evidence/193/positions.npz experiments/196-future-trained-step/protocol.md scratch/future-step-196 evidence/196
PYTHONPATH=../looped-rope-quant/hf4 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false timeout -k 3 260 /usr/bin/python -u scripts/future_step_fit.py ../looped-rope-quant/assets evidence/196/capture.jsonl experiments/196-future-trained-step/protocol.md scratch/future-step-196 scratch/future-step-weights-196 evidence/196
PYTHONPATH=../looped-rope-quant/hf4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false timeout -k 3 95 /usr/bin/python -u scripts/future_step_eval.py ../looped-rope-quant/assets evidence/196/capture.jsonl evidence/196/fit.jsonl evidence/193/positions.npz experiments/196-future-trained-step/protocol.md scratch/future-step-196 scratch/future-step-weights-196 evidence/196
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 timeout 45 /tmp/attention-reader-venv/bin/python scripts/future_step_report.py evidence/196/capture.jsonl evidence/196/fit.jsonl evidence/196/eval.jsonl evidence/196/positions.npz evidence experiments/196-future-trained-step/protocol.md > evidence/196/summary.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 /usr/bin/python scripts/export_grouped_step.py evidence/196/fit.jsonl scratch/future-step-weights-196/ridge.pt evidence/196/grouped.npz > evidence/196/grouped.json
~~~
