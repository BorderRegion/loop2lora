# 预算内的 64 个当前方向有信息，同价直接多更新一批神经元的 KL 更低

冻结 E120 的 Huginn、四位 Core、两个十六轮教师，复用八篇文章和八本书的 2,048 个位置。全部原生深度、距离臂和事后变化臂逐位置复现 E120 首选及逐文指标。本次校准只读 WikiText-2 train 的 16 篇文章，每物理层 2,560 个实际 FFN 输入差向量。首次筛查选过这批测试窗，因此本次只作匹配成本的机制复核。模型、数据及每篇训练文的指纹见原始记录。[预案](protocol.md) · [输出](../../evidence/121/trajectories.jsonl) · [实际使用的四个 BF16 基和均值](../../evidence/121/bases.pt)

| 路径 | 至 BF16 十六轮 KL，Wiki / PG | 至四位十六轮 KL，Wiki / PG | 真实词 NLL，Wiki / PG |
|---|---:|---:|---:|
| 旧门梯度与输入距离，4,480 行 | 0.07038 / 0.07689 | 0.02710 / 0.02998 | 3.3301 / 3.2660 |
| 同宽，绝对当前门的 64 维读数 | 0.11171 / 0.11149 | 0.06171 / 0.06194 | 3.3604 / 3.2943 |
| 同宽，以每行上次真实门为锚，买当前 64 维变化 | **0.05967 / 0.06239** | 0.01804 / 0.01911 | **3.3188 / 3.2583** |
| 约等矩阵字节，旧门加距离直接刷新 5,408 行 | **0.05825 / 0.06123** | **0.01691 / 0.01691** | 3.3233 / 3.2590 |
| 普通四位十四轮 | 0.04565 / 0.04593 | 0.00687 / 0.00681 | 3.3071 / 3.2452 |

方向表在四个物理层各解释训练输入变化能量的 35.8%、33.2%、31.3%、29.8%。在两语料各自真实运行轨迹上，按各神经元上次实算时刻加权，它只观察到输入位移能量的 16.2% / 14.1%。这些分母和轨迹不同。以旧真实投影为锚后，所选行捕获 73.3% / 72.5% 的加权变化能量，原距离规则为 67.5% / 67.3%。这解释了买方向为何比不买更好，也说明必须付费比较另一种用途。直接多算 928 行的两项 KL 都更低，方向臂在原文 NLL 略优，均未达到十四轮。[全结果和逐文通过数](../../evidence/121/summary.json)

四层系数和基的单次逻辑读取为 21.05 MB，十次部分轮和先前四次锚点共额外 294.75 MB，略宽对照另读约 300.23 MB。即使质量等同十四轮，两者相对十四轮的理想矩阵字节比也只分别为 1.154 / 1.153；实际方向臂两语料共同仅通过十一轮，略宽对照通过十二轮。在预定预算内，停止扩大这个全局方向表或做对应稀疏内核。没有证据表明所有当前观测都无效。S4000 原型主体 65.73 秒，含 12.4 秒校准及方向表准备，硬限 145 秒。全部路由以密集矩阵模拟，尚无部署计时。[复算与字节账本](../../scripts/cached_neuron_age_report.py)

```sh
export PYTHONPATH=../looped-rope-quant/hf4 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
timeout --kill-after=2 145s /usr/bin/python -u scripts/current_directions.py ../looped-rope-quant/assets scratch/pg19-120 evidence/120/books.json evidence/114/margins.jsonl evidence/120/trajectory.jsonl scratch/wikitext-train-b08601e.parquet evidence/121/bases.pt evidence/121/trajectories.jsonl
python3 scripts/cached_neuron_age_report.py evidence/121/trajectories.jsonl evidence/120/books.json evidence/114/margins.jsonl evidence/117/summary.json
```
