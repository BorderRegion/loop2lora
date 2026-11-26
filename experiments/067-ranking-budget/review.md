# 32K 提示的独立逐查询排名超出预算，单独 topk 也已超支

Ouro-1.4B 固定 `574fa66cb8bf5abdc979642d01cf2b79b16bfab1`，S4000 BF16，标称带宽 768 GB/s。对 E064 两本 32,704 词、64 输出请求，从普通三轮的 18.51 秒中减去第二、三轮的注意力聚合。在相同形状的 E061 两本上，按实测普通预填归一化，这两项分别耗费 3.659/3.667 秒。其余阶段固定时，全免后为 14.848/14.846 秒，相对普通三轮的条件上限为 **1.246/1.247×**，相对四轮为 1.532/1.464×。为同时超过三轮 10% 和四轮 30% 的速度，排名、统计量构造、两次稀疏聚合的全部时间只有 **1.977/1.875 秒**，即每个物理层合计 **82.37/78.13 ms**。区间和请求来自不同自然书，折算保持模型、形状、后端一致。[分阶段原始数据](../../evidence/061/phases.jsonl) · [整请求基线](../../evidence/064/request.jsonl)

实测 PG-19 55871 的首轮第 6 号层。完整原生融合注意力 75.08 ms。用单独 Triton 内核直接输出每八词的 log 分区和，设备原生 topk 作逐查询排名、写出 16 位索引。两次全长分别 2.82750/2.82746 秒，较快一次的分组分数为 2.3080 秒，选择及索引转换为 0.5176 秒。**仅选择就用掉较紧单层预算的 6.62 倍**。四个不同长度的 64 查询片逐项与显式 FP32 分组、BF16 源打分对照，所选集合重合率和保留质量过线。完整卡上作业 24.62 秒，硬限 90 秒，按预算停止当前实现。这里只测了一个物理层，同形状外推不代替完整模型计时。[预案](protocol.md) · [计时和数值核对](../../evidence/067/cost.jsonl)

全部 24 层首轮的因果远区有 203,549,442,048 个查询与历史词对。若将每个 FP32 分数写入再从显存读回，理想带宽费用 2.120 秒；BF16 同样的来回是 1.060 秒。若给每个未来查询显式复制其入选 K/V，每次产生 6.520 TB 的展开数据，写回并读出至少需 16.98 秒，远超整个预算。融合、直接索引、充分缓存的数据流可以避开这些特定中间量。把 32 个相邻查询的实际入选块取并集再对所有查询全算，该层四个位置的远区算术放大为单查询的 4.18–5.03 倍；保留每查询掩码则有不同代价。当前结果不限制首轮原生融合核能低价直接产出的索引。[设备规格](../../evidence/002/device.json) · [预算复算](../../evidence/067/summary.json)

```sh
PYTHONPATH=scratch/ouro-hf:../looped-rope-quant/hf4 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 /usr/bin/python -u scripts/ranking_budget.py assets/ouro scratch/pg19-055 evidence/055/books.json evidence/063/transport.jsonl evidence/067/cost.jsonl
python3 scripts/ranking_budget_report.py evidence/067/cost.jsonl evidence/061/summary.json evidence/064/summary.json evidence/002/device.json
```
