# 同样更新四分之一 FFN，逐个选真实变化接近原生 15 轮，连续 32 个一组则失败

冻结 Huginn `bb6621b65e90b6a4b9b29ef88dc83866d450470c`，WikiText-2 raw `b08601e04326c79dfdd32d625aee71d232d685c3`，S4000、Torch 2.11.0.post1、Transformers 4.57.3。E001 开发文章 32–35，共 384 个给定位置，各臂跑自己的循环轨迹。原生 8、12、16 轮状态逐元素复现，11 轮逐文指标吻合 E004。第 1、2、5、9、13、16 轮全算 FFN，其余十轮的每个物理 FFN 按本词选择四分之一神经元更新，保留完整注意力。同一选择规则比较独立神经元和连续 32 神经元组，均能看见当轮所有真实激活。[事前规则](protocol.md) · [输入指纹及逐位置原始结果](../../evidence/113/groups.jsonl)

| 路径 | 到原生 16 轮的平均 KL | 真实词 NLL | 与教师首选一致 |
|---|---:|---:|---:|
| 原生 11 轮 | 0.04399 | 3.6329 | 88.02% |
| 原生 14 轮 | 0.01033 | 3.6211 | 92.71% |
| 原生 15 轮 | 0.00354 | 3.6280 | 96.35% |
| 连续 32 神经元为组，选 25% | 0.37424 | 4.0190 | 67.71% |
| 单神经元任选 25%，同一宽度 | **0.00373** | **3.6212** | **95.31%** |

以列范数加权的当轮激活变化平方为分数，单神经元选择保留该能量的 **90.77%**，连续选组只有 **45.13%**。四篇的逐神经元 KL 为 0.00285、0.00498、0.00399、0.00310，逐篇均低于原生 14 轮，均低于同文的连续选组。两个选择器在自己的轨迹上运行，能量分数不计下投影列间交叉项。此前 E004 静态四分之一列在完整 16 篇上的回归 KL 为 0.696；这里的两个动态选法之间才是同面板、同宽度的直接比较。[逐项复算](../../evidence/113/summary.json) · [原固定列试验](../004-ffn/review.md)

本次为选择而先算了全部真实激活，还用完整下投影模拟更新，因此没有取得墙钟加速。诊断说明逐词、逐神经元的变化值得解释，同时把两个前提暴露出来：读三个大矩阵之前就得找到这些散列神经元，读取它们的权重仍需足够快。若最终只保住原生 14 / 15 轮质量，即便零选取成本、不同位置可各用自己的散列，在 E112 的权重带宽模型中等质量机会也只有 1.264–1.265× / 1.346–1.348×。若只能省下投影，对完整十六轮约为 1.11×。[条件预算](../112-repeated-read-budget/review.md)

Chipmunk 已在扩散 Transformer 中使用稠密锚点、按变化选择稀疏 MLP 更新、复用其余激活，并实现相应内核。Deja Vu 已研究由可用信息预测当前上下文的重要神经元。本结果给出了冻结自回归循环模型中的粒度差异。把“跨步复用多数神经元”作为通用方法会与已有工作直接重叠。需要讨论的增量是同一个词沿深度的旧观测，能否在读权重之前鉴别将改变的神经元，并在相同质量、单卡实付代价上超出上述近邻。四篇只做开发筛查，独立文本、长生成、可用输入选择和实付时延均待证。[Chipmunk 论文](https://arxiv.org/abs/2506.03275) · [作者对稀疏差分的说明](https://sandyresearch.github.io/chipmunk-part-II/) · [Deja Vu](https://proceedings.mlr.press/v202/liu23am.html)

首四篇 14.30 秒，含加载总计 18.79 秒，硬限 90 秒。分组臂没有达到原生 14 轮的质量线，按预案停止，后 12 篇未启动。阶段在此结束，等待与用户讨论。

```sh
export PYTHONPATH=../looped-rope-quant/hf4 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
/usr/bin/python -u scripts/ffn_group_innovation.py ../looped-rope-quant/assets scratch/e001 evidence/001/panel.jsonl evidence/004/ffn.jsonl --check
timeout 90s /usr/bin/python -u scripts/ffn_group_innovation.py ../looped-rope-quant/assets scratch/e001 evidence/001/panel.jsonl evidence/004/ffn.jsonl evidence/113/groups.jsonl
python3 scripts/ffn_group_report.py evidence/113/groups.jsonl evidence/001/panel.jsonl evidence/004/ffn.jsonl
```
