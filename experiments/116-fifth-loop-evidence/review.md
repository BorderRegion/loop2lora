# 第五轮重新读第四轮 KV、再算本轮 FFN，有实质收益；直接复用 FFN 丢掉大部分分布改进

冻结 Huginn `bb6621b65e90b6a4b9b29ef88dc83866d450470c`，Core 四位数值模拟。与 E114 相同的 16 篇 WikiText test 和八本 PG-19，3,584 个给定位置，分差 ≤0.5 的近候选位置分别为 571、827 个。S4000、Torch 2.11.0.post1、Transformers 4.57.3。真实四轮、完整第五轮和八轮 BF16 教师的逐位置首选及逐文指标均复现。各简化臂只在第五轮替换指定的信息，后续层接收本臂实际得到的输入。旧 K/V 包含本位置及所有历史位置，读它们的查询由当前臂计算。[实验定义](protocol.md) · [原始选择、调用计数及数据版本](../../evidence/116/fifth.jsonl)

| 第五轮注意力 | 第五轮 FFN | 近候选净增，Wiki / PG | 保住完整第五轮 KL 降幅，Wiki / PG |
|---|---|---:|---:|
| 复用上轮输出 | 复用上轮输出 | +2 / +9 | 3.9% / 0.9% |
| 复用上轮输出 | 真计算 | +40 / +54 | 56.7% / 49.8% |
| 新 Q 读旧 K/V | 复用上轮输出 | +18 / +19 | 10.5% / 11.0% |
| 新 Q 读旧 K/V | 真计算 | **+57 / +78** | **71.9% / 68.3%** |
| 全部真计算 | 复用上轮输出 | +12 / +44 | 5.9% / 3.0% |
| 全部真计算 | 真计算 | **+61 / +116** | **100% / 100%** |

KL 降幅从四位四轮到八轮 BF16 教师的 KL 0.41647/0.43362 起算，完整第五轮将其降到 0.26039/0.26423。新 Q、旧 K/V、真实 FFN 给出 0.30431/0.31788；实际词 NLL 为 3.7992/3.5741，真实五轮为 3.7478/3.5240。仅把第四轮注意力输出原样交给真实新 FFN，所得 KL 为 0.32792/0.34925。在这项干预中，用新状态重新读取相同 K/V 对两个语料都有价值，而只更新注意力、复用旧 FFN 输出，仅保住全词表 KL 收益的很小一部分。六个组合在各自的更新轨迹上评估，这些差不能解释成彼此独立的加性贡献。[逐语料复算](../../evidence/116/summary.json)

没有简化组合在两语料同时达到近分差净增与 KL 降幅均保住 80% 的预设门槛。这个实验定位了有用的新信息来自哪些计算。新 Q、旧 K/V 的原型仍调用原 QKV 投影再替换 K/V，所有臂使用给定上下文评估，尚无等质端到端加速。小型输出校正、整个 FFN 输出复用、早一轮 K/V 复用三者有不同的质量代价。E113 对逐神经元真实变化的证据出自不同的深度、精度和语料，不能直接当作本次新增 FFN 可以廉价预测的证明。总用时 25.62 秒，硬限 85 秒。[低秩与量化](../114-candidate-margins/review.md) · [核函数与困难位置](../115-competition-kernel/review.md) · [逐神经元诊断](../113-ffn-group-innovation/review.md)

```sh
export PYTHONPATH=../looped-rope-quant/hf4 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
timeout 85s /usr/bin/python -u scripts/fifth_loop_evidence.py ../looped-rope-quant/assets ../looped-rope-quant/pg19.json evidence/114/margins.jsonl evidence/116/fifth.jsonl
python3 scripts/fifth_loop_report.py evidence/116/fifth.jsonl evidence/114/margins.jsonl
```
