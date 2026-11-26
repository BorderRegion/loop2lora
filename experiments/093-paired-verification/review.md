# 把相邻词的浅轮与深轮放进同一次矩阵调用，实付 97 / 111 ms，第二本在第 22 词分歧

S4000，冻结 Ouro-1.4B `574fa66cb8bf5abdc979642d01cf2b79b16bfab1`。复用两本书的 32,704 词原生四轮提示和 E059 的首个输入词。目标解码器的四轮都读首轮选出的 4,096 个远词及必备首尾。在同一组模型权重上，把后一词的第 1/2 轮分别与前一词的第 3/4 轮合成两行，注意力仍使用各自真实的循环缓存、位置和自选历史。若浅轮猜错，立即以深轮结果覆盖下一词的两轮已写状态。串行对照直接调用同一模型的四轮及一次输出头，两本的 64 个输出逐词复现 E059。两条路径都进行自由贪心生成。[模型](../../evidence/028/model.json) · [文本版本](../../evidence/034/books.json) · [逐词计时与完整分布差异](../../evidence/093/verification.jsonl)

| 32 词自由生成（不含已付提示） | 45313 号书 | 30312 号书 |
|---|---:|---:|
| 四轮串行 ms/token | 122.16 | 122.14 |
| 双行合批 ms/token，含启动、末端和重算 | 97.33 | 111.35 |
| 实际速度比 | **1.255×** | **1.097×** |
| 重算下一词浅轮次数 | 1 | 8 |
| 与串行连续相同的输出 | 32/32 | 21/32 |
| 相同输入处最大 KL | 0.00166（32 处） | 0.00303（22 处） |

从第二本的第 22 个输出开始，两个真实生成序列不同。用相同双行地址与调度、只把每个线性层的双行矩阵调用拆成两个单行，前 23 个输出全部复现串行，最大 KL 0.00153；这段诊断本身需 174.35 ms/token。在所测位置，线性调用的数值路径足以改变贪心结果。这不支持跨材料严格保持原单行生成的声明。两书完整生成均未达到 1.30×，第一本通过预设正确性和 1.10× 条件。[事前条件](protocol.md) · [复算](../../evidence/093/summary.json)

两书合批路径首尾以外的逐步中位数很接近，约 94.47 / 94.50 ms，完整 32 词所需时间则为 3.115 / 3.563 秒。第一本唯一带重算的整步共 0.158 秒，作事后宽松估计，即使将这一步里包含的校验和浅算一同免费，其余实测步骤固定，改进草稿命中率的机会也最多是本路径的 1.054×。这一估计限于原轨迹和固定调度。第二本八个带重算的整步共 1.270 秒，改进命中可能更有价值，但还需保持校验目标。保留这条调度为实测对照，停止单为第一本的草稿命中微调。[该调度的先前字节估算](../059-shared-verifier/review.md)

不同位置、不同深度共用权重的投机验证，以及长历史下的跨循环缓存安排已经公开。批量形状影响浮点矩阵与注意力归约也有直接先例。这里测的是 S4000 上真实冻结 Ouro、四轮宽选块与独立循环历史的具体成本，结果没有推出其他设备或通用等质量加速。本次用卡 58.53 秒，硬限 130 秒。[WaveFront](https://arxiv.org/abs/2609.23033) · [LoopSpec](https://arxiv.org/abs/2609.17184) · [LoopCache](https://arxiv.org/abs/2611.24301) · [批量形状与推理数值](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/)

```sh
export PYTHONPATH=scratch/ouro-hf:../looped-rope-quant/hf4 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
/usr/bin/python -u scripts/paired_verification.py assets/ouro scratch/pg19-034 evidence/034/books.json evidence/059/trace.jsonl scratch/prefix-snapshots --check
timeout 130s /usr/bin/python -u scripts/paired_verification.py assets/ouro scratch/pg19-034 evidence/034/books.json evidence/059/trace.jsonl scratch/prefix-snapshots evidence/093/verification.jsonl
python3 scripts/paired_verification_report.py evidence/093/verification.jsonl evidence/059/trace.jsonl
```
