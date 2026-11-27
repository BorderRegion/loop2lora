# 同扫得到门和值，仍缺配套的当前输入

把深度 4 和 5 的两个输入相同、历史不同的状态放进同一次物理扫描。深度 4 输出是当前词本次从初态真正执行的结果。暂定深度 5 同时留下各层真实更新、最后 SwiGLU 的门和值。两条正常乘积、门值交叉及错配对照一起进入同一次输出矩阵乘。拿到深度 4 状态后，再用暂定更新重走残差和归一化，分别重算末 MLP 的门、值或全部。[物理流程和先验价格](protocol.md) · [逐词输出、分差和输入误差](../../evidence/170/responses.jsonl)

| 交给真实第 6–8 轮的状态 | Wiki KL | PG KL | 四次扫描外矩阵费 |
|---|---:|---:|---:|
| 普通末四 | 0.12293 | 0.08661 | 0 |
| 只将深度 4 的门换进暂定深度 5 的写入 | 0.12227 | 0.08661 | 理想为 0 |
| 新残差路径、固定暂定写入 | 0.16492 | 0.10922 | 55.76 MB |
| 新残差路径、实算门支与输出投影 | 0.14964 | 0.09922 | 434.23 MB |
| 新残差路径、实算值支与输出投影 | 0.15181 | 0.09970 | 434.23 MB |
| 新残差路径、实算完整末 MLP | 0.13760 | 0.09230 | 623.46 MB |
| 免费给真的末 MLP 输入；固定暂定写入 | 0.12234 | 0.08687 | 理想为 0 |
| 便宜输入；免费给真的末 MLP 写入 | 0.13845 | 0.08078 | 55.76 MB |
| 真输入、真写入，普通末五 | 0.06058 | 0.04423 | 3,274.44 MB |

重走残差将末 MLP 输入误差的均方根范数从 57.23 / 57.31 降为 43.81 / 43.78，输出 KL 反而变差。两个成分的真实搭配很关键。独立训练文章选择了普通末四；即使每个位置免费知道哪种实测部署操作最好、每项仍付自己的矩阵费、所有附加计算行不收费，相对普通固定深度混合的读取收益至多 **1.06979× / 1.07050×**。普通深度也可逐处先知时，加入整组动作的边际上限为 1.01612× / 1.01662×。这些界限只涵盖所测动作。关闭这一组交叉门值、单端重算和计时开发。[因果首选变化、成本前沿与独立 LP](../../evidence/170/summary.json)

即使另有方法能从四扫产出正确的末层输入，再付 567.71 MB 完整末 MLP，匹配末五质量且保住 1.15× 时，估计这个输入的可用额外矩阵预算仅 68.41 MB；若沿用 55.76 MB 半适配器，则只剩 12.65 MB。

从原始初态合批取得的深度 4 输出与独跑逐元素相同。以它串行计算的真正深度 5、暂定深度 5 经过共同末三轮后，完整复现 E169 两条原始逐词指标与有符号分差。分半适配器与一次完整乘的相对差逐文最大为 0.00343，所有实测部署动作使用分半的 BF16 结果。所有分支享有原生八轮严格过去和自己的当前 K/V；估计未扣额外激活、KV 搬运或补历史的时间。单 S4000 整体 38.13 秒，含教师和对照。模型 `bb6621b65e90b6a4b9b29ef88dc83866d450470c`，WikiText-2 raw `b08601e04326c79dfdd32d625aee71d232d685c3`。E169 的同一 16 篇训练文、8 篇测试文及 8 本 PG-19，精确 token、种子和版本延续 E163。[数据和版本](../../evidence/163/trajectory.jsonl)

~~~sh
PYTHONPATH=../looped-rope-quant/hf4 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 timeout -k 3 140 /usr/bin/python -u scripts/shared_gate_response.py ../looped-rope-quant/assets evidence/163/trajectory.jsonl evidence/169/entries.jsonl experiments/170-shared-gate-response/protocol.md evidence/170/responses.jsonl
OPENBLAS_NUM_THREADS=1 /tmp/attention-reader-venv/bin/python scripts/shared_gate_report.py evidence/170/responses.jsonl evidence/169/entries.jsonl evidence/163/trajectory.jsonl evidence/163/outcomes.json experiments/170-shared-gate-response/protocol.md scripts/shared_gate_response.py > evidence/170/summary.json
~~~
