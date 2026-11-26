# 首轮选中地址的深浅读出差随书变化，跨书选路退化为统一深度

每个问题实际跑一次普通密集第一轮。候选在四个物理层、每个内容词的每个头，取首轮选中的 32 个远端位置，用同一个浅轮查询分别读取已生成的首轮和第四轮提示 KV。无需传入正确词、干扰词和两版本身份。取两次读出的相对平方差判断该问题要做原第 1、4 轮或加上中间轮。控制包括平移地址、浅层注意力质量、原生退出门和词表熵。全部信号均逐元素复现未经探测的首轮隐藏状态，两轮读出逐题复现 E095。采集耗时 99.08 秒，硬限 145 秒。[冻结模型](../../evidence/028/model.json) · [固定问题及文本版本](../../evidence/089/questions.json) · [风险和独立计时](../../evidence/097/risks.jsonl)

两个阈值只在另一本书校准。每书 16 次作答，七道教师稳定的双向题。表中速度用独立实测风险开销加 E095 各密集完整路径中位数推算，单位为相对普通四轮的暖查询比。

| 首轮可见信号 | 3754 号书速度 / KL / 保题 | 32761 号书速度 / KL / 保题 |
|---|---:|---:|
| 原生退出概率 | 1.486× / 0.863 / 5 | 1.229× / 0.015 / 7 |
| 当前词表熵 | 1.445× / 0.857 / 5 | 1.224× / 0.015 / 7 |
| 浅轮所选 32 个远词的概率质量 | 1.053× / 0.0003 / 7 | 1.566× / 0.172 / 7 |
| 所选地址的深浅缓存读出差 | 1.928× / 1.049 / 5 | 0.983× / 0 / 7 |
| 相同地址整体平移半篇 | 1.014× / 0.004 / 7 | 1.633× / 0.185 / 7 |

真实地址的读取额外用了 7.18 / 7.25 ms。用 32761 校准后，3754 上 16 次全选两轮；反向校准则全付四轮并承担探测费。更强的事后检查是在 3754 本书直接选两个阈值、同时满足全保和 KL≤0.10，最好的实付估计也只能达 1.014×；32761 同口径为 1.592×。因此仅对每书风险作单调归一化，在首书也无法挽回这一排序。原生门、熵、浅概率质量的两个跨书方向也都未一起通过质量及 1.30× 门槛。关闭此单一风险排序和阈值分配，不为它开发内核或追加新书计时。限制于两本书与 29 词整块，E096 理想选路的机会仍只是条件上限。[预案](protocol.md) · [双向留出及本书最优阈值](../../evidence/097/summary.json) · [现有的门控评估](https://arxiv.org/abs/2607.20519)

```sh
export PYTHONPATH=scratch/ouro-hf:../looped-rope-quant/hf4 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
/usr/bin/python -u scripts/address_depth_risk.py assets/ouro scratch/pg19-089 evidence/089/books.json evidence/089/questions.json evidence/095/interventions.jsonl --check
timeout 145s /usr/bin/python -u scripts/address_depth_risk.py assets/ouro scratch/pg19-089 evidence/089/books.json evidence/089/questions.json evidence/095/interventions.jsonl evidence/097/risks.jsonl
python3 scripts/address_depth_report.py evidence/097/risks.jsonl evidence/095/interventions.jsonl
```
