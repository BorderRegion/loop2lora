# 真实部分第三轮保留时，即使同地址获得准确第四轮，难书 KL 仍为 0.02058

Ouro-1.4B 冻结版本 `574fa66cb8bf5abdc979642d01cf2b79b16bfab1`。S4000 BF16，PG-19 6941、32,704 词提示和 64 个自然后续词。对同一组 8,192 个位置，在实际部分第三轮的结果上仅替换第四轮所读的历史。所有其他位置保持第二轮，提示末词和续词按该臂真实写入。完整四轮及实际部分第三轮的逐词对照均复现。[数据与模型](../104-refresh-fidelity/review.md) · [原始结果](../../evidence/105/conditional.jsonl)

| 已选行第三轮 / 第四轮 | 后 63 词教师 KL | 真实词 NLL 增量 |
|---|---:|---:|
| 实际部分第三轮 / 同一份第三轮 | 0.03490 | −0.0414 |
| 实际部分第三轮 / 准确第四轮 | **0.02058** | +0.0085 |
| 准确第三轮 / 准确第四轮，E104 | 0.01960 | +0.0080 |

只补第四轮使 KL 相对下降 41.0%，仍高于预写门槛 0.00058。这个差距很小，单段文本也没有总体分布上的分辨力。它足以触发此项预案的停止条件，没有测第二本、拟合转移系数或优化解码内核。准确第四轮取自完整教师；任意学习校正的 KL 可以低于这个特定替换的数值。[复算](../../evidence/105/summary.json) · [预案](protocol.md)

物理上，Ouro 每个持久行的一个完整 BF16 深度需 24 层 × 16 头 × 128 通道 × K/V 两份 × 2 字节 = 192 KiB。给 8,191 个既有行另存准确第四轮，每请求多 1.500 GiB。E102 三请求目录建好实占 44.372 GiB，设备可用总量 47.900 GiB。三请求等额添加且保留原分配时，上述增量合计 4.499 GiB，超过稳态余额。相对 E099 已预热的真实请求，按 E083 的三轮 1.1×、四轮 1.3× 双目标，三书还能付 0.181、0.024、0.130 秒。应优先查明在同一存储预算下给更多位置低精度第三轮信息能达到多少，而非追加一整份选中第四轮。[并发分配器记录](../../evidence/102/summary.json) · [单请求基线](../../evidence/099/requests.jsonl)

本次 60.23 秒，首关未过即停，进程硬限 190 秒。

```sh
export PYTHONPATH=scratch/ouro-hf:../looped-rope-quant/hf4 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
/usr/bin/python -u scripts/paid_fourth.py assets/ouro scratch/pg19-076 evidence/076/books.json evidence/104/fidelity.jsonl --check
timeout 190s /usr/bin/python -u scripts/paid_fourth.py assets/ouro scratch/pg19-076 evidence/076/books.json evidence/104/fidelity.jsonl evidence/105/conditional.jsonl
python3 scripts/refresh_fidelity_report.py evidence/105/conditional.jsonl evidence/104/fidelity.jsonl
```
