# 相同 Q/K/V 的分区计算准确，个别问题在四轮模型中对舍入敏感

在 E089 的 3754 号原书上复核三个预定问题。固定四个循环各四个物理层的教师 Q/K/V，比较长历史块、本地因果块及合并的输出。CPU FP64 两段合并与一次精确 softmax 的最大差为 1.11e−15。卡上 16 处固定输入，原融合相对 FP32 注意力的最大相对 L2 为 0.001757，远区和本地 log 分区的最大绝对差分别为 3.82e−6、6.44e−6。补齐查询到 64 个位置产生同样的误差。普通设备 SDPA 的最大相对 L2 为 0.001861。[逐层输出和每题的完整模型比较](../../evidence/090/numerics.jsonl) · [模型](../../evidence/028/model.json) · [原书和查询](../../evidence/089/questions.json)

| 完整注意力实现 | 三题中对 FP32 注意力参考的最大 KL | 首选相同 / 3 | 29 词整条问题中位毫秒 |
|---|---:|---:|---:|
| 原显式 BF16 | 0.08618 | 3 | 422 |
| 远区和本地分区融合 | 0.62390 | 2 | 459 |
| 分区后补齐到 64 | 0.62390 | 2 | 465 |
| 普通 SDPA 加因果掩码 | **0.00351** | **3** | **约 481** |
| 显式 FP32 注意力 | 0 | 3 | 983 |

其他所有模型运算保持 BF16。首题产生了表中的最大 KL；另外两题融合路径的 KL 至多 0.00199。首题即使显式 BF16 也偏离较高精度参考；16 处固定输入核查未发现分区遮罩错位或 log 分区失准，结果与微小舍入经完整网络放大相符。对另外未采的层没有做逐层因果定位。普通 SDPA 是三个融合或设备方案中符合数值与时间选择规则的一个。后续既保留 422 ms 的原生显式时间，也报告精度核过的 SDPA。E089 的约 648 ms 末词方案慢于两者。单卡总耗时 47.49 秒，限额 85 秒。[预案](protocol.md) · [复算](../../evidence/090/summary.json)

```sh
export PYTHONPATH=scratch/ouro-hf:../looped-rope-quant/hf4 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
/usr/bin/python -u scripts/packed_numerics.py assets/ouro scratch/pg19-089 evidence/089/books.json evidence/089/questions.json evidence/089/answers.jsonl --check
timeout 85s /usr/bin/python -u scripts/packed_numerics.py assets/ouro scratch/pg19-089 evidence/089/books.json evidence/089/questions.json evidence/089/answers.jsonl evidence/090/numerics.jsonl
python3 scripts/packed_numerics_report.py evidence/090/numerics.jsonl
```
