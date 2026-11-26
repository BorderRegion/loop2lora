# 真实第三轮能恢复质量，前缀里学到的 64 个残差方向仍不够

冻结 Ouro-1.4B `574fa66cb8bf5abdc979642d01cf2b79b16bfab1`，S4000、Torch 2.11.0.post1、Transformers 4.55.0。PG-19 的 6941 号书给定 32,704 个提示词、64 个自然续词。保护前 1,024、末 3,072 行，其中只有最前面的 512 个偶数位置用于拟合，28,608 个中间位置供检验。保留共同的四轮稀疏解码读法，第一词单独回放，表取后 63 词。原生四轮和普通三轮均复现了 E083 的首选和数值容差。[预案](protocol.md) · [面板及版本](../../evidence/076/books.json) · [逐位置原始值](../../evidence/111/codes.jsonl)

| 第三轮未更新位置的来源 | 对四轮教师 KL | 真实词 NLL 增量 | 未更新 K / V 的残差平方误差比 |
|---|---:|---:|---:|
| 直接复制第二轮 | 0.04244 | −0.0660 | 1.000 / 1.000 |
| 全部用真实第三轮补齐 | 0.01684 | −0.0650 | 0 / 0 |
| 24 层共用 64 个坐标，取真实残差的最小二乘 | 0.02654 | −0.0513 | 0.642 / 0.827 |
| 每层独立 64 个坐标，取真实残差的最小二乘 | 0.02409 | −0.0486 | 0.539 / 0.745 |
| 用第二轮末状态预测共享坐标 | 0.09789 | −0.0225 | 1.319 / 1.343 |
| 再给出第一到第二轮的末状态变化 | 0.06117 | −0.0215 | 1.040 / 1.108 |
| 普通完整三轮 | 0.01437 | −0.0483 | — |

64 个方向在拟合锚点上解释标准化成对残差的 50.35%。分层读取真实坐标相对直接复制降低 KL 43.2%，但仍越过 0.02 线；常规全覆盖四位在同书达 0.01438。两份浅状态比只给一份更好，依然输给浅层直接复制。最小二乘以重建误差为目标，这项结果仅适用于当前字典与解码目标。把真实第三轮直接放回去达到 0.01684，说明该位置群确实包含可影响输出的信息。按预案，结束该字典、秩与坐标预测组合，未启动分层预测和第二本。[质量复算](../../evidence/111/summary.json) · [全覆盖四位](../106-packed-third/review.md)

假设部署用 16 位存 28,608 个位置的坐标，共享需 3.49 MiB，分层需 83.81 MiB，两者还有 12 MiB 方向矩阵、均值和尺度等开销。原型使用独立稠密教师缓存做干预。前后实算 4,096 行的稀疏阶段用 1.537 秒，基与两种全局预测合在一起用 0.219 秒。仅前项已经超过 E110 相对融合四位、64 输出词时 1.2× 的 0.899 秒额外预算。构建、完整教师和全部干预共 107.93 秒，硬限 315 秒。此实验未测部署速度。[条件时延预算](../110-matched-headroom/review.md)

```sh
export PYTHONPATH=scratch/ouro-hf:../looped-rope-quant/hf4 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
/usr/bin/python -u scripts/anchor_trajectory_codes.py assets/ouro scratch/pg19-076 evidence/076/books.json evidence/083/requests.jsonl --check
timeout 315s /usr/bin/python -u scripts/anchor_trajectory_codes.py assets/ouro scratch/pg19-076 evidence/076/books.json evidence/083/requests.jsonl evidence/111/codes.jsonl
python3 scripts/anchor_trajectory_report.py evidence/111/codes.jsonl evidence/083/requests.jsonl evidence/106/packed.jsonl
```
