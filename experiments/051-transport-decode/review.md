# 预测的边界状态更接近教师，实际第四轮的下一词预测却变差

Ouro-1.4B 冻结版本 `574fa66cb8bf5abdc979642d01cf2b79b16bfab1`，单张 S4000 BF16。各臂从同一 PG-19 原书的 32,704 词真实四轮预填开始。末 63 处逐个真实词追加，后续历史由各自路径产生。教师 KL 的方向为完整四轮到候选，真实词 NLL 增量亦相对完整四轮。首选一致数的分母为 63。数据版本、原始位置和逐词对照均已锁定。[PG-19 对象版本](../../evidence/034/books.json) · [前缀指纹](../../evidence/045/queries.json) · [逐词观测](../../evidence/051/verified.jsonl)

| 当前词执行 | ms/token | 教师 KL | 真实词 NLL 增量 | 首选一致数 |
|---|---:|---:|---:|---:|
| 第 1、2、3 轮 | 93.91 | 0.05696 | +0.0109 | 55 |
| 第 1、2、4 轮 | 93.95 | 0.05462 | −0.0244 | 53 |
| 第 1、3、4 轮 | 93.92 | 0.04172 | −0.0098 | 53 |
| 第 1、4 轮，原样交接 | 65.72 | 0.15290 | +0.0576 | 52 |
| 第 1、4 轮，本篇端点仿射 | 65.97 | 0.25964 | +0.1556 | 51 |
| 第 1、4 轮，本篇端点加首轮内部 V | 66.13 | 0.26299 | +0.1801 | 52 |
| 第 1、4 轮，外篇端点仿射 | 65.97 | 0.30758 | +0.1390 | 49 |
| 第 1、4 轮，每个当前词额外提供教师真实 h3 | — | 0.00954 | −0.0122 | 59 |
| 既有四轮宽选块对照 | 122.98 | 0.02225 | −0.0172 | 56 |

第 1、3、4 轮和普通顺序三轮用时相同，前者的 KL 低 26.8%，仍比目标 0.02 高一倍。两种本篇拟合均未通过比原样交接降低 20% KL 的门槛，关闭这两种校正。教师 h3 参照需要额外执行完整教师，表中省略其局部计时。它说明在本面板、相同稀疏末轮和真实交接状态下有达到目标分布的空间。

原拟合只检查过 BF16 合成样本。第一批真实 h1/h3 反演误差 0.00748/0.00537 触发中断，尚未开始拟合臂。CPU 上定位到不同 K/V 通道和 RoPE 运算的异方差舍入误差，对每个前缀的 256 个校准位置估计各通道观测方差，按精度加权。其后真实 h1/h3 反演相对平方误差为 0.000280/0.000229，通过原来的 0.002 门槛。两书的相同 4,096/512 早晚分割、同一岭强度重算后，本书模型将 h3 的平方误差减少 42.8%/42.9%。CPU 重算 3.82 秒。[初次启动](../../evidence/051/first-attempt.jsonl) · [校准原始数据](../../evidence/051/refit.jsonl) · [校准汇总](../../evidence/051/refit-summary.json)

含恢复在内首本计 115.01 秒，超过 90 秒后没有运行第二本。总计 122.57 秒，低于 180 秒硬限。普通顺序三轮和只做第 1、4 轮的路径复现 E047/E049 的全部位置。实测约 0.25 ms 的本书端点校正开销只含解码时计算，未含请求预填和拟合。[复算摘要](../../evidence/051/summary.json)

```sh
OMP_NUM_THREADS=12 OPENBLAS_NUM_THREADS=12 /usr/bin/python -u scripts/prefix_transport.py assets/ouro scratch/prefix-snapshots evidence/045/queries.json scratch/prefix-fit-051 evidence/051/refit.jsonl --weighted
PYTHONPATH=scratch/ouro-hf:../looped-rope-quant/hf4 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 /usr/bin/python -u scripts/transport_decode.py assets/ouro scratch/pg19-034 evidence/034/books.json evidence/047/core.jsonl evidence/049/probes.jsonl evidence/051/refit.jsonl scratch/prefix-snapshots scratch/prefix-fit-051 evidence/051/verified.jsonl --recovery
python3 scripts/transport_decode_report.py evidence/051/verified.jsonl evidence/047/core.jsonl evidence/043/coupled.jsonl evidence/049/probes.jsonl evidence/051/refit.jsonl
```
