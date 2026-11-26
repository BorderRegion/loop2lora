# 首轮逐查询目录能跨越两轮，便宜的共享目录在首本超过误差线

冻结 Ouro-1.4B `574fa66cb8bf5abdc979642d01cf2b79b16bfab1`，S4000 BF16，E065 两本书相同的 32,704 词、层、查询、局部位置和远块读数。第一轮为唯一稠密锚点。比较普通稀疏重算、加回首轮稠密与稀疏之差（DiTFastAttn）、保留首轮入选比例和遗漏贡献（Re-ttention），以及给当轮已读远区的 log 分区和与条件均值加上首轮测得的偏差。与两篇原文的比较限定在同支撑的注意力校正公式。[数据版本](../../evidence/055/books.json) · [DiTFastAttn](https://proceedings.nips.cc/paper_files/paper/2024/hash/0267925e3c276e79189251585b4100bf-Abstract-Conference.html) · [Re-ttention 公式与附录](https://openreview.net/pdf?id=GMvRmyunw4)

| 首轮索引及校正 | 第二轮相对平方误差，两书 | 第三轮相对平方误差，两书 |
|---|---:|---:|
| 逐查询，当前稀疏重算 | 0.00929 / 0.00842 | 0.01042 / 0.00944 |
| 逐查询，DiTFastAttn 残差 | 0.02659 / 0.01981 | 0.04954 / 0.04494 |
| 逐查询，Re-ttention 遗漏贡献 | 0.44728 / 0.49948 | 0.62646 / 0.65092 |
| 逐查询，只补远区质量 | 0.00698 / 0.00546 | 0.00747 / 0.00592 |
| 逐查询，同时补远区质量和均值 | **0.00612 / 0.00467** | **0.00764 / 0.00590** |
| 每 256 查询共享，当前稀疏重算 | 0.02904 / 0.01888 | 0.02351 / 0.01670 |
| 每 256 查询共享，同时补远区质量和均值 | 0.01869 / 0.01143 | 0.01716 / 0.01316 |

逐查询目录通过预案。同支撑三种普通或已知残差对照里最强的一直是当前稀疏重算。第二轮中，同时补质量和均值额外优于仅补质量；第三轮中的改善主要来自质量，给回均值的作用很小。分块共享目录相对自身普通稀疏也有 21%–39% 误差改善，但首本第二轮达到 E065 逐查询稀疏误差的 2.011 倍，超出预设 2 倍，只进入逐查询方案的价格验证。全程 47.45 秒，硬限 100 秒。[预案](protocol.md) · [原始逐查询误差](../../evidence/066/anchor.jsonl) · [复算](../../evidence/066/summary.json)

精确每查询排名在 24 层保存 16 位索引需要 3,183,575,040 字节（2.97 GiB），共享目录只需 12,484,608 字节（11.91 MiB）。每层、每头、每位置保存一个 128 维 BF16 远区均值偏差和一个 FP32 log 质量偏差，另需 3,265,167,360 字节（3.04 GiB）。这两者是预填阶段的辅助状态，完成近似轮后可释放。诊断在原生各层的真实 Q/K/V 输入上测量，尚未测加入近似后的整模型和自由生成质量。

```sh
PYTHONPATH=scratch/ouro-hf:../looped-rope-quant/hf4 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 /usr/bin/python -u scripts/anchor_partitions.py assets/ouro scratch/pg19-055 evidence/055/books.json evidence/063/transport.jsonl evidence/066/anchor.jsonl
python3 scripts/anchor_partitions_report.py evidence/066/anchor.jsonl evidence/065/partitions.jsonl evidence/065/summary.json
```
