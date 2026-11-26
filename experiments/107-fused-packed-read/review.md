# 同一份四位缓存，融合读出把难书解码从 390.35 降到 127.83 ms/词

一次 Triton 调用按每头选中的逻辑位置取 BF16 来源与四位码，读缩放、解包并相加，同时产出 K/V。之后的注意力、软最大值、分轮尾部、权重和所有词的输入保持 E106 的口径。Ouro-1.4B 冻结版本 `574fa66cb8bf5abdc979642d01cf2b79b16bfab1`，S4000、Torch 2.11.0.post1、Triton 3.2.0，原 PG-19 6941 的 32,704 词提示。[预案](protocol.md) · [实现](../../scripts/fused_packed_read.py) · [原始探针、请求与逐词一致性](../../evidence/107/fused.jsonl)

同一物理层的 16 头稀疏读取，普通 BF16 gather 0.1629 ms，E106 逐算子读取 5.7114 ms，融合四位读取 0.2499 ms。两种四位路径在稀疏、稠密地址上均逐元素相同。正式单请求中，晚段 56 步中位从 **390.35 降到 127.83 ms/词**，末词全读从 3.191 降到 0.287 秒，持久 KV 都是 13.61444 GiB。64 个输出位置的全词表最大差为零，包括全部 63 个后续位置，继承 E106 该书对完整教师 KL 0.01438。[复算](../../evidence/107/summary.json) · [质量对照](../106-packed-third/review.md)

同次两臂整请求 46.281 / 19.465 秒，顺序为逐算子在前；它的稠密构建 17.539 秒，融合臂 11.101 秒。两个版本使用同一构建算法，本轮首次运行形状的额外代价混入整请求比 2.378×。与 E106 已做过四轮教师预填的 38.552 秒相比约 1.98×，该跨次比例也不能代替同冷暖条件的重复测量。390→128 的同段计时及逐元素结果才支持继续进行并发对照。总 82.70 秒，硬限 150 秒。本实验实现一个普通残差量化的可用比较对象，已有工作也已为循环压缩提供融合内核。[FlashLoop](https://arxiv.org/html/2609.29812v2#S4.SS4) · [LoopKV](https://arxiv.org/abs/2611.04137)

```sh
export PYTHONPATH=scratch/ouro-hf:../looped-rope-quant/hf4 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
timeout 150s /usr/bin/python -u scripts/fused_packed_read.py assets/ouro scratch/pg19-076 evidence/076/books.json evidence/106/packed.jsonl evidence/107/fused.jsonl
python3 scripts/fused_packed_report.py evidence/107/fused.jsonl evidence/106/packed.jsonl
```
