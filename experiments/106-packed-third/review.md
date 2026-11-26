# 13.614 GiB 的全覆盖四位第三轮在三书均过质量线，逐算子解包仍很慢

固定 Ouro-1.4B `574fa66cb8bf5abdc979642d01cf2b79b16bfab1`、S4000 BF16 与 E103 三段 PG-19 长文。每个请求真实计算前三轮提示，用 BF16 保留前两轮，将全部持久第三轮 K/V 相对第二轮的残差做 64 通道分组的四位对称量化。每字节两项，缩放为 BF16。第三、四轮共用压缩的提示来源，每个新生成位置按四个深度各写入 BF16 后缀。在线对于当前查询只解包实际选出的地址，末提示词按层全读。每次请求从源词 ID 开始，后 63 个位置做全词表质量核对。[预案](protocol.md) · [模型](../../evidence/028/model.json) · [数据与哈希](../../evidence/076/books.json) · [原始测量](../../evidence/106/packed.jsonl)

| 书号 | 四分之一 BF16 行 KL | 全行四位残差 KL | 普通 BF16 三轮 KL | 四位真实词 NLL 增量 | 四位整请求 |
|---|---:|---:|---:|---:|---:|
| 6941 | 0.03490 | **0.01438** | 0.01437 | −0.0497 | 38.55 s |
| 28988 | 0.00907 | **0.00543** | 0.00510 | −0.0157 | 38.48 s |
| 55339 | 0.01485 | **0.00950** | 0.00949 | −0.0143 | 39.37 s |

四位实际缓存为 **13.61444 GiB/请求**。两份 BF16 来源与全部活跃后缀 12.02380 GiB，字节码 1.49707 GiB，缩放 0.09357 GiB。E103 四分之一行方法为 13.52435 GiB，相差 0.67%。三本全部通过 KL ≤0.02、NLL 增量 ≤0.05 且持久缓存 ≤稀疏方案 1.02 倍的门槛。这表明该质量口径下，接近相同字节的全位置覆盖能保住普通三轮的输出。两条路径的预填计算量不同。[稀疏排序与真实地址](../103-paid-row-selection/review.md) · [字节独立复算](../../evidence/106/summary.json)

四位方案真实构建 11.10–11.12 s，普通 BF16 三轮在 E083 为 10.44–10.47 s。此实现的全读末词为 2.49 s，随后解码中位 391–408 ms/词。对比同卡紧凑 BF16 稀疏方案约 124 ms/词，逐项 gather、位操作、扩张、相加再读出造成明显开销。三请求只替换持久载荷多 0.2703 GiB，沿用 E102 其它稳态分配时合计估算 44.642 GiB；本次只实测单请求，尚未建立三请求四位并发或测其吞吐。原始日志含各臂的构建、首词、目录、解码和分配峰值，首本教师没有 32K 形状预热，其构建慢于常规复测。每臂每书一次计时，总用时 197.57 秒，硬限 215 秒。[同机并发基线](../102-final-prompt-state/review.md) · [原始分项](../../evidence/106/packed.jsonl)

结论是此四位方案已成为质量与容量的实付强对照。FlashLoop、LoopKV、LoopVQ 已覆盖循环残差量化或压缩、专用读取与真实服务的不同组合。进一步的算法价值应体现为少做第三轮计算仍达到这种全覆盖质量，或在同质量、同卡的强执行基线之上提高吞吐。已知的普通量化与低秩解码不能直接作为新意。[FlashLoop](https://arxiv.org/html/2609.29812v2#S4.SS3) · [LoopKV](https://arxiv.org/abs/2611.04137) · [LoopVQ](https://arxiv.org/abs/2611.05304) · [Looped Latent Attention](https://arxiv.org/abs/2607.15456)

```sh
export PYTHONPATH=scratch/ouro-hf:../looped-rope-quant/hf4 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
/usr/bin/python -u scripts/packed_third.py assets/ouro scratch/pg19-076 evidence/076/books.json evidence/103/selection.jsonl --check
timeout 215s /usr/bin/python -u scripts/packed_third.py assets/ouro scratch/pg19-076 evidence/076/books.json evidence/103/selection.jsonl evidence/106/packed.jsonl
python3 scripts/packed_third_report.py evidence/106/packed.jsonl evidence/103/selection.jsonl evidence/083/requests.jsonl evidence/102/summary.json
```
